"""M87 stage 1, scope 3: layer-by-layer conversions on the serial APC path.

Every in-scope layout (native fp16 ``PreallocKVCache``, TQ4 ``TurboQuantKVCache``,
DeltaNet ``ArraysCache``, ``CacheList`` nesting) is expanded and compacted by
``apc_serial`` and compared, tensor for tensor and metadata for metadata, with
today's ``_clone_prompt_cache_for_apc``.  A byte-accounting fake allocator checks
per-layer ownership at every handoff, with a stage-all negative control.
"""

import gc
import weakref

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm import turboquant as tq
from mlx_vlm.models import cache as lm

# The shipped verify gate (``tq4_exact_verify_below: 65536``) and a small one.
GATES = (64, 65536)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with mx.stream(mx.cpu):
        yield
    serial.conversion_fault_hook = None


def _kv(count, start=0, heads=1, dim=32):
    x = mx.arange(start * heads * dim, (start + count) * heads * dim)
    x = x.reshape(1, heads, count, dim)
    keys = ((x % 53 - 26) / 16).astype(mx.float16)
    values = ((x % 31 - 15) / 32).astype(mx.float16)
    return keys, values


def _fill(layer, count):
    keys, values = _kv(count, getattr(layer, "offset", 0) or 0)
    layer.update_and_fetch(keys, values)
    mx.eval(layer.state)
    return layer


def _arrays_layer(seed):
    layer = lm.ArraysCache(2)
    base = mx.arange(4 * 16).reshape(1, 4, 16).astype(mx.float16)
    layer.cache = [base * (seed + 1) / 64, (base + seed) / 128]
    mx.eval(layer.cache)
    return layer


def _layout(kind, boundary, floor):
    if kind == "fp16":
        return [_fill(lm.PreallocKVCache(floor), boundary) for _ in range(2)]
    if kind == "tq4":
        return [
            _fill(tq.TurboQuantKVCache(4, prealloc_tokens=floor, max_kv_size=floor), b)
            for b in (boundary, boundary)
        ]
    if kind == "arrays":
        return [_arrays_layer(0), _fill(lm.PreallocKVCache(floor), boundary)]
    if kind == "cachelist":
        return [
            lm.CacheList(_arrays_layer(1), _fill(lm.PreallocKVCache(floor), boundary)),
            _fill(lm.PreallocKVCache(floor), boundary),
        ]
    raise ValueError(kind)


def _leaves(tree):
    if isinstance(tree, mx.array):
        yield tree
    elif isinstance(tree, (list, tuple)):
        for child in tree:
            yield from _leaves(child)
    elif isinstance(tree, dict):
        for key in sorted(tree):
            yield from _leaves(tree[key])


def _assert_layer_equal(left, right, source=None):
    assert type(left) is type(right)
    if isinstance(left, lm.CacheList):
        assert len(left.caches) == len(right.caches)
        for i, (a, b) in enumerate(zip(left.caches, right.caches)):
            _assert_layer_equal(a, b, None if source is None else source.caches[i])
        return
    for name in ("offset", "prealloc_tokens", "bits", "key_bits", "value_bits", "seed"):
        assert getattr(left, name, None) == getattr(right, name, None), name
    assert getattr(left, "meta_state", None) == getattr(right, "meta_state", None)
    a_leaves, b_leaves = list(_leaves(left.state)), list(_leaves(right.state))
    assert len(a_leaves) == len(b_leaves)
    for a, b in zip(a_leaves, b_leaves):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    if isinstance(left, tq.TurboQuantKVCache):
        # Packed leaves stay packed: no leaf carries dequantised head vectors.
        assert not any(
            a.dtype in (mx.float16, mx.bfloat16, mx.float32) and a.shape[-1] == 32
            for a in a_leaves
        )
    if source is not None and isinstance(left, lm.ArraysCache):
        # Recurrent state carried unresized and detached from the source.
        for a, s in zip(left.cache, source.cache):
            assert a is not s and a.shape == s.shape


def _assert_equal(result, control, sources=None):
    assert len(result) == len(control)
    for i, (a, b) in enumerate(zip(result, control)):
        _assert_layer_equal(a, b, None if sources is None else sources[i])


@pytest.mark.parametrize("kind", ["fp16", "tq4", "arrays", "cachelist"])
@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("delta", [-1, 0, 1], ids=["below", "at", "above"])
def test_expand_and_compact_equal_todays_clone(kind, gate, delta):
    boundary = gate + delta
    floor = gate + 256
    capacity = floor + 512
    slot = _layout(kind, boundary, floor)
    assert apc.serial_cache_boundary(slot) == boundary
    # Compaction mirrors today's compact checkpoint clone of the slot.
    compact_control = apc._clone_prompt_cache_for_apc(slot, compact=True)
    compact = serial.compact_layers(list(slot), release=False)
    _assert_equal(compact, compact_control, slot)
    assert apc.serial_cache_boundary(compact) == boundary
    # Expansion of that entry equals today's restore clone, moved or copied.
    expand_control = apc._clone_prompt_cache_for_apc(
        compact, min_capacity_tokens=capacity
    )
    copied = serial.expand_layers(list(compact), capacity, move=False)
    _assert_equal(copied, expand_control, compact)
    moved_source = list(apc._clone_prompt_cache_for_apc(slot, compact=True))
    moved = serial.expand_layers(moved_source, capacity, move=True)
    assert moved_source == [None] * len(moved_source)
    _assert_equal(moved, expand_control)


def test_parked_entry_tokens_and_offset_agree_on_the_consumed_boundary():
    """A slot whose sampled count exceeds its consumed count parks at consumed."""
    from mlx_vlm.generate.common import PromptCacheState

    floor, consumed = 512, 300
    layers = _layout("cachelist", consumed, floor)
    sampled = list(range(consumed + 1))  # one sampled token was never ingested
    state = PromptCacheState()
    # Publication labels the slot with the consumed tokens only.
    state.update(sampled[: apc.serial_cache_boundary(layers)], layers)
    state.serial_apc_hash = 7
    manager = apc.APCManager(num_blocks=2, block_size=16)
    pool = serial.SerialSlotPool(
        manager,
        max_hot=1,
        limit_bytes=64 << 30,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reader=lambda: 0,
    )
    # M87 s2: the parked entry is the chat's record, compacted in place.
    record = serial.ChatRecord(state, extra_hash=7)
    pool.records.append(record)
    assert pool._compacted(record, release=True)
    assert pool.records == [record] and not record.hot
    assert record.boundary == consumed
    assert apc.serial_cache_boundary(record.compact) == consumed
    assert record.tokens == tuple(sampled[:consumed])


# ---------------------------------------------------------------------------
# Per-layer ownership: a byte-accounting fake allocator
# ---------------------------------------------------------------------------


class _Ledger:
    def __init__(self):
        self.live = 0
        self.peak = 0

    def buffer(self, nbytes):
        return _Buf(self, nbytes)


class _Buf:
    def __init__(self, ledger, nbytes):
        self.ledger, self.nbytes = ledger, nbytes
        ledger.live += nbytes
        ledger.peak = max(ledger.peak, ledger.live)

    def __del__(self):
        self.ledger.live -= self.nbytes


SOURCE, FLOOR = 100, 1000


def _per_layer(layers, ledger, on_layer):
    return serial.convert_layers(
        layers,
        lambda src, targets: ledger.buffer(FLOOR),
        release=True,
        nbytes=lambda b: b.nbytes,
        sync=lambda: None,
        on_layer=on_layer,
    )


def _stage_all_first(layers, ledger, on_layer):
    # Negative control: stage the whole compact cache before growing the floor.
    staged = [ledger.buffer(b.nbytes) for b in layers]
    out = []
    for i in range(len(layers)):
        out.append(ledger.buffer(FLOOR))
        layers[i] = None
        on_layer(i)
    del staged
    return out


def _check_ownership(convert, count=6):
    ledger = _Ledger()
    layers = [ledger.buffer(SOURCE) for _ in range(count)]
    refs = [weakref.ref(b) for b in layers]
    excess = []

    def on_layer(i):
        # After layer i commits its old backing is unreferenced...
        assert refs[i]() is None, f"layer {i} source still referenced"
        # ...and nothing beyond the committed floors and the remaining
        # sources is live.
        committed = (i + 1) * FLOOR + (count - i - 1) * SOURCE
        excess.append(ledger.live - committed)
        assert ledger.live == committed, (i, ledger.live, committed)

    result = convert(layers, ledger, on_layer)
    # In flight at any moment: one layer's source plus one destination.
    steady = count * SOURCE
    assert ledger.peak <= max(steady, (count - 1) * FLOOR) + SOURCE + FLOOR
    assert all(r() is None for r in refs)
    assert ledger.live == count * FLOOR
    del result
    assert ledger.live == 0
    return excess


def test_per_layer_ownership_at_every_handoff():
    assert _check_ownership(_per_layer) == [0] * 6


def test_stage_all_negative_control_fails_the_ownership_check():
    with pytest.raises(AssertionError):
        _check_ownership(_stage_all_first)


def test_real_layers_are_released_as_each_layer_commits():
    floor, boundary = 2048, 700
    entry = apc._clone_prompt_cache_for_apc(
        _layout("cachelist", boundary, floor), compact=True
    )
    refs = [weakref.ref(layer) for layer in entry]
    seen = []

    def on_layer(i):
        gc.collect()
        seen.append(refs[i]() is None)

    restored = serial.expand_layers(entry, floor, move=True, on_layer=on_layer)
    assert seen == [True] * len(refs)
    assert apc.serial_cache_boundary(restored) == boundary
    gc.collect()
    assert all(r() is None for r in refs)


# ---------------------------------------------------------------------------
# Part-way failures (T2): never a half-converted cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("move", [True, False], ids=["moved", "copied"])
def test_injected_failure_at_every_layer_index(move):
    floor, boundary = 512, 200
    entry = apc._clone_prompt_cache_for_apc(
        _layout("cachelist", boundary, floor)
        + [_fill(lm.PreallocKVCache(floor), boundary)],
        compact=True,
    )
    count = len(entry)
    for k in range(count):
        layers = list(apc._clone_prompt_cache_for_apc(entry, compact=True))
        refs = [weakref.ref(layer) for layer in layers]

        def fault(kind, i, k=k):
            if i == k:
                raise MemoryError(f"injected at {kind} layer {i}")

        serial.conversion_fault_hook = fault
        with pytest.raises(MemoryError):
            serial.expand_layers(layers, floor, move=move)
        serial.conversion_fault_hook = None
        if move:
            assert layers == []  # the moved source is gone with the chat
            gc.collect()
            assert all(r() is None for r in refs)
        else:
            assert len(layers) == count and all(layer is not None for layer in layers)
            _assert_equal(layers, entry)  # an interior checkpoint stays intact


def test_compaction_failure_at_every_layer_index():
    floor, boundary = 512, 200
    for k in range(3):
        slot = _layout("cachelist", boundary, floor) + [
            _fill(lm.PreallocKVCache(floor), boundary)
        ]

        def fault(kind, i, k=k):
            if kind == "compact" and i == k:
                raise RuntimeError("injected")

        serial.conversion_fault_hook = fault
        with pytest.raises(RuntimeError):
            serial.compact_layers(slot, release=True)
        serial.conversion_fault_hook = None
        assert slot == []


def test_measure_conversion_reports_one_window():
    floor, boundary = 1024, 300
    entry = apc._clone_prompt_cache_for_apc(
        _layout("fp16", boundary, floor), compact=True
    )
    restored, record = serial.measure_conversion(
        "restore", entry, capacity=floor, move=True
    )
    assert apc.serial_cache_boundary(restored) == boundary
    assert record["kind"] == "restore" and record["outcome"] == "done"
    assert record["largest_allocated"] >= record["largest_released"] > 0
    assert record["peak"] >= max(record["start_active"], record["end_active"])
    with pytest.raises(ValueError):
        serial.measure_conversion("prefill", [])
