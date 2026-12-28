"""M87 stage 3 (fork-only): joining and leaving a TurboQuant batch.

Four layers, each the cheapest that shows its behaviour:

* the engine (``BatchGenerator``) on a tiny hybrid model, run by the A2
  driver ``dev/m87s3_join_check.py`` against the released commit's join and
  leave (``_m87s3_tiny.as_released``): the success trace;
* ``BatchTurboQuantKVCache.extend`` / ``filter`` on every state type, and the
  unquantized last layer's join and leave, against the released methods:
  the traps;
* the price (``WorkerAdmission``) where it applies;
* the real worker loop (``ResponseGenerator``) on the tiny model: a layer's
  evaluation failing in a join, a leave or a pause (on the CPU), and the
  price against the true peak, a pause and resume, and three requests under
  a limit (on the GPU, whose kernels the price follows).
"""

import asyncio
import copy
import gc
import random
import threading
import time
import weakref
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace as NS

import httpx
import mlx.core as mx
import pytest

from mlx_vlm import turboquant as tq
from mlx_vlm.generate import ar
from mlx_vlm.models import cache
from mlx_vlm.server import generation, sessions
from mlx_vlm.server.generation import GenerationArguments as Args
from mlx_vlm.tests import _m87s3_tiny as tiny
from mlx_vlm.tests import test_m87s1_config as s1_config
from mlx_vlm.tests import test_m87s2_admission as s2
from mlx_vlm.tests.test_m87s1_config import env, fake_floor  # noqa: F401

_METAL = mx.metal.is_available  # before any test patches it
_ACTIVE, _CACHED = mx.get_active_memory, mx.get_cache_memory
_SECONDS = 60
_gpu = pytest.mark.skipif(not _METAL(), reason="the peak is the GPU's")

# ===========================================================================
# The success trace (A1, A2 on the engine)
# ===========================================================================

# Three rows of different length join one after the other (300, 700, then
# 1500 tokens); the last joiner leaves first, then the second.  The model's
# KV layers are large beside its weights (8 heads of 128) and its floor is
# the whole context (32768 tokens), so one layer of a row is 8 MB, a row 41
# MB and a whole-cache copy beside the group hundreds of MB.
_TRACE = {
    "model": {"layers": 8, "head_dim": 128, "kv_heads": 8},
    "lengths": [300, 700, 1500],
    "inserts": [0, 4, 8],
    "maxes": [60, 40, 12],
    "floor": 32768,
}
_KV = {"kv_bits": 4, "kv_quant_scheme": "turboquant", "quantized_kv_start": 0}


def _trace(released, digests):
    from mlx_vlm.tests.test_native_retention_capacity import tokenizer

    drv, rnd = tiny.driver(), random.Random(3)
    prompts = [[rnd.randrange(6, 256) for _ in range(n)] for n in _TRACE["lengths"]]
    with pytest.MonkeyPatch.context() as patch:
        if released:
            tiny.as_released(patch)
        return drv.run(
            tiny.tiny_model(**_TRACE["model"]),
            tokenizer(),
            prompts,
            _TRACE["inserts"],
            _TRACE["maxes"],
            kv_options=_KV,
            floor=_TRACE["floor"],
            prefill_step_size=512,
            digests=digests,
        )


@_gpu
def _raised(drv, record):
    """``record`` with the first change's peak one byte past its bound."""
    record = copy.deepcopy(record)
    w = record["windows"][0]
    w["peak_change"] += drv.window_bound(record, w) + 1 - drv.phase_above(w, "change")
    return record


def test_the_success_trace(device):
    """Two joins and two leaves, the last joiner leaving first: the driver's
    verdict (A2) holds: in the change and in the step phase of every window
    the memory beside the group stays within one layer of the group's rows
    plus one row plus 64 MiB, and the raw peak stays within the charge in
    force.  How far the released join and leave go past that bound depends on
    how fast the GPU frees (measured on the real weights, L86), so here a
    window raised past it is the known positive, for either side.
    After every change each row's state and next token equal the released
    commit's, and every KV layer, the fp16 last one included, holds rows x
    exactly the floor, where the released engine's did not."""
    runs = {
        (released, digests): _trace(released, digests)
        for released in (True, False)
        for digests in (False, True)
    }
    drv = tiny.driver()
    base, repair = runs[True, False], runs[False, False]
    ok, lines = drv.compare(_raised(drv, base), repair)
    assert ok, "\n".join(lines)
    assert not drv.compare(_raised(drv, base), _raised(drv, repair))[0]

    for run in runs.values():
        assert [w["kinds"] for w in run["windows"]] == [
            ["join"],
            ["join"],
            ["leave"],
            ["leave"],
        ]
        assert run["tokens"] == base["tokens"]
    for old, new in zip(runs[True, True]["windows"], runs[False, True]["windows"]):
        assert new["digests_change"] == old["digests_change"]
        assert new["digests_step"] == old["digests_step"]

    floor = _TRACE["floor"]
    for w in repair["windows"]:
        assert {length for _, length in w["capacities"]} == {floor}
        assert {rows for rows, _ in w["capacities"]} == {w["rows_after"]}
    lengths = {length for w in base["windows"] for _, length in w["capacities"]}
    assert lengths != {floor}  # the released leave kept a trimmed view


# ===========================================================================
# The traps, on the cache: every state type against the released methods
# ===========================================================================

_HEADS, _FLOOR = 2, 512


def _state(kind, rows, length, keys):
    def f(*tail):
        return mx.random.normal((rows, _HEADS, length, *tail), key=next(keys)).astype(
            mx.float16
        )

    def u(width):
        return mx.random.randint(
            0, 255, (rows, _HEADS, length, width), key=next(keys)
        ).astype(mx.uint8)

    if kind == "mse":
        return tq.TurboQuantMSEState(f(), u(4))
    if kind == "prod":
        return tq.TurboQuantProdState(f(), u(4), f(), u(2))
    if kind == "polar":
        return tq.TurboQuantPolarState(f(2), (u(2), u(1)))
    if kind == "polar_prod":
        polar = _state("polar", rows, length, keys)
        return tq.TurboQuantPolarProdState(f(), polar, f(), u(2))
    assert kind == "split"
    return tq.TurboQuantSplitState(
        _state("mse", rows, length, keys), _state("prod", rows, length, keys)
    )


def _cache(kinds, paddings, used, *, floor=_FLOOR, seed=0, storage=0):
    """A batch cache whose rows end at ``used`` (left padded by
    ``paddings``), its storage ``max(floor, used, storage)`` long."""
    keys = iter(mx.random.split(mx.random.key(seed), 64))
    c = tq.BatchTurboQuantKVCache([0] * len(paddings), bits=4, prealloc_tokens=floor)
    length = max(floor, used, storage)
    c.keys = _state(kinds[0], len(paddings), length, keys)
    c.values = _state(kinds[1], len(paddings), length, keys)
    c._idx = used
    c.left_padding = mx.array(paddings)
    c.offset = mx.array([used - p for p in paddings])
    c._refresh_fused_attention_eligibility()
    return c


def _leaves(state):
    out = []
    tq._map_state(state, lambda a, ndim: out.append(a) or a)
    return out


def _contents(c):
    """What a row reads: its used positions, offsets, padding, eligibility."""
    state = [
        _leaves(tq._slice_state(getattr(c, name), c._idx))
        for name in ("keys", "values")
    ]
    return (
        c._idx,
        c.offset.tolist(),
        c.left_padding.tolist(),
        c._fused_attention_eligible,
        state,
    )


def _assert_same(new, old):
    a, b = _contents(new), _contents(old)
    assert a[:4] == b[:4]
    for xs, ys in zip(a[4], b[4]):
        assert len(xs) == len(ys)
        for x, y in zip(xs, ys):
            assert x.shape == y.shape and mx.array_equal(x, y).item()


_KINDS = [
    ("mse", "mse"),
    ("prod", "mse"),
    ("polar", "polar"),
    ("polar_prod", "mse"),
    ("split", "split"),
    ("split", "mse"),  # mixed: split keys beside whole-bit values
]

# name: (the group's paddings and end, the joiner's, the floor)
_JOINS_ON_THE_CACHE = {
    "the incoming row longer": (([0], 100), ([0], 300), _FLOOR),
    "the incoming row shorter": (([0], 300), ([0], 100), _FLOOR),
    # The released join reserved 1.25 x the used part here: 600 > 512.
    "the group nearly full": (([0], 480), ([0], 100), _FLOOR),
    "a padded group": (([0, 40], 200), ([0], 120), _FLOOR),
    "past the floor": (([0], 300), ([0], 100), 256),
    "no floor": (([0, 30], 200), ([0], 120), 0),
}


@pytest.mark.parametrize("kinds", _KINDS, ids="-".join)
@pytest.mark.parametrize("case", list(_JOINS_ON_THE_CACHE))
def test_a_join_reads_as_the_released_one_in_exactly_the_floor(kinds, case):
    (pad_a, end_a), (pad_b, end_b), floor = _JOINS_ON_THE_CACHE[case]
    new, old = (_cache(kinds, pad_a, end_a, floor=floor) for _ in range(2))
    joiner = [_cache(kinds, pad_b, end_b, floor=floor, seed=1) for _ in range(2)]
    new.extend(joiner[0])
    tiny.released_extend(old, joiner[1])
    _assert_same(new, old)
    if floor and max(end_a, end_b) <= floor:  # one floor per row
        assert tq._state_length(new.keys) == tq._state_length(new.values) == floor
    else:  # past the floor or without one: as today
        assert tq._state_length(new.keys) == tq._state_length(old.keys)


# name: (paddings, end, kept rows, floor, storage)
_LEAVES_ON_THE_CACHE = {
    "the longest leaves (trimmed)": ([0, 50, 80], 300, [1, 2], _FLOOR, 0),
    "without a left trim (a gather only)": ([0, 50, 80], 300, [0, 2], _FLOOR, 0),
    "a padded survivor": ([0, 50, 80], 300, [2], _FLOOR, 0),
    # Storage a released join left past the floor (the released leave kept it).
    "from storage past the floor": ([0, 50, 80], 300, [1, 2], _FLOOR, 600),
    "untrimmed from storage past the floor": ([0, 50, 80], 300, [0, 2], _FLOOR, 600),
    # The group full: the survivors' positions fit, so they stay in the floor.
    "a full group trimmed": ([0, 2, 9], _FLOOR, [1, 2], _FLOOR, 0),
    "past the floor": ([0, 10, 20], 300, [1, 2], 256, 0),
    "no floor": ([0, 50, 80], 300, [1, 2], 0, 0),
}


@pytest.mark.parametrize("kinds", _KINDS, ids="-".join)
@pytest.mark.parametrize("case", list(_LEAVES_ON_THE_CACHE))
def test_a_leave_reads_as_the_released_one_in_exactly_the_floor(kinds, case):
    paddings, end, keep, floor, storage = _LEAVES_ON_THE_CACHE[case]
    new, old = (
        _cache(kinds, paddings, end, floor=floor, storage=storage) for _ in range(2)
    )
    kept = mx.array(keep, mx.int32)
    new.filter(kept)
    tiny.released_filter(old, kept)
    _assert_same(new, old)
    if floor and new._idx <= floor:
        assert tq._state_length(new.keys) == tq._state_length(new.values) == floor
    else:
        assert tq._state_length(new.keys) == tq._state_length(old.keys)


@pytest.mark.parametrize(
    "bits", [(4, None, None), (3.5, None, None), (4, 4, 3)], ids=["4", "3.5", "k4v3"]
)
def test_real_codecs_join_grow_by_decoding_and_leave_as_released(bits):
    """The codecs' own states (whole, split and mixed key/value bits): a
    prefilled row joins a decoding one, the group decodes past the floor and
    grows as today, and a leave past the floor keeps today's storage."""
    total, key_bits, value_bits = bits
    engines = []
    for released in (False, True):
        mx.random.seed(7)
        caches = [
            tq.BatchTurboQuantKVCache(
                [0], total, prealloc_tokens=64, key_bits=key_bits, value_bits=value_bits
            )
            for _ in range(2)
        ]
        for c, n in zip(caches, (40, 25)):
            kv = mx.random.normal((1, _HEADS, n, 64)).astype(mx.float16)
            c.update_and_fetch(kv, kv)
        group, joiner = caches
        (tiny.released_extend if released else tq.BatchTurboQuantKVCache.extend)(
            group, joiner
        )
        lengths = [tq._state_length(group.keys)]
        for _ in range(30):  # 40 + 30 positions: past the 64-token floor
            kv = mx.random.normal((2, _HEADS, 1, 64)).astype(mx.float16)
            group.update_and_fetch(kv, kv)
        lengths.append(tq._state_length(group.keys))
        kept = mx.array([0], mx.int32)  # unpadded: still 70 positions
        (tiny.released_filter if released else tq.BatchTurboQuantKVCache.filter)(
            group, kept
        )
        lengths.append(tq._state_length(group.keys))
        engines.append((group, lengths))
    (new, new_lengths), (old, old_lengths) = engines
    _assert_same(new, old)
    assert new_lengths[0] == 64  # the join: exactly the floor
    assert new_lengths[1:] == old_lengths[1:]  # growth and the leave past it


def test_a_side_with_rows_but_no_storage_is_refused_before_anything_changes():
    group = _cache(("mse", "mse"), [0], 100)
    bare = tq.BatchTurboQuantKVCache([0], bits=4, prealloc_tokens=_FLOOR)

    def held(c):
        return [id(c.keys), id(c.values), id(c.offset), id(c.left_padding), c._idx]

    before = held(group)
    for left, right in ((group, bare), (bare, group)):
        with pytest.raises(ValueError, match="rows but no storage"):
            left.extend(right)
    assert held(group) == before
    assert bare.keys is None and bare.batch_size == 1

    # The engine refuses it before its row lists change, and stays usable.
    batch = NS(prompt_cache=[group], uids=[1])
    with pytest.raises(ValueError, match="rows but no storage"):
        ar.GenerationBatch.extend(batch, NS(prompt_cache=[bare], uids=[2]))
    assert batch.uids == [1] and batch.prompt_cache == [group]
    assert getattr(batch, "_broken", None) is None

    # A side with neither rows nor storage joins as before.
    empty = tq.BatchTurboQuantKVCache([], bits=4, prealloc_tokens=_FLOOR)
    group.extend(empty)
    assert group.batch_size == 1 and tq._state_length(group.keys) == _FLOOR


# -- the unquantized last layer (``BatchKVCache``, upstream's file unchanged) --
def _kv(paddings, used, floor, seed=0, storage=0):
    keys = iter(mx.random.split(mx.random.key(seed), 2))
    c = cache.BatchKVCache(list(paddings), prealloc_tokens=floor)
    shape = (len(paddings), _HEADS, max(floor, used, storage), 16)
    c.keys = mx.random.normal(shape, key=next(keys)).astype(mx.float16)
    c.values = mx.random.normal(shape, key=next(keys)).astype(mx.float16)
    c._idx = used
    c.offset = mx.array([used - p for p in paddings])
    return c


def _kv_reads(c):
    """What the rows read after one more decoded position."""
    step = mx.ones((c.keys.shape[0], _HEADS, 1, 16), mx.float16)
    keys, values = c.update_and_fetch(step, step)
    return c._idx, c.offset.tolist(), c.left_padding.tolist(), keys, values


def _assert_reads_alike(new, old):
    a, b = _kv_reads(new), _kv_reads(old)
    assert a[:3] == b[:3]
    for x, y in zip(a[3:], b[3:]):
        assert x.shape == y.shape and mx.array_equal(x, y).item()


@pytest.mark.parametrize(
    "case",
    [
        (([0], 100), ([0], 300)),
        (([0, 40], 200), ([0], 120)),
        (([0], 300), ([0, 5], 100)),
    ],
    ids=["incoming longer", "a padded group", "a padded joiner"],
)
def test_the_last_layer_joins_into_exactly_the_floor(case):
    (pad_a, end_a), (pad_b, end_b) = case
    new, old = (_kv(pad_a, end_a, _FLOOR) for _ in range(2))
    joiners = [_kv(pad_b, end_b, _FLOOR, seed=1) for _ in range(2)]
    assert ar._join_kv_into_floor(new, joiners[0])
    old.extend(joiners[1])  # upstream's join
    assert new.keys.shape[2] == new.values.shape[2] == _FLOOR
    _assert_reads_alike(new, old)
    assert new.keys.shape[2] == _FLOOR  # the next position written in place


@pytest.mark.parametrize(
    "paddings, end, keep",
    [
        ([0, 50, 80], 300, [1, 2]),  # trimmed
        ([0, 50, 80], 300, [0, 2]),  # a gather only
        # Review S2: a leave at the floor with 2 padding positions leaves
        # 2046 of 2048; upstream's view then grows by a step at the next one.
        ([0, 2, 9], _FLOOR, [1, 2]),
    ],
    ids=["trimmed", "gather", "full group (S2)"],
)
def test_the_last_layer_leaves_into_exactly_the_floor(paddings, end, keep):
    new, old = (_kv(paddings, end, _FLOOR) for _ in range(2))
    kept = mx.array(keep, mx.int32)
    assert ar._filter_kv_into_floor(new, kept)
    old.filter(kept)  # upstream's leave
    assert new.keys.shape[2] == _FLOOR
    _assert_reads_alike(new, old)
    assert new.keys.shape[2] == _FLOOR  # no growth while the positions fit
    if end == _FLOOR:
        assert old.keys.shape[2] > _FLOOR  # upstream's grew


def test_the_last_layer_keeps_upstreams_way_past_the_floor_or_without_one():
    assert not ar._join_kv_into_floor(_kv([0], 600, 512), _kv([0], 100, 512, 1))
    assert not ar._join_kv_into_floor(_kv([0], 100, 0), _kv([0], 100, 0, 1))
    assert not ar._filter_kv_into_floor(_kv([0, 1], 600, 512), mx.array([1]))


# ===========================================================================
# The price where it applies
# ===========================================================================


@pytest.mark.parametrize(
    "kind, prealloc, plain",
    [
        (None, 512, True),
        ("mtp", 512, True),
        ("suffix", 512, True),
        ("dflash", 512, False),
        (None, 256, False),  # a floor short of the context: stage 2's price
    ],
    ids=["plain", "mtp", "suffix", "dflash", "short floor"],
)
def test_the_new_price_holds_wherever_joined_requests_decode_plainly(
    env, fake_floor, kind, prealloc, plain
):
    """A served MTP predictor never speculates in a batch (``mtp_batched``) and a
    suffix one never reaches the batch engine: their joins are the repaired
    ones, so they are priced as such.  DFlash batches, and a floor short of
    the context, keep stage 2's price."""
    manager = s1_config.apc.from_env()
    s1_config._serving(env)
    env.setenv("KV_PREALLOC_TOKENS", str(prealloc))
    env.setenv("MAX_KV_SIZE", "512")
    env.setattr(s1_config.serial, "measure_pinned_floor_bytes", lambda *a, **k: 100)
    env.setattr(s1_config.serial, "measure_layer_floor_bytes", lambda *a, **k: (7, 64))
    env.setattr(s1_config.serial, "measure_packed_tile", lambda *a, **k: (0, 0))
    host = s1_config._host(manager)
    host.kv_bits, host.kv_quant_scheme = 4, "turboquant"
    host.draft_kind = kind
    if kind is not None:
        host.draft_model = s1_config._drafter(
            **s1_config.TEXT_DIMS, num_key_value_heads=2, head_dim=16
        )
    pool = generation.ResponseGenerator._build_serial_pool(host)
    assert pool.pinned_floor_bytes == 100
    assert (pool.layer_floor_bytes, pool.decode_kv_elements) == (
        (7, 64) if plain else (0, 0)
    )


def test_a_rows_prompt_part_is_given_back_at_its_first_token():
    """A4: the prompt part (a prefill chunk's workspace, two copies of the
    embeddings) is charged until the row's first token; then it is given
    back once and whoever waits is looked at again (``version``).  A joiner
    raises its peer to its own step share, and the share follows the path
    that runs: a lone row takes the fused kernels (its step workspace only),
    joined rows the dequantised one."""
    from mlx_vlm import apc_admission

    pool = NS(
        floor_bytes=1000,
        layer_floor_bytes=100,
        decode_kv_elements=8,
        pinned_floor_bytes=0,
        workspace=NS(capacity=4096),
        step_workspace=lambda rows, context, **kw: 10,
        prefill_workspace=lambda suffix, context, chunk=None: 50,
    )
    led = apc_admission.WorkerAdmission(pool, NS(config=NS(hidden_size=4)))
    key = ("ordinary",)
    lone = led.charge_for(prompt_tokens=100, max_tokens=10, key=key)
    assert lone.layered and lone.prompt == 50 + 2 * 100 * 4 * 4  # fp32: unknown
    assert lone.kv == 1000 + 10 and lone.nbytes == lone.kv + lone.prompt
    led.charges.append(lone)
    version = led.version
    led.first_token(lone)
    assert (lone.nbytes, lone.prompt, led.version) == (lone.kv, 0, version + 1)
    led.first_token(lone)  # once only
    assert (lone.nbytes, led.version) == (lone.kv, version + 1)

    joiner = led.charge_for(prompt_tokens=3000, max_tokens=10, key=key)
    share = max(12 * 8 * 3072, apc_admission._IN_FLIGHT // 2)
    assert joiner.kv == 1000 + 10 + share and joiner.width == 3010
    assert joiner.raises == [(lone, joiner.kv - lone.kv)]


# ===========================================================================
# The worker loop
# ===========================================================================


@pytest.fixture
def device():
    saved = mx.default_device()
    yield
    mx.set_default_device(saved)


def _worker(monkeypatch, serial, capacity=4096):
    """The tiny real CPU worker on the TurboQuant layout (six layers: three
    recurrent, two TurboQuant, the last fp16), with or without APC and its
    serial pool."""
    from mlx_vlm.tests import test_native_retention_capacity as retention

    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.setattr(retention, "LIMIT", capacity)
    return retention.worker(
        retention.tokenizer(),
        lambda: tiny.tiny_model(layers=6, head_dim=32, kv_heads=1),
        serial,
        True,
        capacity,
    )


@contextmanager
def _gpu_worker(monkeypatch, capacity, **model):
    """The tiny real worker with APC and its pool on the GPU (the kernels and
    the step workspace a server has), its floor the whole context, the true
    allocator read and no limit."""
    from mlx_vlm.tests import test_native_retention_capacity as retention

    def factory():
        mx.metal.is_available = _METAL  # the worker's own patch restores it
        tiny._clear_kernels()
        mx.set_default_device(mx.gpu)
        return tiny.tiny_model(positions=capacity, **model)

    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.setattr(retention, "LIMIT", capacity)
    with retention.worker(retention.tokenizer(), factory, True, True, capacity) as (
        worker,
        patch,
    ):
        patch.setattr(mx, "get_active_memory", _ACTIVE)
        patch.setattr(mx, "get_cache_memory", _CACHED)
        pool = worker.worker_admission.pool
        assert pool.layer_floor_bytes and pool.decode_kv_elements
        pool.limit_bytes = 1 << 40
        yield worker, patch


class _Row:
    """One ``words``-token request on the real worker, read on its own thread."""

    def __init__(self, worker, name, words, budget, finished):
        self.name, self.budget, self.tokens, self.error = name, budget, 0, None
        prompt = " ".join(f"word{i % 200}" for i in range(words))
        args = Args(max_tokens=budget, temperature=0, logit_bias=dict(s2._NO_STOP))
        _, reader = worker.generate(prompt, None, None, args)

        def read():
            try:
                for _ in reader:
                    self.tokens += 1
                finished.append(name)
            except Exception as error:  # reported by the test
                self.error = error

        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()


def _ended(clients, deadline):
    for client in clients:
        client.thread.join(max(0.1, deadline - time.monotonic()))
        assert not client.thread.is_alive(), f"{client.name} did not end"
        assert client.error is None and client.tokens == client.budget


@_gpu
def test_the_price_covers_the_true_peak_of_short_rows_beside_a_wide_one(
    monkeypatch, device
):
    """A4 on the real worker and allocator: two short requests join a wide
    one (7000 of 8192 tokens) and leave before it.  In every interval of the
    ledger the true peak is within the charges in force; and the price
    without the decode share (the floor and the larger of one layer and the
    step workspace) falls short of it at the wide group: the known positive."""
    deadline = time.monotonic() + _SECONDS
    finished, short = [], []
    with _gpu_worker(monkeypatch, 8192, layers=8, head_dim=128, kv_heads=8) as (
        worker,
        patch,
    ):
        led, pool = worker.worker_admission, worker.worker_admission.pool
        meter = s2._Meter(worker, patch, _ACTIVE)
        close, decide = meter.close, led.decide
        layered = []

        def closing(edge):
            if meter.base is not None:  # what the share adds to the charges
                plain = [
                    pool.floor_bytes
                    + max(pool.layer_floor_bytes, pool.step_workspace(1, c.width))
                    for c in led.charges
                ]
                short.append(sum(max(0, c.kv - p) for c, p in zip(led.charges, plain)))
            close(edge)

        def deciding(charge, windows=None):
            layered.append(charge.layered)
            return decide(charge, windows)

        meter.close, led.decide = closing, deciding
        wide = _Row(worker, "W", 7000, 60, finished)
        s2._until(lambda: wide.tokens >= 3, deadline)
        rows = [_Row(worker, "S1", 100, 30, finished)]
        rows.append(_Row(worker, "S2", 150, 20, finished))
        _ended([wide, *rows], deadline)
    assert finished[-1] == "W" and layered == [True] * 3
    assert [d[0] for d in meter.decisions] == ["admit"] * 3
    meter.check(pool.floor_bytes, tight=float("inf"))
    joined = [(r, s) for r, s in zip(meter.rows, short) if r[3] > 1]
    assert any(peak > bound - s for (_, peak, bound, _), s in joined), meter.rows


class _Group:
    """The largest number of rows the worker decoded together."""

    def __init__(self, worker):
        self.most, publish = 0, worker._publish

        def counting(responses, active, engine):
            self.most = max(self.most, len(active))
            return publish(responses, active, engine)

        worker._publish = counting


_A3 = [(1500, 100), (800, 100), (400, 100)]  # (prompt words, max tokens)
# The first model's sizes (A3's): a floor of the whole context, the fp16 last
# layer's row (the largest layer, pinned at its floor in a batch), and the
# elements of a layer's keys and values per token (20.5 KB of a decode
# step's dequantisation per token and row, 10 bytes each).
_FIRST_MODEL = {
    "floor_bytes": 5_320_000_000,
    "layer_floor_bytes": 1_070_000_000,
    "pinned_floor_bytes": 1_070_000_000,
    "decode_kv_elements": 2048,
}


def _priced(pool, model, layered):
    """What the third row needs beside the first two, every prompt part still
    held (the latest the third can arrive), by the new price or the released
    one."""
    from mlx_vlm import apc_admission

    stub = copy.copy(pool)
    stub.make_room, stub.hold_cache_limit = (lambda nbytes: True), (lambda: None)
    if not layered:
        stub.layer_floor_bytes = 0
    led = apc_admission.WorkerAdmission(stub, model)
    for words, budget in _A3:
        charge = led.charge_for(
            prompt_tokens=words, max_tokens=budget, key=("ordinary",)
        )
        need = sum(c.nbytes for c in led.charges) + charge.nbytes
        assert led.decide(charge) == "admit"
    return need


def test_three_requests_that_fit_by_the_new_price_decode_in_one_batch(
    monkeypatch, device
):
    """A3, hermetic: three ``/v1/completions`` requests together on the real
    worker, its pool sized as the first model's, under a limit the three fit
    in by the new price: they are decoded in one batch.  Under the same
    limit, the released price makes the third wait for a row to end."""
    from mlx_vlm.tests.test_native_retention_capacity import app

    async def together():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=60
        ) as client:
            return await asyncio.gather(
                *(
                    client.post(
                        "/v1/completions",
                        json=dict(
                            model="oracle-qwen",
                            prompt=" ".join(f"word{i % 200}" for i in range(words)),
                            max_tokens=budget,
                            temperature=0,
                            logit_bias={str(k): v for k, v in s2._NO_STOP.items()},
                        ),
                    )
                    for words, budget in _A3
                )
            )

    seen = {}
    with _worker(monkeypatch, True) as (worker, _):
        led, pool = worker.worker_admission, worker.worker_admission.pool
        assert pool.layer_floor_bytes  # the floor is the whole context here
        for name, value in _FIRST_MODEL.items():
            setattr(pool, name, value)
        new, released = (_priced(pool, worker.model, x) for x in (True, False))
        assert new < released, (new, released)
        # Resident: what the engines hold (no weights or records here).
        pool.reader = lambda: sum(led._held(k) for k in {c.key for c in led.charges})
        pool.limit_bytes = pool.reserve_bytes + (new + released) // 2
        decide = led.decide
        for name, layer_bytes in (("new", pool.layer_floor_bytes), ("released", 0)):
            pool.layer_floor_bytes = layer_bytes
            decisions, group = [], _Group(worker)

            def deciding(charge, windows=None):
                decisions.append(decide(charge, windows))
                return decisions[-1]

            led.decide = deciding
            responses = asyncio.run(together())
            assert [r.status_code for r in responses] == [200] * 3, responses[0].text
            seen[name] = (group.most, "wait" in decisions)
            worker.__dict__.pop("_publish")
    assert seen == {"new": (3, False), "released": (2, True)}, (new, released)


@pytest.mark.parametrize(
    "where,serial",
    [("extend", True), ("filter", True), ("extend", False)],
    ids=["mid-join", "mid-leave", "mid-join-apc-off"],
)
def test_the_failure_trace(monkeypatch, device, where, serial):
    """Layer 2's evaluation fails in the middle of a join (or a leave) while
    the worker loop runs: every client of the batch gets the error; the group
    is dropped with no further filter, removal or evaluation of it; its
    arrays and charges are released; an idle chat of the pool is untouched;
    the next request on the same worker is answered.  With APC off the same
    holds (there is no pool and no ledger there)."""
    deadline = time.monotonic() + _SECONDS
    with _worker(monkeypatch, serial) as (worker, patch):
        pool = worker.serial_pool if serial else None
        admission = worker.__dict__.get("worker_admission")
        if pool is not None:
            pool.limit_bytes = 1 << 40
            idle = s2._post(
                "/v1/chat/completions",
                dict(
                    model="oracle-qwen",
                    messages=[{"role": "user", "content": "word20 word21 word22"}],
                    max_tokens=3,
                    temperature=0,
                ),
                headers={"x-apc-tenant": "oracle-owner", "x-mlx-vlm-chat-id": "idle"},
            )
            assert idle.status_code == 200, idle.text
            before = s2._state(pool)
            assert [r.chat_id for r in pool.records] == ["idle"]
        fault = _Fault(patch, where)
        finished = []
        first = s2._Client(worker, "A", 400, finished)
        s2._until(lambda: first.tokens >= 5, deadline)
        if where == "extend":
            fault.arm()
            second = s2._Client(worker, "B", 400, finished)
        else:
            second = s2._Client(worker, "B", 12, finished)
            s2._until(lambda: second.tokens >= 2, deadline)
            fault.arm()  # B's end is the next leave
        fault.check([first, second], finished, deadline)
        if admission is not None:
            s2._until(lambda: not admission.charges, deadline)
        if pool is not None:
            assert s2._state(pool) == before  # the idle chat is untouched
        third = s2._Client(worker, "C", 5, finished)
        third.thread.join(max(0.1, deadline - time.monotonic()))
        assert third.error is None and third.tokens == 5 and finished == ["C"]


def test_a_leave_that_fails_while_pausing_ends_the_whole_batch(monkeypatch, device):
    """A5 (review S4): two continuations of one batch pause in the same pass
    of the worker loop and the first one's leave fails part way: both get the
    error, the batch is dropped at once, nothing suspends, filters or
    evaluates it again, its charges go, and the next request is answered."""
    deadline = time.monotonic() + _SECONDS
    with _worker(monkeypatch, True) as (worker, patch):
        worker.serial_pool.limit_bytes = 1 << 40
        admission = worker.worker_admission
        hold, held, go, groups_seen = Event(), Event(), Event(), []
        schedule = generation.ResponseGenerator._schedule_continuations

        def gated(self, groups, suspended, capacity, decisions=None):
            if hold.is_set() and not go.is_set():
                held.set()
                assert go.wait(max(0.1, deadline - time.monotonic()))
                groups_seen.append(
                    sorted(len(a) for e, a in groups.values() if e is not None)
                )
            return schedule(self, groups, suspended, capacity, decisions)

        patch.setattr(generation.ResponseGenerator, "_schedule_continuations", gated)
        finished, clients = [], []
        for name in "AB":
            session = sessions.InferenceSession()
            session.owner = worker
            clients.append(s2._Client(worker, name, 400, finished, session=session))
        s2._until(lambda: min(c.tokens for c in clients) >= 3, deadline)
        fault = _Fault(patch, "filter")
        suspend = generation.BatchGenerator.suspend

        def suspending(engine, uid):
            fault.note("suspend")
            return suspend(engine, uid)

        patch.setattr(generation.BatchGenerator, "suspend", suspending)
        hold.set()
        assert held.wait(max(0.1, deadline - time.monotonic()))
        for client in clients:  # both pause before the pass reads them
            client.session.pause(client.session.lease)
        fault.arm()
        go.set()
        fault.check(clients, finished, deadline)
        assert groups_seen == [[2]]  # one batch of the two, paused in one pass
        s2._until(lambda: not admission.charges and not admission.paused, deadline)
        third = s2._Client(worker, "C", 5, finished)
        third.thread.join(max(0.1, deadline - time.monotonic()))
        assert third.error is None and third.tokens == 5 and finished == ["C"]


@_gpu
def test_a_continuation_paused_and_resumed_stays_within_its_charge(monkeypatch, device):
    """G2: on this layout through the worker, a continuation pauses (its
    leave goes layer by layer), and resumes into a row running beside it (a
    join); at every interval of the ledger the true peak is within the
    charges and the checkpoints held (continuations keep stage 2's price)."""
    finished = []
    deadline = time.monotonic() + _SECONDS
    with _gpu_worker(monkeypatch, 4096, layers=8, head_dim=128, kv_heads=8) as (
        worker,
        patch,
    ):
        meter = s2._Meter(worker, patch, _ACTIVE)
        session = sessions.InferenceSession()
        session.owner = worker
        paused = s2._Client(worker, "A", 600, finished, session=session, pause_at=40)
        other = s2._Client(worker, "B", 1500, finished)
        s2._until(paused.paused.is_set, deadline)
        s2._until(lambda: worker.worker_admission.paused, deadline)
        s2._until(lambda: other.tokens >= 400, deadline)
        paused.resume(finished)
        _ended([paused, other], deadline)
        floor = worker.worker_admission.pool.floor_bytes
    assert [d[0] for d in meter.decisions] == ["admit"] * 3
    assert {e for e, *_ in meter.rows} >= {"suspend", "resume"}
    meter.check(floor, tight=float("inf"))


class _Fault:
    """Layer ``k``'s evaluation fails in the first join or leave (``where``)
    after ``arm()``; records what touches the batch from then until the
    worker has dropped the group."""

    def __init__(self, patch, where, k=2):
        self.where, self.k, self.calls = where, k, 0
        self.armed = self.raised = self.dropped = False
        self.after, self.inside, self.batch, self.engine_left = [], False, None, None
        settle, ev, aev = ar._settle_layer, mx.eval, mx.async_eval
        method = getattr(ar.GenerationBatch, where)
        remove = ar.BatchGenerator.remove
        fail = generation.ResponseGenerator._fail_group

        def settled(entry):
            self.note("settle")
            if self.armed and self.inside and not self.raised:
                self.calls += 1
                if self.calls == self.k:
                    self.raised = True
                    raise RuntimeError("injected: a layer's evaluation failed")
            return settle(entry)

        def changing(batch, *args, **kwargs):
            self.note(where)
            self.inside = True
            try:
                return method(batch, *args, **kwargs)
            finally:
                self.inside = False

        def other(name, original):
            def call(*args, **kwargs):
                self.note(name)
                return original(*args, **kwargs)

            return call

        def failed(worker, groups, key, error, *args, **kwargs):
            engine = groups[key][0]
            if self.raised and engine is not None and self.batch is None:
                self.batch = weakref.ref(engine._generation_batch)
            out = fail(worker, groups, key, error, *args, **kwargs)
            if self.raised:
                self.engine_left = groups[key][0]
                self.dropped = True
            return out

        patch.setattr(ar, "_settle_layer", settled)
        patch.setattr(ar.GenerationBatch, where, changing)
        other_name = "filter" if where == "extend" else "extend"
        patch.setattr(
            ar.GenerationBatch,
            other_name,
            other(other_name, getattr(ar.GenerationBatch, other_name)),
        )
        patch.setattr(ar.BatchGenerator, "remove", other("remove", remove))
        patch.setattr(mx, "eval", other("eval", ev))
        patch.setattr(mx, "async_eval", other("async_eval", aev))
        patch.setattr(generation.ResponseGenerator, "_fail_group", failed)

    def note(self, name):
        if self.raised and not self.dropped:
            self.after.append(name)

    def arm(self):
        self.armed = True

    def check(self, clients, finished, deadline):
        """Every client got the error; the engine was dropped and nothing
        touched it after the failure; its arrays went with it."""
        for client in clients:
            client.thread.join(max(0.1, deadline - time.monotonic()))
            assert not client.thread.is_alive(), f"{client.name} did not end"
        assert self.raised and finished == []
        for client in clients:
            assert "injected" in str(client.error), client.error
        s2._until(lambda: self.dropped, deadline)
        assert self.engine_left is None  # the engine was dropped
        assert self.after == [], self.after  # nothing touched it after
        # Its arrays go with it: the loop's last name for the engine is
        # rebound on its next pass, with no request needed.
        assert self.batch is not None
        while gc.collect() is not None and self.batch() is not None:
            assert time.monotonic() < deadline, "the dropped batch is still held"
            time.sleep(0.01)
