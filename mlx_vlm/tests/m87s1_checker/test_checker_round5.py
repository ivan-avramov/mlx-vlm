"""Checker (M87 s1, delivery 6, fix round 5 / C462): tests of behaviour written against the spec
(v0.3.5 scope 5 bold sentence, class-ordered drops, scope 7 ``elapsed_s``), before the fix was applied.

(a) The invariant, by sweep: for EVERY threshold, a request the pool admits leaves resident bytes
    such that start + (floor growth still to come) + an independent LOWER bound of one step's
    staged bytes (rows x vocab x 4: the logits of one chunk, which every forward stages) + the
    allocator-cache allowance <= threshold.  Otherwise the pool must refuse.  The bound used here
    is the checker's own, never the candidate's; it is a floor of the true transient, so a pool
    that passes it has not shown the bound is sufficient, only that it charges something.
(b) Class order of the manager's own eviction paths and the pool's.
(c) The served pool refuses a model whose text dimensions are not derivable.
(d) ``elapsed_s`` on every window kind and every place windows are published.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate import dispatch
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm

H = 11
FLOOR = 2048
CHUNK = 64
VOCAB = 800  # the scaled "V": a chunk's logits are CHUNK * VOCAB * 4 bytes
ALLOWANCE = 100_000
A = list(range(10_000, 10_000 + FLOOR))
B = list(range(20_000, 20_000 + FLOOR))
C = list(range(30_000, 30_000 + FLOOR))
D = list(range(40_000, 40_000 + FLOOR))
N = list(range(50_000, 50_000 + FLOOR))

# A text config at the scale of the synthetic caches (for the fixed pool only).
DIMS = dict(
    hidden_size=8,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=4,
    intermediate_size=8,
    vocab_size=VOCAB,
)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    # The served attention policy forces large native score matrices fused (V runs fused_v1, a
    # 256 MiB cap); scale that cap with the synthetic model so scores do not dwarf everything.
    monkeypatch.setattr(serial, "_FUSED_V1_SCORE_BYTES", 1 << 15, raising=False)
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    with mx.stream(mx.cpu):
        yield
    mx.set_cache_limit(before)
    serial.conversion_fault_hook = None


def _extend(layer, count):
    start = layer.offset
    x = mx.arange(start * 32, (start + count) * 32).reshape(1, 1, count, 32)
    layer.update_and_fetch(
        ((x % 53 - 26) / 16).astype(mx.float16),
        ((x % 31 - 15) / 32).astype(mx.float16),
    )
    mx.eval(layer.state)


def _layers(n):
    kv = lm.PreallocKVCache(FLOOR)
    _extend(kv, n)
    return [kv]


def _compact(n):
    return apc._clone_prompt_cache_for_apc(_layers(n), compact=True)


def _state(tokens):
    state = PromptCacheState(rewind_enabled=True)
    state.update(list(tokens), _layers(len(tokens)))
    state.serial_apc_hash = H
    return state


class _Bytes:
    """Scripted resident bytes: hot slots + warm entries (+ the lease's own restored cache)."""

    def __init__(self):
        self.pool = None

    def __call__(self):
        pool = self.pool
        hot = sum(
            serial._slot_bytes(s.state) for s in pool.slots if s.state.cache is not None
        )
        total = hot + pool._warm_bytes()
        lease = pool.lease
        if (
            lease is not None
            and lease.slot is not None
            and lease.slot not in pool.slots
        ):
            if lease.slot.state.cache is not None:
                total += serial._slot_bytes(lease.slot.state)
        return total


def _workspace():
    """The pool's workspace on the fixed tree, None where the tree has no such notion."""
    build = getattr(serial, "serial_step_workspace", None)
    if build is None:
        return None
    return build(
        SimpleNamespace(config=SimpleNamespace(**DIMS)),
        FLOOR,
        CHUNK,
        attention_policy="fused_v1",
    )


def _pool(*, max_hot=2, limit=1 << 40):
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    reader = _Bytes()
    kwargs = {}
    workspace = _workspace()
    if workspace is not None:
        kwargs["workspace"] = workspace
    pool = serial.SerialSlotPool(
        manager,
        max_hot=max_hot,
        limit_bytes=limit,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reserve_bytes=ALLOWANCE,
        floor_bytes=serial._slot_bytes(_state(A[:16])),
        reader=reader,
        **kwargs,
    )
    reader.pool = pool
    manager.memory_plan.observe_cache(_layers(16), 16)
    return pool, reader


def _limit(pool, limit):
    pool.limit_bytes = int(limit)
    pool.manager._serial_limit_bytes = int(limit)


def _park(pool, state):
    pool.begin_request(None)
    pool.lease = serial.SerialLease(
        slot=serial.HotSlot(state), route="live", written=True
    )
    pool.end_request(True)
    return next(s for s in pool.slots if s.state is state)


def _interior(pool, tokens):
    assert pool.manager._store_serial_exact(
        tuple(tokens), _layers(len(tokens)), extra_hash=H, root=False
    )


def _select(pool, tokens):
    reports = []
    restored, n = pool.select(
        list(tokens),
        extra_hash=H,
        maximum=len(tokens) - 1,
        capacity=FLOOR,
        chunk_size=CHUNK,
        suffix_is_text_only=lambda n: True,
        prime_rope=lambda: True,
        report=lambda route, b, layers=0, reason="none", replay=0: reports.append(
            (route, b)
        ),
        probe=dispatch._probe_live_prefix,
        restore_live=dispatch._restore_live_prefix,
    )
    return restored, n, reports


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


def _warm(pool):
    with pool.manager.lock:
        return {
            (e.token_ids[0], len(e.token_ids)): e.parked
            for e in pool.manager._exact_cache.values()
        }


# ---------------------------------------------------------------------------
# (a) the invariant, on the three shapes of the record
# ---------------------------------------------------------------------------


def _shape_two_A():
    """two/A/t2: two hot chats at (nearly) full floor, a warm store with an old parked entry and the
    hot chat B's interior checkpoints; a cold request for a new chat."""
    pool, reader = _pool()
    _park(pool, _state(A))
    _park(pool, _state(B))
    pool.manager.store_parked(D[:1500], _compact(1500), extra_hash=H)
    _interior(pool, B[:1024])
    _interior(pool, B[:2000])
    return pool, reader, C[:2000]


def _shape_two_B():
    """two/B/t2: the returning chat's parked entry is restored while two short chats are hot and
    their interior checkpoints fill the warm store."""
    pool, reader = _pool()
    pool.manager.store_parked(D[:400], _compact(400), extra_hash=H)
    _park(pool, _state(A[:300]))
    _interior(pool, A[:200])
    _park(pool, _state(B[:300]))
    _interior(pool, B[:200])
    _interior(pool, B[:250])
    return pool, reader, D[:400] + N[:1200]


def _shape_three_C():
    """three/C/t2: a third chat arrives at max_hot 2; the LRU hot chat is compacted for the count."""
    pool, reader = _pool(max_hot=2)
    _park(pool, _state(A[:300]))
    _interior(pool, A[:200])
    _park(pool, _state(B[:300]))
    _interior(pool, B[:200])
    _interior(pool, B[:250])
    pool.manager.store_parked(D[:900], _compact(900), extra_hash=H)
    return pool, reader, C[:2000]


SHAPES = [_shape_two_A, _shape_two_B, _shape_three_C]


def _sweep(shape):
    """Every threshold from 'no room at all' to 'ample'; returns (admitted, violations)."""
    probe, reader, tokens = shape()
    start = reader()
    suffix = len(tokens)
    rows = min(CHUNK, suffix)
    staged = 4 * rows * VOCAB  # the checker's lower bound of one chunk's logits
    top = start + 6_000_000
    admitted, violations = [], []
    step = max(1, (top - start) // 300)
    for limit in range(start, top, step):
        pool, reader, tokens = shape()
        _limit(pool, limit)
        pool.begin_request(None)
        try:
            _, _, reports = _select(pool, tokens)
        except (apc.APCAdmissionError, apc.APCColdCapacityError):
            pool.end_request(False)
            continue
        slot = pool.lease.slot
        grow = (
            serial._slot_bytes(PromptCacheState())
            if slot.state.cache is not None
            else 0
        )
        # A cold slot is allocated at its floor by the first chunk: charge it if not yet resident.
        pending = pool.floor_bytes if slot.state.cache is None else grow
        after = reader() + pending + staged + pool.reserve_bytes
        admitted.append((limit, reports))
        if after > limit:
            violations.append((limit, reports, after - limit))
        pool.end_request(False)
    return admitted, violations


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: s.__name__)
def test_every_admitted_request_leaves_room_for_its_first_chunk_and_the_allowance(
    shape,
):
    """INVARIANT (spec v0.3.5, scope 5): across every threshold, a served request's resident bytes
    plus what its prefill chunk stages plus the allocator-cache allowance stay within the
    threshold; where that cannot hold the request is refused.  Fails where the pool charges the
    allowance only as slack the chunk's workspace also consumes."""
    admitted, violations = _sweep(shape)
    assert admitted, "the sweep never admitted anything: the scenario proves nothing"
    assert not violations, (
        f"{len(violations)} of {len(admitted)} admitted thresholds leave less than the staged chunk "
        f"+ allowance free; first: limit={violations[0][0]} short by {violations[0][2]} bytes "
        f"route={violations[0][1]}"
    )


def test_a_threshold_that_fits_after_drops_serves_cold_and_drops_warm_first():
    """NEW (scope 5 order): two/A/t2 at a threshold where start + floor + allowance fits but the
    chunk's logits do not: the request is served by dropping warm entries (never refused while
    droppable entries remain), not admitted over the limit."""
    pool, reader, tokens = _shape_two_A()
    staged = 4 * CHUNK * VOCAB
    # The old charge fits with this much slack; the staged chunk does not.
    base = max(pool.floor_bytes, 0)
    _limit(pool, reader() + base + pool.reserve_bytes + staged // 2)
    pool.begin_request(None)
    _, _, reports = _select(pool, tokens)
    assert reports == [("cold", 0)]
    assert reader() + pool.floor_bytes + staged + pool.reserve_bytes <= pool.limit_bytes
    assert _losses(pool), "nothing was dropped to make room for the chunk"
    assert all(reason == "evicted" for _, reason in _losses(pool))


def test_an_mtp_verify_step_is_admitted_only_with_its_staged_rows_and_both_heads_free():
    """INVARIANT (scope 5, MTP verify): for every threshold, admit_decode either refuses or leaves
    resident + the verify block's logits (one head, rows x vocab x 4: a floor of the truth) +
    the allowance <= the threshold."""
    rows = 5
    staged = 4 * rows * VOCAB
    violations, admitted = [], 0
    probe, probe_reader = _pool(max_hot=2)
    _park(probe, _state(A[:300]))
    growth = probe.manager.memory_plan.serial_bytes(
        _state(A[:300]).cache, 300, FLOOR * 2, rows, live=True
    )
    centre = probe_reader() + growth + ALLOWANCE
    for limit in range(centre - 3 * staged, centre + 600_000, 1_000):
        pool, reader = _pool(max_hot=2, limit=limit)
        state = _state(A[:300])
        _park(pool, state)
        pool.begin_request(None)
        pool.lease = serial.SerialLease(slot=pool.slots[0], route="live", written=True)
        try:
            pool.admit_decode(state.cache, 300, FLOOR * 2, rows)
        except apc.APCAdmissionError:
            pool.end_request(False)
            continue
        admitted += 1
        after = reader() + growth + staged + pool.reserve_bytes
        if after > limit:
            violations.append((limit, after - limit))
        pool.end_request(False)
    assert admitted, "never admitted: the scenario proves nothing"
    assert not violations, f"first violation (limit, short by): {violations[0]}"


def test_a_capture_inside_a_prefill_is_charged_with_the_prefill_that_follows_it():
    """INVARIANT (scope 5, captures): a capture made while a request prefills is skipped or makes
    room such that, with the copy resident, the rest of the prefill's chunk logits and the
    allowance still fit (the old charge was 2 x the copy only)."""
    violations, stored = [], 0
    size = 200 * 128  # the copy's bytes
    staged = 4 * CHUNK * VOCAB
    for slack in range(0, 3_000_000, 20_000):
        pool, reader = _pool(max_hot=2)
        _park(pool, _state(A[:300]))
        pool.begin_request(None)
        _limit(pool, reader() + 2 * size + pool.reserve_bytes + slack)
        pool.lease = serial.SerialLease(
            slot=serial.HotSlot(PromptCacheState()), route="cold", written=True
        )
        pool._prefill_plan = (
            (FLOOR, CHUNK, 1500) if hasattr(pool, "_prefill_plan") else None
        )
        before = len(pool.manager._exact_cache)
        ok = pool.manager._store_serial_exact(
            tuple(N[:200]), _layers(200), extra_hash=H, root=False
        )
        if ok and len(pool.manager._exact_cache) > before:
            stored += 1
            after = reader() + staged + pool.reserve_bytes
            if after > pool.limit_bytes:
                violations.append((slack, after - pool.limit_bytes))
        pool.end_request(False)
    assert stored, "no capture was ever stored: the scenario proves nothing"
    assert not violations, f"first violation (slack, short by): {violations[0]}"


# ---------------------------------------------------------------------------
# (b) class-ordered drops
# ---------------------------------------------------------------------------


def test_the_pools_drop_takes_a_hot_chats_interior_before_an_older_parked_entry():
    """NEW (scope 5): the oldest warm entry is a parked one; the youngest is an interior checkpoint
    of a hot chat.  The interior (a duplicate of the slot) is dropped first."""
    pool, _ = _pool(limit=1 << 40)
    pool.manager.store_parked(D[:100], _compact(100), extra_hash=H)  # oldest
    _park(pool, _state(B[:400]))
    _interior(pool, B[:300])
    assert pool._drop_lru_warm()
    assert _warm(pool) == {(D[0], 100): True}
    assert _losses(pool) == [(300, "evicted")]


def test_the_managers_idle_eviction_takes_a_hot_chats_interior_first():
    """NEW (scope 5, the manager's own path): ``_evict_idle_locked`` follows the class order."""
    pool, _ = _pool(limit=1 << 40)
    pool.manager.store_parked(D[:100], _compact(100), extra_hash=H)
    _park(pool, _state(B[:400]))
    _interior(pool, B[:300])
    with pool.manager.lock:
        pool.manager._evict_idle_locked()
    assert _warm(pool) == {(D[0], 100): True}


def test_the_capture_victim_loop_takes_a_hot_chats_interior_first():
    """NEW (scope 5, the manager's capture path): over the warm budget a capture evicts the hot
    chat's interior, not the older parked entry."""
    pool, _ = _pool(limit=1 << 40)
    pool.manager.store_parked(D[:100], _compact(100), extra_hash=H)
    _park(pool, _state(B[:400]))
    _interior(pool, B[:300])
    pool.manager.memory_max_bytes = pool.manager._resident_bytes_locked() + 50 * 128 - 1
    _interior(pool, C[:50])
    warm = _warm(pool)
    assert (D[0], 100) in warm and (B[0], 300) not in warm and (C[0], 50) in warm


def test_a_third_chat_does_not_cost_the_returning_chat_its_parked_entry_while_interiors_remain():
    """NEW (the run's scenario at scale): two hot chats each with interiors, a returning chat's
    parked entry (oldest), a third chat arrives cold under pressure that needs a few drops: every
    interior goes before the parked entry; each loss carries `evicted` and its boundary.
    """
    pool, reader = _pool(max_hot=3)  # room for the new chat by count: only bytes press
    pool.manager.store_parked(
        C[:1800], _compact(1800), extra_hash=H
    )  # the returning chat
    _park(pool, _state(A))
    _interior(pool, A[:1024])
    _park(pool, _state(B))
    _interior(pool, B[:1024])
    _interior(pool, B[:2000])
    # Pressure the old order resolves by dropping the oldest entry (the parked one, 230 KB) and the
    # fixed order resolves from the interiors (518 KB in all, of which the hot chat B's are 387 KB).
    required = pool.manager.memory_plan.serial_bytes(None, 0, FLOOR, CHUNK)
    cold = max(required, pool.floor_bytes)
    _limit(pool, reader() + pool.reserve_bytes + cold - 100_000)
    pool.begin_request(None)
    try:
        _select(pool, N[:2000])
    except (apc.APCAdmissionError, apc.APCColdCapacityError):
        pytest.fail("the request was refused although droppable interiors remained")
    warm = _warm(pool)
    assert (
        warm.get((C[0], 1800)) is True
    ), f"the returning chat's parked entry was dropped: {warm}"
    assert all(reason == "evicted" for _, reason in _losses(pool))


# ---------------------------------------------------------------------------
# (c) the served path refuses a model without text dimensions
# ---------------------------------------------------------------------------

SERIAL_ENV = {
    "APC_ENABLED": "1",
    "MLX_VLM_SERIAL_TEXT_APC": "1",
    "APC_DISK_ENABLED": "0",
}


@pytest.fixture
def env(monkeypatch):
    from mlx_vlm.tests import test_m87s1_config as cfg

    for name in cfg.CAPACITY + (serial.MAX_HOT_ENV, serial.MEMORY_LIMIT_ENV):
        monkeypatch.delenv(name, raising=False)
    for name in ("MLX_VLM_TQ4_ATTENTION", "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"):
        monkeypatch.delenv(name, raising=False)
    for name, value in cfg.SERIAL_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        serial, "measure_floor_bytes", lambda model, capacity, **kw: 3 << 30
    )
    return monkeypatch


def _host(manager, model):
    return SimpleNamespace(
        serial_prefix_policy=lambda: True,
        _serial_text_apc=lambda request=None: manager,
        model=model,
        kv_bits=None,
    )


@pytest.mark.parametrize(
    "model",
    [
        SimpleNamespace(),
        SimpleNamespace(config=SimpleNamespace()),
        SimpleNamespace(
            config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=4096))
        ),
    ],
    ids=["no-config", "empty-config", "partial-text-config"],
)
def test_the_served_path_refuses_a_model_whose_text_dimensions_are_not_derivable(
    env, model
):
    """NEW (C462 disposition): the served path never builds a pool that charges no step workspace;
    it refuses at load with the feasibility error and leaves no pool behind a half-built manager.
    """
    from mlx_vlm.server import generation

    manager = apc.from_env()
    env.setenv(serial.MEMORY_LIMIT_ENV, "45")
    env.setattr(mx, "get_active_memory", lambda: 20 << 30)
    env.setattr(mx, "get_cache_memory", lambda: 0)
    with pytest.raises(serial.APCSerialFeasibilityError):
        generation.ResponseGenerator._build_serial_pool(_host(manager, model))
    assert manager.serial_pool is None


# ---------------------------------------------------------------------------
# (d) elapsed_s on every window kind and every publication surface
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self, monkeypatch, start=100.0):
        self.now = start
        monkeypatch.setattr(serial, "window_clock", lambda: self.now, raising=False)
        monkeypatch.setattr(serial, "sync_streams", self.fence)

    def fence(self):
        self.now += 0.25
        return True


def test_every_window_kind_carries_a_float_elapsed_time(monkeypatch):
    """NEW (scope 7): admission, compact, restore, prefill, decode and retire windows each report a
    non-negative float ``elapsed_s``; consecutive windows share an edge, so the times add up to the
    span between the first opening edge and the last closing edge."""
    clock = _Clock(monkeypatch)
    windows = serial.MemoryWindows("kinds")
    opened = None
    for index, kind in enumerate(serial.WINDOW_KINDS):
        windows.begin(kind)
        if opened is None:
            opened = clock.now
        clock.now += 1.0 + index
    windows.close()
    records = [w.as_dict() for w in windows.windows]
    assert [r["kind"] for r in records] == list(serial.WINDOW_KINDS)
    for record in records:
        assert type(record.get("elapsed_s")) is float and record["elapsed_s"] >= 0.0
    assert sum(r["elapsed_s"] for r in records) == pytest.approx(clock.now - opened)


def test_a_conversions_window_includes_its_closing_fence(monkeypatch):
    """NEW (scope 7): a conversion window's time runs to its closing fence (the work, fences
    included), not to the last layer's return."""
    clock = _Clock(monkeypatch)
    layers = [_layers(300)[0] for _ in range(2)]
    _, record = serial.measure_conversion("compact", layers, release=True)
    assert type(record["elapsed_s"]) is float
    assert record["elapsed_s"] >= 0.25  # at least the closing fence
    assert record["elapsed_s"] == pytest.approx(clock.now - 100.0 - 0.25, abs=0.5)


def test_the_published_surfaces_all_carry_elapsed_s(monkeypatch, capsys):
    """NEW (scope 7): the pool's request report, the stderr line, /metrics latest and the terminal
    record carry the same ``elapsed_s`` as the window."""
    from mlx_vlm.server.generation import ServerMetricsStore, _build_metrics_envelope

    _Clock(monkeypatch)
    pool, _ = _pool()
    windows = serial.MemoryWindows("pub")
    windows.begin("prefill")
    windows.close()
    report = pool.request_report(windows)
    (window,) = report["windows"]
    assert type(window["elapsed_s"]) is float
    serial.print_memory_line("pub", report)
    line = capsys.readouterr().err.strip()
    prefix = "SABLE_APC request=pub memory "
    assert line.startswith(prefix)
    assert serial.json.loads(line[len(prefix) :])["windows"] == [window]
    envelope = _build_metrics_envelope(
        endpoint="/v1/chat/completions",
        model="m",
        stream=False,
        backend="cached_session",
        prompt_tokens=1,
        completion_tokens=1,
        generated_tokens=1,
        request_elapsed_s=1.0,
        request_started_s=0.0,
        apc_memory=report,
    )
    store = ServerMetricsStore()
    store.record_success(envelope)
    assert store.snapshot()["latest"]["apc_memory"]["windows"] == [window]
    store.record_apc_memory({"request_id": "pub", "apc_memory": report})
    (terminal,) = store.snapshot()["apc_memory_terminal"]
    assert terminal["apc_memory"]["windows"][0]["elapsed_s"] == window["elapsed_s"]


# ---------------------------------------------------------------------------
# The bound itself (delivery 6, item 3): a verify block on a gated-delta model
# ---------------------------------------------------------------------------


def test_a_verify_blocks_bound_covers_the_recurrent_states_every_gated_delta_layer_retains():
    """W1 (fixed in the final candidate; was a strict xfail in delivery 6): with V's gated-delta
    dimensions (48 value heads, 128 x 128 state, 64 layers in a 3:1 pattern) a 5-row verify block
    keeps (rows - 1) fp32 states in each of the 48 recurrent layers at once (~604 MB) plus the
    replaced initial states (~151 MB); the bound must be at least that, whatever else it counts.
    The config now names V's layer pattern (``full_attention_interval = 4``): without it the
    bound is not derivable and the served path refuses (follow-up 2)."""
    build = getattr(serial, "serial_step_workspace", None)
    if build is None:
        pytest.skip("no workspace bound on this tree")
    config = SimpleNamespace(
        hidden_size=64,
        num_hidden_layers=64,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        intermediate_size=64,
        vocab_size=64,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
    )
    workspace = build(SimpleNamespace(config=config), 262144, 512)
    state = 48 * 128 * 128 * 4
    gdn_layers = 48
    rows = 5
    retained = (
        gdn_layers * (rows - 1) * state + gdn_layers * state
    )  # intermediates + initials
    assert workspace.step_bytes(rows, 255_000, verify=True) >= retained
