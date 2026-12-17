"""M87 stage 1, fix round 5 (C462): the threshold held as the windows'
total-resident bound.

Item 1: every admission charges the allocator-cache allowance as resident and
the step's transient workspace (prefill chunk at the request's context, MTP
verify, a capture's copy and the prefill that follows it; a capture is charged
when it is made, never reserved at admission); the after-load check and the warm budget count the same terms.
Item 2: warm drops go by class (interiors of a hot chat, other interiors,
parked entries), oldest first within a class.

Synthetic small fp16 caches on CPU drive ``SerialSlotPool`` with a real
``APCManager`` warm store and a scripted resident reader (base + every hot
floor + every warm entry + the leased request's own bytes).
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
CHUNK = 512
WEIGHTS = 10 << 20
A = list(range(10_000, 10_000 + FLOOR))
B = list(range(20_000, 20_000 + FLOOR))
C = list(range(30_000, 30_000 + FLOOR))
D = list(range(40_000, 40_000 + FLOOR))
N = list(range(50_000, 50_000 + FLOOR))


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    with mx.stream(mx.cpu):
        yield
    mx.set_cache_limit(before)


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
    """Scripted resident bytes: weights + hot floors + warm entries + the
    leased request's own allocation (``extra``)."""

    def __init__(self):
        self.pool = None
        self.extra = 0

    def __call__(self):
        pool = self.pool
        hot = sum(
            serial._slot_bytes(s.state) for s in pool.slots if s.state.cache is not None
        )
        return WEIGHTS + hot + pool._warm_bytes() + self.extra


class _Workspace:
    """A fixed workspace figure standing in for the model-derived bound."""

    def __init__(self, prefill, step=0, load=None):
        self.prefill, self.step = prefill, step
        self.load = prefill if load is None else load
        self.calls = []

    def prefill_bytes(self, suffix, context, chunk=None):
        self.calls.append(("prefill", suffix, context, chunk))
        return self.prefill

    def step_bytes(self, rows, context, *, verify=False, verify_rows=None):
        self.calls.append(("step", rows, context, verify))
        return self.step

    def load_bytes(self):
        return self.load


def _pool(*, max_hot=3, limit=1 << 40, reserve=100_000, workspace=None):
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    reader = _Bytes()
    pool = serial.SerialSlotPool(
        manager,
        max_hot=max_hot,
        limit_bytes=limit,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reserve_bytes=reserve,
        floor_bytes=serial._slot_bytes(_state(A[:16])),
        reader=reader,
        workspace=workspace,
    )
    reader.pool = pool
    # The served layout is known (as after the first served request).
    manager.memory_plan.observe_cache(_layers(16), 16)
    return pool, reader


def _limit(pool, limit):
    """Move the threshold (the pool's and the manager's copy of it)."""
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


def _select(pool, tokens, **kw):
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
        **kw,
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


def _cold_charge(pool, tokens):
    """The cold floor and the first chunk's KV, as the memory plan charges."""
    memory = pool.manager.memory_plan
    required = memory.serial_bytes(None, 0, FLOOR, min(CHUNK, len(tokens)))
    return max(required, pool.floor_bytes)


def _captures(pool, tokens, count=serial.SERIAL_CAPTURE_BUDGET):
    memory = pool.manager.memory_plan
    return count * sum(c.footprint(len(tokens)) for c in memory.components)


# ---------------------------------------------------------------------------
# Item 1: the allowance and every step's workspace are charged before the step
# ---------------------------------------------------------------------------


def _two_hot_full_warm(workspace, deficit):
    """The ``capacity/two/A/t2`` shape at small scale: two hot chats at full
    floor (their compaction saves nothing), a warm store holding an old
    chat's parked entry and the hot chat B's two interior checkpoints, and a
    cold prefill of a new chat whose floor + chunk KV + allowance fits today
    but whose chunk workspace overshoots the limit by ``deficit``."""
    pool, reader = _pool(workspace=workspace)
    _park(pool, _state(A))
    _park(pool, _state(B))
    pool.manager.store_parked(D[:1500], _compact(1500), extra_hash=H)  # oldest
    _interior(pool, B[:1024])
    _interior(pool, B[:2000])
    tokens = C[:2000]
    base = _cold_charge(pool, tokens)
    extra = workspace.prefill
    _limit(pool, reader() + base + pool.reserve_bytes + extra - deficit)
    return pool, reader, tokens, base


def test_a_cold_long_prefill_drops_warm_entries_before_it_starts():
    """``two/A/t2``: start + floor + chunk KV + allowance fits, the chunk
    workspace does not.  Room is made before the prefill starts: B's
    interiors (duplicates of its hot slot) go first, the older parked entry
    survives, and the whole step fits under the limit."""
    workspace = _Workspace(prefill=300_000)
    # More than B's first interior (1024 x 128 B), at most both of them.
    pool, reader, tokens, base = _two_hot_full_warm(workspace, deficit=290_000)
    assert pool.fits(base)  # today's charge: nothing would be dropped
    pool.begin_request(None)
    _, n, reports = _select(pool, tokens)
    assert reports == [("cold", 0)] and n == 0
    assert ("prefill", 2000, 2000, CHUNK) in workspace.calls
    assert _losses(pool) == [(1024, "evicted"), (2000, "evicted")]
    assert _warm(pool) == {(D[0], 1500): True}  # the parked entry survives
    assert len(pool.slots) == 2  # both hot chats intact
    step = base + workspace.prefill
    assert reader() + step + pool.reserve_bytes <= pool.limit_bytes


def test_a_cold_long_prefill_with_an_empty_warm_store_drops_nothing():
    workspace = _Workspace(prefill=300_000)
    pool, reader = _pool(workspace=workspace)
    _park(pool, _state(A))
    _park(pool, _state(B))
    tokens = C[:2000]
    step = _cold_charge(pool, tokens) + workspace.prefill
    _limit(pool, reader() + step + pool.reserve_bytes)  # inclusive
    pool.begin_request(None)
    _, _, reports = _select(pool, tokens)
    assert reports == [("cold", 0)]
    assert _losses(pool) == [] and len(pool.slots) == 2


def _cold_beside_a_parked_entry(workspace):
    """Another chat's interior D (an interval interior: round 6 ranks an
    interval capture below another chat's parked entry, C464) is warm; a cold
    2000-token prefill of C is admitted on its own charge (floor + chunk KV +
    workspace + allowance) with ``SLACK`` to spare: it fits with D kept, but
    not with even one capture's room on top, which dropping D would make."""
    pool, reader = _pool(workspace=workspace)
    _interior(pool, D[:1500])
    tokens = C[:2000]
    step = _cold_charge(pool, tokens) + workspace.prefill
    _limit(pool, reader() + step + pool.reserve_bytes + SLACK)
    one = _captures(pool, tokens, count=1)
    assert not pool.fits(step + one)  # one capture's room: not without a drop
    assert one <= SLACK + 1500 * 128  # ... which dropping D would make
    return pool, reader, tokens


#: Below one capture's copy (1024 x 128 B) plus a chunk; above one capture's
#: reservation less D's bytes.
SLACK = 100_000


def test_a_cold_prefill_keeps_a_parked_entry_until_a_capture_needs_its_room():
    """No capture room is reserved at admission (C462 follow-up): D stays
    warm through admission; the first interior capture is charged when it is
    made (copy + the prefill that follows) and only then drops D, with the
    loss recorded at D's boundary."""
    workspace = _Workspace(prefill=200_000)
    pool, reader, tokens = _cold_beside_a_parked_entry(workspace)
    pool.begin_request(None)
    _, _, reports = _select(pool, tokens)
    assert reports == [("cold", 0)]
    assert _losses(pool) == [] and _warm(pool) == {(D[0], 1500): False}
    # The prefill runs to its first capture point; the leased floor is written.
    cache = _layers(1024)
    reader.extra = lm.cache_nbytes(cache)
    assert _warm(pool) == {(D[0], 1500): False}  # still kept mid-prefill
    size = pool.manager.memory_plan.serial_snapshot_bytes(cache, 1024)
    charge = pool.capture_charge(size, cache, 1024)
    assert not pool.fits(charge)  # this capture is what needs D's room
    stored = pool.manager._store_serial_exact(
        tuple(tokens[:1024]), cache, extra_hash=H, root=False
    )
    assert stored
    assert _losses(pool) == [(1500, "evicted")]
    assert _warm(pool) == {(C[0], 1024): False}


def test_negative_control_a_capture_reservation_at_admission_drops_the_entry(
    monkeypatch,
):
    """Round 5's first answer (capture room reserved before the prefill; here
    even a single capture's compact bytes) drops D at admission and fails the
    scenario above."""
    original = serial.SerialSlotPool.prefill_workspace

    def reserving(self, suffix, context, chunk=None):
        footprint = sum(
            c.footprint(context) for c in self.manager.memory_plan.components
        )
        return original(self, suffix, context, chunk) + footprint

    monkeypatch.setattr(serial.SerialSlotPool, "prefill_workspace", reserving)
    with pytest.raises(AssertionError):
        test_a_cold_prefill_keeps_a_parked_entry_until_a_capture_needs_its_room()


def test_a_cold_prefill_whose_workspace_cannot_fit_is_refused_not_allocated():
    workspace = _Workspace(prefill=300_000)
    pool, reader = _pool(workspace=workspace)
    _park(pool, _state(A))
    tokens = C[:2000]
    _limit(pool, reader() + _cold_charge(pool, tokens) + pool.reserve_bytes)
    pool.begin_request(None)
    with pytest.raises(apc.APCColdCapacityError):
        _select(pool, tokens)
    assert _losses(pool) == []


def test_a_live_continuation_charges_its_prefill_workspace():
    """A hot slot continued at its boundary: its suffix prefill's workspace is
    charged with the chunk's KV (room made from the warm store first)."""
    workspace = _Workspace(prefill=200_000)
    pool, reader = _pool(workspace=workspace)
    slot = _park(pool, _state(A[:1000]))
    pool.manager.store_parked(D[:1500], _compact(1500), extra_hash=H)
    tokens = A[:1000] + C[:100]
    need = pool.manager.memory_plan.serial_bytes(
        slot.state.cache, 1000, FLOOR, 100, live=True
    )
    _limit(pool, reader() + need + pool.reserve_bytes + 100_000)
    pool.begin_request(None)
    _, n, reports = _select(pool, tokens)
    assert reports == [("live", 1000)] and pool.lease.slot is slot
    assert ("prefill", 100, 1100, CHUNK) in workspace.calls
    assert _losses(pool) == [(1500, "evicted")]
    total = reader() + need + workspace.prefill + pool.reserve_bytes
    assert total <= pool.limit_bytes


def test_a_live_continuations_mtp_verify_block_makes_room_for_its_workspace():
    """Decode admission of an MTP verify block charges the step's workspace
    (verify=True: target and drafter heads) on top of the KV rows; room is
    made by a warm drop before decode starts."""
    workspace = _Workspace(prefill=0, step=150_000)
    pool, reader = _pool(workspace=workspace)
    slot = _park(pool, _state(A[:1000]))
    pool.manager.store_parked(D[:1500], _compact(1500), extra_hash=H)
    pool.begin_request(None)
    _select(pool, A[:1000] + C[:10])
    pool.lease.written = True
    cache = slot.state.cache
    _extend(cache[0], 10)
    rows = 5
    kv = pool.manager.memory_plan.serial_bytes(
        cache, cache[0].offset, FLOOR, rows, live=True
    )
    _limit(pool, reader() + kv + pool.reserve_bytes + 100_000)
    assert pool.fits(kv)  # the rows alone fit: today nothing is dropped
    charge = pool.admit_decode(cache, cache[0].offset, FLOOR, rows)
    assert charge == kv + workspace.step
    assert ("step", rows, 1010 + rows, True) in workspace.calls
    assert _losses(pool) == [(1500, "evicted")]
    assert reader() + charge + pool.reserve_bytes <= pool.limit_bytes


def _in_prefill(workspace, *, droppable):
    """A cold 2000-token prefill leased, its floor allocated, at its first
    interior capture (boundary 1024)."""
    pool, reader = _pool(workspace=workspace)
    if droppable:
        # An older interval interior: an interval capture displaces only
        # entries ranked before it (C464).
        _interior(pool, D[:1500])
    pool.begin_request(None)
    tokens = C[:2000]
    _select(pool, tokens)
    assert pool.lease.route == "cold"
    cache = _layers(1024)
    reader.extra = lm.cache_nbytes(cache)  # the leased floor, being written
    size = pool.manager.memory_plan.serial_snapshot_bytes(cache, 1024)
    rest = (
        pool.manager.memory_plan.serial_bytes(cache, 1024, FLOOR, CHUNK, live=True)
        + workspace.prefill
    )
    assert rest > size  # the prefill after the copy needs more than its transient
    # The copy and its transient (today's 2 x size) fit; copy + rest does not.
    _limit(pool, reader() + 2 * size + pool.reserve_bytes + 1)
    return pool, reader, tokens, cache, size, rest


def test_a_capture_inside_a_prefill_charges_the_prefill_that_follows_it():
    workspace = _Workspace(prefill=200_000)
    pool, reader, tokens, cache, size, rest = _in_prefill(workspace, droppable=True)
    assert pool.capture_charge(size, cache, 1024) == size + rest
    stored = pool.manager._store_serial_exact(
        tuple(tokens[:1024]), cache, extra_hash=H, root=False
    )
    assert stored
    assert _losses(pool) == [(1500, "evicted")]  # room made before the copy
    # After the copy, the rest of the prefill still fits under the limit.
    assert reader() + rest + pool.reserve_bytes <= pool.limit_bytes


def test_a_capture_whose_copy_and_following_prefill_cannot_fit_is_skipped():
    workspace = _Workspace(prefill=300_000)
    pool, reader, tokens, cache, size, rest = _in_prefill(workspace, droppable=False)
    stored = pool.manager._store_serial_exact(
        tuple(tokens[:1024]), cache, extra_hash=H, root=False
    )
    assert not stored and _losses(pool) == [] and _warm(pool) == {}


def test_load_feasibility_and_warm_budget_count_the_allowance_and_one_chunk():
    """A threshold that cannot hold weights + one floor + the allowance + one
    prefill chunk's workspace refuses at load with the named error; the warm
    budget is what remains of the threshold after weights, one floor and the
    allowance (C464: no step workspace is reserved in it)."""
    gib = 1 << 30
    workspace = _Workspace(prefill=gib // 2)

    def make(limit):
        return serial.SerialSlotPool(
            apc.APCManager(num_blocks=2, block_size=16),
            max_hot=2,
            limit_bytes=limit,
            state_factory=PromptCacheState,
            baseline_bytes=20 * gib,
            floor_bytes=5 * gib,
            reserve_bytes=gib,
            reader=lambda: 0,
            workspace=workspace,
        )

    exact = 20 * gib + 5 * gib + gib + gib // 2
    with pytest.raises(serial.APCSerialFeasibilityError, match="workspace"):
        make(exact - 1).check_feasible()
    ok = make(exact)
    ok.check_feasible()
    assert ok.warm_budget == gib // 2  # the chunk's workspace is not reserved
    roomy = make(45 * gib)
    assert roomy.warm_budget == 45 * gib - (20 * gib + 5 * gib + gib)
    assert roomy.manager.memory_max_bytes == roomy.warm_budget
    assert roomy.health()["warm_budget_bytes"] == roomy.warm_budget


# ---------------------------------------------------------------------------
# Item 1: the workspace bound itself (model config + step, never measured)
# ---------------------------------------------------------------------------

#: V's text dimensions (Qwen3.8-27B, qwen3_5 hybrid; tq4_fast's N_Q / N_KV /
#: HEAD_DIM are the same shapes).
V_TEXT = dict(
    hidden_size=5120,
    intermediate_size=17408,
    num_hidden_layers=64,
    num_attention_heads=24,
    num_key_value_heads=4,
    head_dim=256,
    vocab_size=248320,
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    full_attention_interval=4,  # qwen3_5: every 4th layer full attention
)
V_CAPACITY = 262_144


def _v_workspace(**options):
    text = SimpleNamespace(**V_TEXT)
    model = SimpleNamespace(config=SimpleNamespace(text_config=text))
    defaults = dict(
        kv_bits=4,
        kv_quant_scheme="turboquant",
        tq4_mode=object(),
        attention_policy=SimpleNamespace(name="fused_v1"),
    )
    defaults.update(options)
    return serial.serial_step_workspace(model, V_CAPACITY, 512, **defaults)


def test_the_bound_for_v_covers_p2s_scratch_logits_and_activations():
    ws = _v_workspace()
    rows, context = 512, 255_006
    token = 4 * rows * (248320 + 72 * 5120 + 3 * 17408 + 16480)
    scratch = 2 * 4 * V_CAPACITY * 256 * 2  # two capacity-sized fp16 arrays
    assert scratch == 1 << 30
    recurrent = 48 * 128 * 128 * 4 + 3 * (2 * 16 * 128 + 48 * 128) * 4
    total = ws.prefill_bytes(255_006, context, 512)
    assert total == token + scratch + 2 * rows * 24 * 256 * 4 + 2 * recurrent
    # The run's prefill windows rose at most 1.6 GB above start + floor +
    # captures; the bound is above that and below the 2 GiB a second scratch
    # pair would add on top.
    assert 1_600_000_000 < total < 3 << 30
    assert ws.load_bytes() == ws.prefill_bytes(V_CAPACITY, V_CAPACITY)


def test_the_bound_follows_the_m72_routes_for_verify_and_short_chunks():
    """Verify blocks never take p2s (matrix unit, D2 or per-query singletons);
    a 2..5-row prefill chunk past 2048 keys takes the matrix unit, a shorter
    context the capacity-sized p2s scratch."""
    ws = _v_workspace()
    scratch = 1 << 30
    rows, context = 5, 255_011
    token = 4 * rows * (2 * 248320 + 72 * 5120 + 3 * 17408 + 16480)
    native = 2 * rows * 24 * 256 * 4 + 24 * 1024 * 258 * 4
    native += 2 * rows * 24 * context * 4  # scores + probabilities, under 2**28
    recurrent = 2 * (48 * 128 * 128 * 4 + 3 * (2 * 16 * 128 + 48 * 128) * 4)
    verify = ws.step_bytes(rows, context, verify=True)
    # Follow-up 2 (W1): plus the states the 48 gated-delta layers retain.
    assert verify == token + native + recurrent + ws.retained_bytes(rows)
    assert verify - ws.retained_bytes(rows) < scratch
    assert ws.step_bytes(3, 4096) < scratch < ws.step_bytes(3, 2048)
    assert ws.step_bytes(1, context, verify=True) < verify


def test_the_bound_grows_with_rows_and_context_and_never_reads_a_request():
    ws = _v_workspace(tq4_mode=None)  # the dequantised fallback
    assert ws.step_bytes(512, 200_000) > ws.step_bytes(512, 100_000)
    assert ws.step_bytes(1024, 100_000) > ws.step_bytes(512, 100_000)
    assert ws.step_bytes(5, 100_000, verify=True) > ws.step_bytes(5, 100_000)
    # The prefill bound is the full chunk at the end context.
    assert ws.prefill_bytes(10_000, 100_000, 512) == ws.step_bytes(512, 100_000)
    assert ws.prefill_bytes(100, 100_000, 512) == ws.step_bytes(100, 100_000)


def test_no_text_dimensions_means_no_bound():
    assert serial.serial_step_workspace(SimpleNamespace(), 1024, 512) is None
    pool, _ = _pool()
    assert pool.prefill_workspace(100, 100) == 0 and pool.load_workspace_bytes == 0


# ---------------------------------------------------------------------------
# Item 2: class-ordered warm eviction
# ---------------------------------------------------------------------------


def test_a_third_long_chat_drops_interiors_before_the_returning_chats_parked_entry():
    """Two long chats hot at ``max_hot 2``, each with interior checkpoints
    (interval interiors: captured with no request's prompt end); an older
    chat P parked.  A third chat N arrives cold: A (LRU) is compacted for the
    count, then room is made by dropping interval interiors oldest first (C464
    amends round 5's "a hot chat's interiors first"); P's parked entry and
    A's survive while an interior checkpoint remains droppable."""
    workspace = _Workspace(prefill=500_000)
    pool, reader = _pool(max_hot=2, workspace=workspace)
    pool.manager.store_parked(C[:1800], _compact(1800), extra_hash=H)  # P
    _park(pool, _state(A))
    _interior(pool, A[:1024])
    _interior(pool, A[:2000])
    _park(pool, _state(B))
    _interior(pool, B[:1024])
    _interior(pool, B[:2000])
    tokens = N[:2000]
    base = _cold_charge(pool, tokens) + workspace.prefill
    # A's compaction at its full floor is byte-neutral and its staging layer
    # fits; the cold step then needs more than two and at most three of the
    # interiors in the drop order (oldest first: A's two, then B's oldest).
    two = (1024 + 2000) * 128
    three = two + 1024 * 128
    slack = base - (two + three) // 2
    _, stage, _ = pool._compact_plan(pool.slots[0])
    assert slack >= stage
    _limit(pool, reader() + pool.reserve_bytes + slack)
    pool.begin_request(None)
    _, _, reports = _select(pool, tokens)
    assert reports == [("cold", 0)]
    assert [s.state.token_ids[0] for s in pool.slots] == [B[0]]
    lost = _losses(pool)
    assert lost == [(1024, "evicted"), (2000, "evicted"), (1024, "evicted")]
    warm = _warm(pool)
    assert warm[(C[0], 1800)] is True and warm[(A[0], FLOOR)] is True
    assert (A[0], 1024) not in warm and (A[0], 2000) not in warm
    assert (B[0], 1024) not in warm
    assert warm[(B[0], 2000)] is False  # the youngest interior still held


def test_eviction_order_is_by_class_then_age():
    """C464: interval interiors first, oldest first, whether or not their
    chat is hot (round 5 put a hot chat's interiors first); parked entries
    after them."""
    pool, _ = _pool()
    pool.manager.store_parked(D[:100], _compact(100), extra_hash=H)  # oldest
    _interior(pool, C[:200])  # an interior of no hot chat
    _park(pool, _state(B[:400]))
    _interior(pool, B[:300])  # B is hot: no longer dropped first
    _interior(pool, C[:250])
    with pool.manager.lock:
        order = [
            (e.token_ids[0], len(e.token_ids))
            for _, e in pool.eviction_order(pool.manager._exact_cache.items())
        ]
    assert order == [(C[0], 200), (B[0], 300), (C[0], 250), (D[0], 100)]


def test_the_managers_own_eviction_follows_the_class_order():
    """``_evict_idle_locked`` (prepare_serial_cold / _make_room) and a
    capture's warm-budget victims drop in the same class order."""
    pool, _ = _pool()
    pool.manager.store_parked(D[:100], _compact(100), extra_hash=H)
    _park(pool, _state(B[:400]))
    _interior(pool, B[:300])
    with pool.manager.lock:
        pool.manager._evict_idle_locked()
    assert _warm(pool) == {(D[0], 100): True}
    assert _losses(pool) == [(300, "evicted")]
    # A capture over the warm budget: the hot chat's interior goes first.
    _interior(pool, B[:300])
    budget = pool.manager._resident_bytes_locked() + 50 * 128 - 1
    pool.manager.memory_max_bytes = budget
    _interior(pool, C[:50])
    assert _warm(pool) == {(D[0], 100): True, (C[0], 50): False}
    assert _losses(pool)[-1] == (300, "evicted")


def test_a_restore_source_stays_protected_under_the_class_order():
    """The entry being restored is never dropped to make its own room, even
    when it is the first entry of the first class."""
    pool, _ = _pool()
    _park(pool, _state(B[:400]))
    _interior(pool, B[:300])  # the source: an interior of the hot chat
    pool.manager.store_parked(D[:100], _compact(100), extra_hash=H)
    with pool.manager.lock:
        source = next(
            k for k, e in pool.manager._exact_cache.items() if len(e.token_ids) == 300
        )
    assert pool._drop_lru_warm(protect_keys=(source,))
    assert _warm(pool) == {(B[0], 300): False}
    assert not pool._drop_lru_warm(protect_keys=(source,))
    assert _warm(pool) == {(B[0], 300): False}


# ---------------------------------------------------------------------------
# Follow-up (L25): every window records its wall time
# ---------------------------------------------------------------------------

FENCE_S = 0.5
LAYER_S = 0.125


class _Clock:
    """A scripted monotonic clock: time passes only in a stream fence
    (``FENCE_S``) and in a conversion's per-layer work (``LAYER_S``)."""

    def __init__(self, monkeypatch, start=100.0):
        self.now = start
        monkeypatch.setattr(serial, "window_clock", lambda: self.now)
        monkeypatch.setattr(serial, "sync_streams", self.fence)
        monkeypatch.setattr(serial, "conversion_fault_hook", self.work)

    def fence(self):
        self.now += FENCE_S
        return True

    def work(self, kind, layer):
        self.now += LAYER_S


def _three_layers(n=300):
    return [_layers(n)[0] for _ in range(3)]


def test_compact_and_restore_windows_report_their_elapsed_time(monkeypatch):
    """Each conversion's window runs from its opening edge (after that edge's
    fence) to its closing edge's fence: three layers of work and fence, plus
    the closing fence."""
    _Clock(monkeypatch)
    per_window = 3 * (LAYER_S + FENCE_S) + FENCE_S
    compacted, record = serial.measure_conversion(
        "compact", _three_layers(), release=True
    )
    assert record["kind"] == "compact"
    assert type(record["elapsed_s"]) is float
    assert record["elapsed_s"] == pytest.approx(per_window)
    _, record = serial.measure_conversion(
        "restore", compacted, capacity=FLOOR, move=True
    )
    assert record["kind"] == "restore"
    assert record["elapsed_s"] == pytest.approx(per_window)


def test_contiguous_windows_split_the_requests_wall_time(monkeypatch):
    clock = _Clock(monkeypatch)
    windows = serial.MemoryWindows("t")
    windows.begin("admission")
    opened = clock.now
    clock.now += 1.0
    windows.begin("compact")
    serial.compact_layers(_three_layers(), release=True, windows=windows)
    windows.begin("prefill")
    clock.now += 2.0
    windows.close()
    records = [w.as_dict() for w in windows.windows]
    assert [r["kind"] for r in records] == ["admission", "compact", "prefill"]
    admission, compact, prefill = (r["elapsed_s"] for r in records)
    assert admission == pytest.approx(1.0 + FENCE_S)
    assert compact == pytest.approx(3 * (LAYER_S + FENCE_S) + FENCE_S)
    assert prefill == pytest.approx(2.0 + FENCE_S)
    assert sum((admission, compact, prefill)) == pytest.approx(clock.now - opened)


def test_existing_window_consumers_still_parse_the_record(monkeypatch, capsys):
    """The pool's report, the stderr memory line, /metrics latest (the
    envelope's ``apc_memory``) and terminal records carry ``elapsed_s`` and
    read the other fields as before."""
    from mlx_vlm.server.generation import ServerMetricsStore, _build_metrics_envelope

    _Clock(monkeypatch)
    pool, _ = _pool()
    windows = serial.MemoryWindows("c")
    windows.begin("restore")
    serial.expand_layers(
        [_compact(300)[0] for _ in range(3)], FLOOR, move=True, windows=windows
    )
    windows.close()
    report = pool.request_report(windows)
    (window,) = report["windows"]
    assert window["elapsed_s"] == pytest.approx(3 * (LAYER_S + FENCE_S) + FENCE_S)
    assert window["kind"] == "restore" and window["outcome"] == "done"
    assert window["resident_bound"] >= window["peak"]
    # The stderr line: one JSON object, the window as reported.
    serial.print_memory_line("c", report)
    line = capsys.readouterr().err.strip()
    prefix = "SABLE_APC request=c memory "
    assert line.startswith(prefix)
    assert serial.json.loads(line[len(prefix) :])["windows"] == [window]
    # /metrics latest: the envelope's apc_memory block.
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
    latest = store.snapshot()["latest"]["apc_memory"]["windows"]
    assert latest == [window]
    # /metrics terminal records.
    store.record_apc_memory({"request_id": "c", "apc_memory": report})
    (terminal,) = store.snapshot()["apc_memory_terminal"]
    assert terminal["apc_memory"]["windows"][0]["elapsed_s"] == window["elapsed_s"]


def test_negative_control_a_record_without_wall_time_fails(monkeypatch):
    """The window record as before the follow-up (no ``elapsed_s``)."""
    as_dict = serial.MemoryWindow.as_dict

    def before(self):
        record = as_dict(self)
        record.pop("elapsed_s")
        return record

    monkeypatch.setattr(serial.MemoryWindow, "as_dict", before)
    for scenario in (
        test_compact_and_restore_windows_report_their_elapsed_time,
        test_contiguous_windows_split_the_requests_wall_time,
    ):
        with pytest.raises(KeyError):
            scenario(monkeypatch)


# ---------------------------------------------------------------------------
# Follow-up 2, W1: a verify block retains every gated-delta layer's states
# ---------------------------------------------------------------------------

V_DELTA = 48 * 128 * 128 * 4  # one gated-delta layer's fp32 state, 3.15 MB
V_CONV_ROW = (2 * 16 * 128 + 48 * 128) * 4  # one conv-window row, fp32
V_RECURRENT_LAYERS = 64 - 64 // 4  # 48


def _v_retained(rows):
    """By hand: per gated-delta layer, ``rows`` delta states (the replaced
    initial one and ``rows - 1`` intermediates), the initial conv window
    (3 rows) and the conv input the records view (``rows + 3`` rows)."""
    per_layer = rows * V_DELTA + 3 * V_CONV_ROW + (rows + 3) * V_CONV_ROW
    return V_RECURRENT_LAYERS * per_layer


def test_a_verify_block_retains_every_gated_delta_layers_states():
    """The speculative transaction keeps, in each of V's 48 gated-delta layers
    at once, the replaced initial state and ``rows - 1`` intermediate states
    (plus the conv windows) until the block commits."""
    ws = _v_workspace()
    assert ws.recurrent_layers == V_RECURRENT_LAYERS
    rows, context = 5, 255_000
    intermediates = V_RECURRENT_LAYERS * (rows - 1) * V_DELTA
    initial = V_RECURRENT_LAYERS * (V_DELTA + 3 * V_CONV_ROW)
    windows = V_RECURRENT_LAYERS * (rows + 3) * V_CONV_ROW
    assert intermediates == 603_979_776  # the checker's 0.604 GB
    assert ws.retained_bytes(rows) == intermediates + initial + windows
    verify = ws.step_bytes(rows, context, verify=True)
    assert verify >= intermediates + V_RECURRENT_LAYERS * V_DELTA
    # Only a verify block retains; a prefill chunk or a single row does not.
    assert ws.retained_bytes(1) == 0
    assert ws.step_bytes(rows, context) < verify
    # The block length, not the KV rows staged, sets the states retained.
    wide = ws.step_bytes(32, context, verify=True, verify_rows=3)
    narrow = ws.step_bytes(32, context, verify=True, verify_rows=1)
    assert wide - narrow == _v_retained(3)


def test_recurrent_layers_come_from_the_layer_pattern_never_the_layer_count():
    text = SimpleNamespace(**V_TEXT)
    assert serial.recurrent_layer_count(text) == 48
    kinds = ["linear_attention", "linear_attention", "full_attention"] * 3
    typed = SimpleNamespace(**dict(V_TEXT, layer_types=kinds))
    assert serial.recurrent_layer_count(typed) == 6  # the list wins
    unknown = {k: v for k, v in V_TEXT.items() if k != "full_attention_interval"}
    model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(**unknown))
    )
    assert serial.recurrent_layer_count(model.config.text_config) is None
    assert serial.missing_text_dimensions(model) == [serial.LAYER_PATTERN_DIMENSION]
    assert serial.serial_step_workspace(model, V_CAPACITY, 512) is None
    # No gated-delta dimensions: nothing to place, nothing retained.
    plain = SimpleNamespace(hidden_size=64, num_hidden_layers=2, num_attention_heads=4)
    assert serial.recurrent_layer_count(plain) == 0


def test_a_decode_admission_charges_the_verify_blocks_retained_states():
    """``admit_decode`` passes the verify block's own length (MTP: 3 on V's
    drafter) to the bound, not the 32 KV rows it stages."""
    ws = _v_workspace()
    pool, reader = _pool(workspace=ws)
    slot = _park(pool, _state(A[:1000]))
    pool.begin_request(None)
    _select(pool, A[:1000] + C[:10])
    cache = slot.state.cache
    kv = pool.manager.memory_plan.serial_bytes(
        cache, cache[0].offset, FLOOR, 32, live=True
    )
    step = ws.step_bytes(32, cache[0].offset + 32, verify=True, verify_rows=3)
    charge = pool.admit_decode(cache, cache[0].offset, FLOOR, 32, verify_rows=3)
    assert charge == kv + step
    plain = ws.step_bytes(32, cache[0].offset + 32, verify=True, verify_rows=1)
    assert charge - kv - plain == _v_retained(3)


def test_the_served_decode_admitter_sends_the_verify_rows_and_the_drafter():
    calls = []
    fake = SimpleNamespace(admit_decode=lambda *a, **k: calls.append((a, k)))
    drafter = SimpleNamespace(config=SimpleNamespace(block_size=3))
    admit = dispatch._serial_decode_admitter(fake, FLOOR, drafter, "mtp", None)
    admit("cache", 100, 32, 512)
    admit("cache", 100, 1, 512)  # a plain decode step (speculation off)
    mtp = {"verify_rows": 3, "drafter": True, "budget": 512}
    off = {"verify_rows": 1, "drafter": False, "budget": 512}
    assert calls == [
        (("cache", 100, FLOOR, 32), mtp),
        (("cache", 100, FLOOR, 1), off),
    ]
    calls.clear()
    plain = dispatch._serial_decode_admitter(fake, FLOOR, None, None, None)
    plain("cache", 100, 1, 64)
    none = {"verify_rows": 1, "drafter": False, "budget": 64}
    assert calls == [(("cache", 100, FLOOR, 1), none)]


def test_negative_control_a_bound_without_retained_states_fails(monkeypatch):
    monkeypatch.setattr(serial.SerialStepWorkspace, "retained_bytes", lambda s, r: 0)
    for scenario in (
        test_a_verify_block_retains_every_gated_delta_layers_states,
        test_a_decode_admission_charges_the_verify_blocks_retained_states,
    ):
        with pytest.raises(AssertionError):
            scenario()


def test_negative_control_counting_every_layer_as_recurrent_fails(monkeypatch):
    monkeypatch.setattr(
        serial, "recurrent_layer_count", lambda text: text.num_hidden_layers
    )
    with pytest.raises(AssertionError):
        test_a_verify_block_retains_every_gated_delta_layers_states()
    with pytest.raises(AssertionError):
        test_recurrent_layers_come_from_the_layer_pattern_never_the_layer_count()


# ---------------------------------------------------------------------------
# Follow-up 2: the MTP drafter's own cache
# ---------------------------------------------------------------------------


def _v_drafter():
    """V's drafter as its class builds it: the target's text config, one MTP
    layer (``mtp_num_hidden_layers``; full attention), bf16 activations."""
    model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(**V_TEXT), block_size=3),
        layers=[object()],
        norm=SimpleNamespace(weight=mx.zeros((4,), mx.bfloat16)),
    )
    return serial.serial_drafter_cache(model, "mtp", 512)


V_DRAFTER_FORWARD = 4 * 512 * (12 * 5120 + 3 * 17408 + 56 * 256) + (
    2 * 512 * 24 * 512 * 4 + 8 * 248320
)  # the drafter's forward over the last prompt step: 314 462 208 B


def test_the_drafters_bound_for_v():
    """V's drafter (config read by the designer: one MTP layer, 4 KV heads x
    256, block 3, bf16): its reach on a request is the last prompt step + the
    resolved budget + one block, plus one 256-row step, twice (the staging
    copy at the largest growth), plus its last-step forward."""
    drafter = _v_drafter()
    assert drafter.token_bytes == 1 * 2 * 4 * 256 * 2  # 4096 B per token
    # A 1 000-token request with a 512-token budget.
    assert drafter.tokens(1_000, V_CAPACITY, 3, 512) == 512 + 512 + 3
    short = drafter.request_bytes(1_000, V_CAPACITY, 3, 512)
    assert short == 2 * 4096 * (1_027 + 256) + V_DRAFTER_FORWARD == 324_972_544
    # The long chat: 255 006 tokens, budget clamped to the context left (7138).
    assert drafter.tokens(255_006, V_CAPACITY, 3, 7_138) == 512 + 7_138 + 3
    long = drafter.request_bytes(255_006, V_CAPACITY, 3, 7_138)
    assert long == 2 * 4096 * (7_653 + 256) + V_DRAFTER_FORWARD == 379_252_736
    # The reach never exceeds the capacity; an unknown budget is the capacity.
    assert drafter.tokens(1_000, V_CAPACITY, 3, 10**9) == V_CAPACITY
    unknown = drafter.request_bytes(1_000, V_CAPACITY, 3, None)
    assert unknown == 2 * 4096 * (V_CAPACITY + 256) + V_DRAFTER_FORWARD
    # Not an MTP drafter, or none: no bound.
    assert serial.serial_drafter_cache(None, "mtp", 512) is None
    assert serial.serial_drafter_cache(object(), "dflash", 512) is None


def test_an_mtp_decode_admission_makes_room_for_the_drafters_cache():
    """The drafter's cache is outside the slot, the floor and the memory
    plan; an MTP request's decode admission charges it and makes room for it
    (a warm drop) before decode; a plain request does not."""
    drafter = serial.SerialDrafterCache(
        layers=1,
        kv_heads=1,
        head_dim=32,
        hidden=8,
        intermediate=8,
        query_heads=1,
        vocab=8,
        prefill_step=CHUNK,
    )
    pool, reader = _pool(workspace=_Workspace(prefill=0))
    pool.drafter = drafter
    slot = _park(pool, _state(A[:1000]))
    pool.manager.store_parked(D[:1500], _compact(1500), extra_hash=H)
    pool.begin_request(None)
    _select(pool, A[:1000] + C[:10])
    cache = slot.state.cache
    offset = cache[0].offset
    kv = pool.manager.memory_plan.serial_bytes(cache, offset, FLOOR, 32, live=True)
    extra = drafter.request_bytes(offset, FLOOR, 3, 512)
    assert extra > 1500 * 128 // 2
    _limit(pool, reader() + kv + pool.reserve_bytes + extra - 1500 * 128 // 2)
    assert pool.fits(kv)  # without the drafter nothing would be dropped
    assert pool.admit_decode(cache, offset, FLOOR, 32) == kv  # plain: none
    assert _losses(pool) == []
    charge = pool.admit_decode(
        cache, offset, FLOOR, 32, verify_rows=3, drafter=True, budget=512
    )
    assert charge == kv + extra
    assert _losses(pool) == [(1500, "evicted")]
    assert reader() + charge + pool.reserve_bytes <= pool.limit_bytes


def test_a_short_requests_drafter_charge_is_its_reach_not_the_capacity():
    """Follow-up 3: a 1 000-token request with a 512-token budget on V's
    drafter charges 1 027 + 256 rows (within the brief's 1 512 + block +
    step), not 262 144; a warm entry that fits beside that reach stays."""
    pool, reader = _pool(workspace=_Workspace(prefill=0))
    pool.drafter = _v_drafter()
    slot = _park(pool, _state(A[:990]))
    pool.manager.store_parked(D[:1500], _compact(1500), extra_hash=H)
    pool.begin_request(None)
    _select(pool, A[:990] + C[:10])
    cache = slot.state.cache
    _extend(cache[0], 10)
    offset = cache[0].offset
    assert offset == 1_000
    kv = pool.manager.memory_plan.serial_bytes(cache, offset, FLOOR, 32, live=True)
    reach = pool.drafter.request_bytes(offset, V_CAPACITY, 3, 512)
    rows = (reach - V_DRAFTER_FORWARD) // (2 * pool.drafter.token_bytes)
    assert rows == 1_027 + 256 <= 1_512 + 3 + 256  # the brief's reach bounds it
    # Room for the reach beside D (and not much more).
    _limit(pool, reader() + kv + reach + pool.reserve_bytes + 1_000)
    charge = pool.admit_decode(
        cache, offset, FLOOR, 32, verify_rows=3, drafter=True, budget=512
    )
    assert charge == kv + reach
    assert _losses(pool) == [] and _warm(pool) == {(D[0], 1500): True}


def test_negative_control_a_drafter_charged_to_the_capacity_fails(monkeypatch):
    """Follow-up 2's charge (growth to the capacity whatever the budget)
    drops or refuses where the reach fits."""

    def to_capacity(self, offset, capacity, block, budget=None):
        return V_CAPACITY

    monkeypatch.setattr(serial.SerialDrafterCache, "tokens", to_capacity)
    with pytest.raises((AssertionError, apc.APCAdmissionError)):
        test_a_short_requests_drafter_charge_is_its_reach_not_the_capacity()


def test_negative_control_a_decode_charge_without_the_drafter_fails(monkeypatch):
    monkeypatch.setattr(serial.SerialDrafterCache, "request_bytes", lambda self, *a: 0)
    with pytest.raises(AssertionError):
        test_an_mtp_decode_admission_makes_room_for_the_drafters_cache()


# ---------------------------------------------------------------------------
# Negative control: the round-4 charging and LRU order fail every scenario
# ---------------------------------------------------------------------------


def _round4_behaviour(monkeypatch):
    """The pool as accepted before this round: no step workspace, a capture
    charged ``2 * size``, warm drops in LRU order (the new signatures
    accepted, their effect switched off)."""
    pool_cls = serial.SerialSlotPool

    def capture_charge(self, size, cache, boundary):
        return 2 * size

    monkeypatch.setattr(pool_cls, "step_workspace", lambda self, *a, **k: 0)
    monkeypatch.setattr(pool_cls, "prefill_workspace", lambda self, *a, **k: 0)
    monkeypatch.setattr(pool_cls, "load_workspace_bytes", property(lambda self: 0))
    monkeypatch.setattr(pool_cls, "capture_charge", capture_charge)
    monkeypatch.setattr(
        pool_cls, "eviction_order", lambda self, items, adding=None: list(items)
    )


CONTROLLED = [
    test_a_cold_long_prefill_drops_warm_entries_before_it_starts,
    test_a_cold_prefill_whose_workspace_cannot_fit_is_refused_not_allocated,
    test_a_cold_prefill_keeps_a_parked_entry_until_a_capture_needs_its_room,
    test_a_live_continuation_charges_its_prefill_workspace,
    test_a_live_continuations_mtp_verify_block_makes_room_for_its_workspace,
    test_a_capture_inside_a_prefill_charges_the_prefill_that_follows_it,
    test_a_capture_whose_copy_and_following_prefill_cannot_fit_is_skipped,
    test_load_feasibility_and_warm_budget_count_the_allowance_and_one_chunk,
    test_a_third_long_chat_drops_interiors_before_the_returning_chats_parked_entry,
    test_eviction_order_is_by_class_then_age,
    test_the_managers_own_eviction_follows_the_class_order,
]


@pytest.mark.parametrize("scenario", CONTROLLED, ids=lambda f: f.__name__[5:])
def test_negative_control_round4_behaviour_fails_the_scenario(monkeypatch, scenario):
    _round4_behaviour(monkeypatch)
    with pytest.raises((AssertionError, pytest.fail.Exception)):
        scenario()
