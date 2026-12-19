"""M87 stage 1, fix round 6 (C464, C465): warm drops by value for
continuations, no step workspace in the warm budget, window ordinals.

Item 1 (C464): warm drops go (1) interval interior checkpoints (not at a
request's prompt end), oldest first; (2) entries of the requesting chat the
current request supersedes, other than its restore source; (3) other chats by
least-recent use -- within a chat older prompt-end interiors, then the parked
entry, then its latest prompt-end interior; the requesting chat's remaining
entries last.  An entry being added (a capture, a compaction's parked entry)
takes its own place in that order: it displaces only entries ranked before it.
Item 2: the warm budget no longer subtracts a prefill chunk's workspace; load
feasibility still does.
Item 3 (C465): every window carries its 0-based ordinal; the report the count.

The scenarios follow spec scope 5's "Evaluation": continuation reuse, not
fresh prefills.  Synthetic small fp16 caches on CPU drive ``SerialSlotPool``
through ``select`` / the prefill captures (``_store_serial_exact``) /
``end_request``, as a served request does.  A gated-delta layer's recurrent
state rewinds only through a snapshot at the cut: ``_gated_probe`` refuses a
hot slot's in-place rewind below its retained boundary, exactly as
``_probe_live_prefix`` does for a non-trimmable cache whose snapshot ring
holds no snapshot at the shared prefix.
"""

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
RESERVE = 100_000
LIMIT = 1 << 40
TOKEN = 128  # one fp16 KV layer, 1 head x 32: bytes per compact token
INTERVAL = 1024  # the capture schedule's interval boundary at this scale

A = list(range(10_000, 12_000))
B = list(range(20_000, 22_000))
C = list(range(30_000, 32_000))
N = list(range(50_000, 52_000))
# Served replies and the fixed echo / tool calls a client sends instead.
REPLY = {
    k: list(range(60_000 + 1000 * i, 60_000 + 1000 * i + 300))
    for i, k in enumerate("ABCN")
}
ECHO = {
    k: list(range(70_000 + 1000 * i, 70_000 + 1000 * i + 300))
    for i, k in enumerate("ABCN")
}
USER = {
    k: list(range(80_000 + 1000 * i, 80_000 + 1000 * i + 300))
    for i, k in enumerate("ABCN")
}


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    with mx.stream(mx.cpu):
        yield
    mx.set_cache_limit(before)


def _layers(n):
    kv = lm.PreallocKVCache(FLOOR)
    x = mx.arange(0, n * 32).reshape(1, 1, n, 32)
    kv.update_and_fetch(
        ((x % 53 - 26) / 16).astype(mx.float16),
        ((x % 31 - 15) / 32).astype(mx.float16),
    )
    mx.eval(kv.state)
    return [kv]


def _compact(n):
    return apc._clone_prompt_cache_for_apc(_layers(n), compact=True)


def _state(tokens):
    state = PromptCacheState(rewind_enabled=True)
    state.update(list(tokens), _layers(len(tokens)))
    state.serial_apc_hash = H
    return state


class _Bytes:
    """Resident bytes: weights + hot floors + warm entries (+ ``extra``)."""

    def __init__(self):
        self.pool = None
        self.extra = 0

    def __call__(self):
        pool = self.pool
        hot = sum(
            serial._slot_bytes(s.state) for s in pool.slots if s.state.cache is not None
        )
        return WEIGHTS + hot + pool._warm_bytes() + self.extra


def _pool(*, budget, max_hot=2):
    """A pool whose warm budget is ``budget`` bytes and whose threshold never
    binds otherwise (the baseline stands in for everything outside the warm
    store), so only the warm budget makes room."""
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    reader = _Bytes()
    floor = serial._slot_bytes(_state(A[:16]))
    pool = serial.SerialSlotPool(
        manager,
        max_hot=max_hot,
        limit_bytes=LIMIT,
        state_factory=PromptCacheState,
        baseline_bytes=LIMIT - floor - RESERVE - budget,
        reserve_bytes=RESERVE,
        floor_bytes=floor,
        reader=reader,
    )
    reader.pool = pool
    manager.memory_plan.observe_cache(_layers(16), 16)
    assert pool.warm_budget == budget == manager.memory_max_bytes
    return pool, reader


def _gated_probe(state, tokens, **kw):
    """``_probe_live_prefix`` on a gated-delta slot whose ring holds no
    snapshot at the cut: no in-place rewind below the retained boundary."""
    live, snapshot, shared = dispatch._probe_live_prefix(state, tokens, **kw)
    if live < len(state.token_ids or ()):
        return 0, None, shared
    return live, snapshot, shared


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
        probe=_gated_probe,
        restore_live=dispatch._restore_live_prefix,
    )
    return restored, n, reports


def _capture(pool, prefix):
    return pool.manager._store_serial_exact(
        tuple(prefix), _layers(len(prefix)), extra_hash=H, root=False
    )


def _turn(pool, tokens, served, *, captures=True, anchors=()):
    """One served request: route, the prefill's captures (the interval
    boundary, any ``anchors`` -- e.g. the stable prefix before the latest
    user turn -- and the guarded prompt end, those above the restored
    boundary), then the slot retains the prompt and the served reply and is
    parked."""
    pool.begin_request(None)
    _, n, reports = _select(pool, tokens)
    lease = pool.lease
    if captures:
        end = len(tokens) - pool.manager.exact_cache_guard_tokens
        for boundary in sorted({INTERVAL, *anchors, end}):
            if n < boundary <= end:
                _capture(pool, tokens[:boundary])
    retained = list(tokens) + list(served)
    lease.slot.state.update(retained, _layers(len(retained)))
    lease.slot.state.serial_apc_hash = H
    lease.written = True
    pool.end_request(True)
    pool.finish_request()
    return reports


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


def _warm(pool):
    with pool.manager.lock:
        return {
            (e.token_ids[0], len(e.token_ids)): e.parked
            for e in pool.manager._exact_cache.values()
        }


def _order(pool):
    with pool.manager.lock:
        return [
            (e.token_ids[0], len(e.token_ids))
            for _, e in pool.eviction_order(pool.manager._exact_cache.items())
        ]


# ---------------------------------------------------------------------------
# Item 1, scenario: the run's shape (two full chats at max_hot 2)
# ---------------------------------------------------------------------------

#: Holds three prompt-end interiors (and a little more), not all four
#: captures of two first turns: B's prompt-end capture needs two drops.
RUN_BUDGET = 720_000
PE = 1800 - 1  # a 1800-token prompt's guarded prompt end
PE2 = 1950 - 1  # turn 2: 1800 + 100 echoed tokens + 50 new


def _run_shape():
    pool, _ = _pool(budget=RUN_BUDGET, max_hot=2)
    first = [
        _turn(pool, A[:1800], REPLY["A"][:100]),
        _turn(pool, B[:1800], REPLY["B"][:100]),
    ]
    return pool, first


def test_the_run_shape_each_returning_chat_restores_its_own_prompt_end_interior():
    """``two/*`` at small scale: A and B ≈ full-capacity chats, both hot at
    ``max_hot 2``; B's prompt-end capture needs room: A's interval interior
    goes, A's prompt-end interior stays although A is hot (round 5 dropped a
    hot chat's interiors first, as duplicates).  Turn 2 of each carries a
    fixed echo (not the served reply), so the hot slot cannot rewind to the
    prompt end and the parked form cannot serve it: each returns from its own
    prompt-end interior."""
    pool, first = _run_shape()
    assert first == [[("cold", 0)], [("cold", 0)]]
    assert _losses(pool) == [(INTERVAL, "evicted")]  # A's interval interior
    assert _warm(pool) == {
        (A[0], PE): False,
        (B[0], INTERVAL): False,
        (B[0], PE): False,
    }
    assert len(pool.slots) == 2  # both chats hot

    a2 = A[:1800] + ECHO["A"][:100] + USER["A"][:50]
    assert _turn(pool, a2, REPLY["A"][:50]) == [("apc", PE)]
    # A's hot slot (prompt + served reply: the echo left it) is superseded by
    # this request; its parked form would rank (2) and could displace only
    # B's interval interior, which does not make its room: the slot leaves by
    # a drop.  A's new prompt end then takes B's interval interior (1).
    assert _losses(pool)[1:] == [(1900, "evicted"), (INTERVAL, "evicted")]
    assert _warm(pool) == {
        (A[0], PE): False,
        (A[0], PE2): False,
        (B[0], PE): False,
    }
    b2 = B[:1800] + ECHO["B"][:100] + USER["B"][:50]
    assert _turn(pool, b2, REPLY["B"][:50]) == [("apc", PE)]
    # B's superseded slot leaves by a drop the same way.  B's new prompt end
    # then needs room, taken from class (2) -- B's restore source, superseded
    # by the newer prompt end this request is storing (designer's follow-up:
    # the source is protected only while its restore is in flight) -- and
    # then from A's older prompt end (another chat, least recently used);
    # A's latest prompt end stays.
    assert _losses(pool)[3:] == [
        (1900, "evicted"),  # B's superseded hot slot
        (PE, "evicted"),  # B's stale restore source, before any of A's
        (PE, "evicted"),  # A's older prompt end
    ]
    assert _warm(pool) == {(A[0], PE2): False, (B[0], PE2): False}
    # A's third turn (another tool call / echo after turn 2's prompt) restores
    # from A's own latest prompt-end interior.
    a3 = a2 + ECHO["A"][100:150] + USER["A"][50:90]
    assert _turn(pool, a3, REPLY["A"][:5]) == [("apc", PE2)]


def test_negative_control_a_source_protected_for_the_whole_request_fails(monkeypatch):
    """Round 6 as first delivered: the restore source never class (2) while
    its request runs.  B's turn 2 then drops A's latest prompt end and A's
    turn 3 cannot restore from it."""
    original = serial.SerialSlotPool._drop_context

    def never_stale(self, entries, adding=None):
        lease, latest, _ = original(self, entries, adding)
        return lease, latest, False

    monkeypatch.setattr(serial.SerialSlotPool, "_drop_context", never_stale)
    for scenario in (
        test_the_run_shape_each_returning_chat_restores_its_own_prompt_end_interior,
        test_the_active_chats_latest_prompt_end_is_never_the_first_victim,
    ):
        with pytest.raises(AssertionError):
            scenario()


def test_negative_control_round5_class_order_loses_the_hot_chats_rewind_point(
    monkeypatch,
):
    """Round 5's order (a hot chat's interiors first as duplicates) drops
    A's prompt-end interior at ``two/B/t1``; A turn 2 then goes cold."""
    _round5_order(monkeypatch)
    with pytest.raises(AssertionError):
        test_the_run_shape_each_returning_chat_restores_its_own_prompt_end_interior()


# ---------------------------------------------------------------------------
# Item 1, scenario: an agentic chat beside a warm chat
# ---------------------------------------------------------------------------


def _agentic(budget):
    """Chat B served once and compacted (``max_hot 1``) when A arrives; A then
    runs tool-call turns: each body is the previous prompt + a tool call
    (the worker retains no canonical tool-call reply) + the tool result, so
    each rewinds A to its previous prompt-end interior."""
    pool, _ = _pool(budget=budget, max_hot=1)
    routes = [_turn(pool, B[:1500], REPLY["B"][:100])]
    prompt = A[:1000]
    routes.append(_turn(pool, prompt, REPLY["A"][:60]))
    for k in range(3):
        call = ECHO["A"][100 * k : 100 * k + 60]
        result = USER["A"][100 * k : 100 * k + 100]
        prompt = prompt + call + result
        routes.append(_turn(pool, prompt, REPLY["A"][:60]))
    return pool, routes


def test_agentic_tool_turns_each_rewind_to_the_previous_prompt_end():
    pool, routes = _agentic(budget=1 << 30)  # ample: no drop at all
    assert routes == [
        [("cold", 0)],
        [("cold", 0)],
        [("apc", 999)],
        [("apc", 1159)],
        [("apc", 1319)],
    ]
    assert _losses(pool) == []


def test_the_active_chats_latest_prompt_end_is_dropped_after_the_other_chats():
    """At A's next tool turn (A requesting, restore source = its latest prompt
    end 1479): interval interiors first, then A's superseded entries (its
    parked slot and older prompt ends), then B (another chat: older prompt end
    -- none --, its parked entry, its latest prompt end), A's source last."""
    pool, _ = _agentic(budget=1 << 30)
    prompt = A[:1000]
    for k in range(4):
        prompt = prompt + ECHO["A"][100 * k : 100 * k + 60]
        prompt = prompt + USER["A"][100 * k : 100 * k + 100]
    pool.begin_request(None)
    _, n, reports = _select(pool, prompt)
    assert reports == [("apc", 1479)]
    order = _order(pool)
    assert order == [
        (B[0], INTERVAL),  # (1) interval interiors, oldest first
        (A[0], INTERVAL),
        # (2) A's superseded entries by last use: the parked forms of its slot
        # (each tool call left the served reply) and its older prompt ends
        # (each last used by the restore right after that compaction)
        (A[0], 1060),
        (A[0], 999),
        (A[0], 1220),
        (A[0], 1159),
        (A[0], 1380),
        (A[0], 1319),
        (A[0], 1540),
        (B[0], 1600),  # (3) B: its parked entry, then
        (B[0], 1499),  # its latest prompt-end interior
        (A[0], 1479),  # the active chat's restore source, last
    ]
    # Under enough pressure every other entry goes before A's rewind point.
    while pool._drop_lru_warm():
        pass
    assert _warm(pool) == {}
    lost = [b for b, _ in _losses(pool)]
    assert lost[-1] == 1479 and lost.index(1499) < lost.index(1479)
    pool.end_request(False)


def test_the_active_chats_latest_prompt_end_is_never_the_first_victim():
    """Under a budget of about two prompt-end interiors, every tool turn of A
    still rewinds to its previous prompt end; each drop takes, in order, what
    is worth least at that moment: B's interval interior, B's parked entry,
    then A's superseded entries turn by turn -- its parked slots and each
    turn's restore source once that turn's newer prompt end is being stored
    (the source is protected only while its restore is in flight).  B's
    latest prompt end and A's latest prompt end remain."""
    budget = (999 + 1159 + 1319 + 1479 + 1499) * TOKEN // 2 + 160 * TOKEN
    pool, routes = _agentic(budget=budget)
    assert routes[2:] == [[("apc", 999)], [("apc", 1159)], [("apc", 1319)]]
    assert _losses(pool) == [
        (INTERVAL, "evicted"),  # B's interval interior (class 1)
        (1600, "evicted"),  # B's parked entry (B: parked before latest)
        (1060, "evicted"),  # A's slot at t1, superseded by t2's tool call
        (999, "evicted"),  # t2's source, superseded by t2's prompt end
        (1220, "evicted"),  # then likewise at t3 and t4
        (1159, "evicted"),
        (1380, "evicted"),
        (1319, "evicted"),
    ]
    assert _warm(pool) == {(B[0], 1499): False, (A[0], 1479): False}


def test_negative_control_round5_order_drops_the_active_chats_rewind_point(
    monkeypatch,
):
    _round5_order(monkeypatch)
    for scenario in (
        test_the_active_chats_latest_prompt_end_is_dropped_after_the_other_chats,
        test_the_active_chats_latest_prompt_end_is_never_the_first_victim,
    ):
        with pytest.raises(AssertionError):
            scenario()


# ---------------------------------------------------------------------------
# Item 1, scenario: a canonical text continuation restores the parked entry
# ---------------------------------------------------------------------------


def test_a_canonical_continuation_restores_the_parked_entry_and_supersedes_its_prompt_end():
    """B's turn 2 carries the served reply's content: its parked entry (prompt
    + reply, 1600) is the longest admissible boundary and is moved out.  A
    third request on B then finds B's older prompt-end interior superseded
    (class 2): under pressure it goes before A's entries."""
    pool, _ = _pool(budget=1 << 30, max_hot=1)
    assert _turn(pool, B[:1500], REPLY["B"][:100]) == [("cold", 0)]
    assert _turn(pool, A[:1500], REPLY["A"][:100]) == [("cold", 0)]
    assert _warm(pool)[(B[0], 1600)] is True  # B parked when A arrived
    b2 = B[:1500] + REPLY["B"][:100] + USER["B"][:100]
    pool.begin_request(None)
    _, n, reports = _select(pool, b2)
    assert reports == [("apc", 1600)]
    assert (B[0], 1600) not in _warm(pool)  # the parked entry moved out
    # A was compacted for the count; B's prompt end at 1499 is below the
    # source and superseded, so it goes right after the interval interiors.
    assert _order(pool) == [
        (B[0], INTERVAL),
        (A[0], INTERVAL),
        (B[0], 1499),
        (A[0], 1600),  # A: its parked entry, then its latest prompt end
        (A[0], 1499),
    ]
    pool.end_request(False)


def test_negative_control_round5_order_keeps_the_superseded_prompt_end(monkeypatch):
    _round5_order(monkeypatch)
    with pytest.raises(AssertionError):
        test_a_canonical_continuation_restores_the_parked_entry_and_supersedes_its_prompt_end()


# ---------------------------------------------------------------------------
# Item 1, scenario: a third, fresh chat
# ---------------------------------------------------------------------------


def test_a_fresh_chats_interval_capture_never_evicts_another_chats_prompt_end():
    """Two chats hot with their prompt-end interiors warm and one interval
    interior left; a fresh chat N's interval capture displaces that interval
    interior (class 1) only; with class (1) empty its next interval capture
    ranks first itself and is skipped, never taking A's or B's rewind point.
    N's own prompt-end capture (the requesting chat's latest) may then make
    room from the other chats by least-recent use."""
    budget = (PE + PE + INTERVAL) * TOKEN
    pool, _ = _pool(budget=budget, max_hot=3)
    _turn(pool, A[:1800], REPLY["A"][:100])
    _turn(pool, B[:1800], REPLY["B"][:100])
    assert _warm(pool) == {
        (A[0], PE): False,
        (B[0], PE): False,
        (B[0], INTERVAL): False,
    }
    pool.begin_request(None)
    _, n, reports = _select(pool, N[:1800])
    assert reports == [("cold", 0)]
    assert _capture(pool, N[:INTERVAL])  # displaces B's interval interior
    assert _losses(pool)[-1] == (INTERVAL, "evicted")
    assert (B[0], INTERVAL) not in _warm(pool)
    lost = len(pool.log)
    # A later interval capture: class (1) holds only N's own older one, which
    # does not make the room; skipped, nothing dropped.
    assert not _capture(pool, N[: INTERVAL + 16])
    assert len(pool.log) == lost
    assert (A[0], PE) in _warm(pool) and (B[0], PE) in _warm(pool)
    # N's prompt end: N's interval interior first, then A (least recent).
    assert _capture(pool, N[:PE])
    assert _losses(pool)[lost:] == [(INTERVAL, "evicted"), (PE, "evicted")]
    assert _warm(pool) == {(B[0], PE): False, (N[0], PE): False}
    pool.end_request(False)


def _threshold_bound_capture(pool, reader, prefix):
    """Leave exactly half of another chat's parked entry short of the
    capture's charge (copy + the prefill that follows) under the threshold."""
    cache = _layers(len(prefix))
    size = pool.manager.memory_plan.serial_snapshot_bytes(cache, len(prefix))
    charge = pool.capture_charge(size, cache, len(prefix))
    parked = 1500 * TOKEN
    reader.extra = 0
    reader.extra = LIMIT - RESERVE - charge + parked // 2 - reader()
    assert not pool.fits(charge) and pool.fits(charge - parked)
    return pool.manager._store_serial_exact(
        tuple(prefix), cache, extra_hash=H, root=False
    )


def test_a_threshold_bound_interval_capture_is_skipped_not_paid_for_with_a_parked_entry():
    """The capture's own threshold room (``ensure_room``, the pool's path):
    a fresh chat's interval capture may not displace another chat's parked
    entry (ranked after it) -- it is skipped; the same chat's prompt-end
    capture (the requesting chat's latest) may."""
    pool, reader = _pool(budget=1 << 30)
    pool.manager.store_parked(C[:1500], _compact(1500), extra_hash=H)
    pool.begin_request(None)
    _, _, reports = _select(pool, N[:1800])
    assert reports == [("cold", 0)]
    assert not _threshold_bound_capture(pool, reader, N[:INTERVAL])
    assert _losses(pool) == [] and _warm(pool) == {(C[0], 1500): True}
    assert _threshold_bound_capture(pool, reader, N[:PE])
    assert _losses(pool) == [(1500, "evicted")]
    assert _warm(pool) == {(N[0], PE): False}
    pool.end_request(False)


def test_negative_control_round5_order_lets_an_interval_capture_take_a_rewind_point(
    monkeypatch,
):
    _round5_order(monkeypatch)
    for scenario in (
        test_a_fresh_chats_interval_capture_never_evicts_another_chats_prompt_end,
        test_a_threshold_bound_interval_capture_is_skipped_not_paid_for_with_a_parked_entry,
    ):
        with pytest.raises(AssertionError):
            scenario()


# ---------------------------------------------------------------------------
# Item 1: the manager's own eviction paths follow the same order
# ---------------------------------------------------------------------------


def test_the_managers_idle_eviction_follows_the_value_order():
    """``_evict_idle_locked`` (``prepare_serial_cold`` / ``_make_room``) drops
    interval interiors first, then by chat recency -- never the hot chat's
    prompt-end interior before the older chat's entries."""
    pool, _ = _pool(budget=1 << 30, max_hot=3)
    _turn(pool, A[:1800], REPLY["A"][:100])
    _turn(pool, B[:1800], REPLY["B"][:100])
    drops = []
    for _ in range(4):
        with pool.manager.lock:
            pool.manager._evict_idle_locked()
        drops.append(_losses(pool)[-1])
    assert drops == [
        (INTERVAL, "evicted"),
        (INTERVAL, "evicted"),
        (PE, "evicted"),
        (PE, "evicted"),
    ]
    # The third drop was A's (the least recently used chat), the fourth B's.
    assert _warm(pool) == {}


def test_how_chat_and_prompt_end_are_recorded_on_an_entry():
    """Chat = slot lineage (a cold request starts one; a live or warm route
    continues the routed slot's or entry's); prompt end = captured at the
    request's guarded prompt end (``len(prompt) - guard``)."""
    pool, _ = _pool(budget=1 << 30, max_hot=1)
    _turn(pool, A[:1800], REPLY["A"][:100])
    _turn(pool, B[:1800], REPLY["B"][:100])  # A compacted (parked)
    with pool.manager.lock:
        entries = {
            (e.token_ids[0], len(e.token_ids)): e
            for e in pool.manager._exact_cache.values()
        }
    a_chat = entries[(A[0], PE)].chat
    assert a_chat > 0 and entries[(A[0], INTERVAL)].chat == a_chat
    assert entries[(A[0], 1900)].chat == a_chat and entries[(A[0], 1900)].parked
    assert entries[(B[0], PE)].chat not in (0, a_chat)
    assert [
        entries[k].prompt_end for k in ((A[0], PE), (A[0], INTERVAL), (A[0], 1900))
    ] == [
        True,
        False,
        False,
    ]
    # A's turn 2 (restored from A's prompt end) continues A's lineage.
    a2 = A[:1800] + ECHO["A"][:100] + USER["A"][:50]
    _turn(pool, a2, REPLY["A"][:50])
    with pool.manager.lock:
        latest = next(
            e for e in pool.manager._exact_cache.values() if len(e.token_ids) == PE2
        )
    assert latest.chat == a_chat and latest.prompt_end


# ---------------------------------------------------------------------------
# Follow-up 2 (checker F1): which routes continue a lineage
# ---------------------------------------------------------------------------


def _entries(pool):
    with pool.manager.lock:
        return {e.token_ids: e for e in pool.manager._exact_cache.values()}


def _chat_of(pool, tokens):
    return _entries(pool)[tuple(tokens)].chat


def test_a_new_chat_restored_from_another_chats_interior_starts_its_own_lineage():
    """A new chat N sharing A's first 1100 tokens (a shared system prompt /
    tool list) restores from A's interval interior at 1024.  That is neither
    A's hot slot, parked entry nor latest prompt end, so N starts a new
    lineage: A's prompt end and parked entry rank as another chat's (by
    least-recent use) and C, the older chat, loses its prompt end first."""
    pool, _ = _pool(budget=900_000, max_hot=1)
    _turn(pool, C[:1800], REPLY["C"][:100])
    _turn(pool, A[:1800], REPLY["A"][:100])
    a_chat = _chat_of(pool, A[:PE])
    shared = A[:1100] + N[:700]
    pool.begin_request(None)
    _, n, reports = _select(pool, shared)
    assert reports == [("apc", INTERVAL)]
    assert pool.lease.chat not in (0, a_chat)  # a new lineage
    assert (
        pool.warm_class(_entries(pool)[tuple(A[:PE])]) == serial.WARM_CLASS_OTHER_CHAT
    )
    assert _capture(pool, shared[: len(shared) - 1])
    stored = set(_entries(pool))
    pool.end_request(False)
    pool.finish_request()
    assert tuple(A[:PE]) in stored  # A keeps its rewind point ...
    assert tuple(C[:PE]) not in stored  # ... the less recently used C pays


def test_an_edit_restored_from_an_interval_interior_is_a_branch():
    """An edit of A below its prompt end restores from A's interval interior:
    a new lineage (a branch).  A's old prompt end then ranks as another
    chat's (class 3), never as superseded (class 2)."""
    pool, _ = _pool(budget=1 << 30, max_hot=1)
    _turn(pool, A[:1800], REPLY["A"][:100])
    a_chat = _chat_of(pool, A[:PE])
    edited = A[:1500] + USER["A"][:200]
    pool.begin_request(None)
    _, n, reports = _select(pool, edited)
    assert reports == [("apc", INTERVAL)]
    assert pool.lease.chat != a_chat
    old = _entries(pool)[tuple(A[:PE])]
    assert pool.warm_class(old) == serial.WARM_CLASS_OTHER_CHAT
    pool.end_request(False)
    pool.finish_request()


def test_routes_from_the_latest_prompt_end_or_the_parked_entry_continue_the_lineage():
    pool, _ = _pool(budget=1 << 30, max_hot=1)
    _turn(pool, A[:1800], REPLY["A"][:100])
    a_chat = _chat_of(pool, A[:PE])
    _turn(pool, B[:1800], REPLY["B"][:100])  # A compacted: parked at 1900
    pool.begin_request(None)
    _select(pool, A[:1800] + REPLY["A"][:100] + USER["A"][:10])  # the parked entry
    assert pool.lease.route == "apc" and pool.lease.chat == a_chat
    pool.end_request(False)
    pool.finish_request()
    pool.begin_request(None)
    _select(pool, A[:1800] + ECHO["A"][:100])  # A's latest prompt end
    assert pool.lease.boundary == PE and pool.lease.chat == a_chat
    pool.end_request(False)
    pool.finish_request()


def _root(pool, tokens):
    with pool.manager.lock:
        _entries(pool)[tuple(tokens)].serial_root = True


def test_branch_roots_are_the_last_of_class_1_on_every_path():
    """Follow-up 3: non-root interval interiors (oldest first), then
    branch-root interval interiors (oldest first), then classes (2) / (3).
    The same order on the pool's path (``_drop_lru_warm``), the manager's idle
    eviction and the capture victim loop, whose old "never drop a branch
    root" guard is replaced by that order."""
    pool, _ = _pool(budget=1 << 30, max_hot=3)
    _turn(pool, A[:1800], REPLY["A"][:100])  # A: 1024 interval, 1799 prompt end
    _capture(pool, B[:1200])  # an older-chat-less interval interior
    _root(pool, A[:INTERVAL])  # A's 1024 is a branch root
    assert _order(pool) == [(B[0], 1200), (A[0], INTERVAL), (A[0], PE)]
    with pool.manager.lock:
        pool.manager._evict_idle_locked()
    assert _losses(pool)[-1] == (1200, "evicted")  # the non-root goes first
    assert pool._drop_lru_warm()
    assert _losses(pool)[-1] == (INTERVAL, "evicted")  # then the root, before A's PE
    assert (A[0], PE) in _warm(pool)

    # The capture victim loop: a prompt-end capture that needs one drop takes
    # the branch root (a prefix of its own tokens), not another chat's PE.
    pool, _ = _pool(budget=1 << 30, max_hot=3)
    _turn(pool, B[:1800], REPLY["B"][:100])  # B's prompt end (another chat)
    _turn(pool, A[:1100], REPLY["A"][:10])  # A: 1024 interval + 1099 PE
    _root(pool, A[:INTERVAL])
    with pool.manager.lock:
        for key in [
            k
            for k, e in pool.manager._exact_cache.items()
            if len(e.token_ids) == INTERVAL and e.token_ids[0] == B[0]
        ]:
            del pool.manager._exact_cache[key]
        resident = pool.manager._resident_bytes_locked()
    prompt = A[:1100] + ECHO["A"] + USER["A"]  # 1700 tokens
    pool.begin_request(None)
    _select(pool, prompt)
    pool.manager.memory_max_bytes = resident + 1699 * TOKEN - 1099 * TOKEN
    lost = len(pool.log)
    assert _capture(pool, prompt[:1699])  # the request's prompt end
    dropped = [b for b, _ in _losses(pool)[lost:]]
    assert INTERVAL in dropped and PE not in dropped  # B's prompt end stays
    assert (B[0], PE) in _warm(pool)
    pool.end_request(False)
    pool.finish_request()


S = list(range(100_000, 102_000))  # a 2 000-token shared system prefix


#: At 800 000 B the shared anchor is a branch root (``promote_branch_points``)
#: when A's second turn captures: follow-up 3 ranks branch roots last in
#: class (1), so the anchor goes before either chat's latest prompt end.
@pytest.mark.parametrize("budget", [800_000, 900_000, 1_000_000, 1_300_000])
def test_two_agentic_chats_sharing_a_system_prefix_keep_their_rewind_points(
    monkeypatch, budget
):
    """A and B share a 2 000-token system prefix (B's first turn restores
    from A's stable-prefix anchor at 2000) and alternate three tool-call
    turns each at ``max_hot 2``.  Every turn restores its own chat's previous
    prompt end, and neither chat's latest prompt-end interior is ever gone
    while an interval interior is still warm."""
    import sys

    monkeypatch.setattr(sys.modules[__name__], "FLOOR", 4096)
    pool, _ = _pool(budget=budget, max_hot=2)
    prompt = {"A": S + USER["A"][:100], "B": S + USER["B"][:100]}
    latest = {}

    def check():
        entries = _entries(pool)
        interval = any(not e.parked and not e.prompt_end for e in entries.values())
        for chat, boundary in latest.items():
            if interval:
                assert tuple(prompt[chat][:boundary]) in entries, (chat, _losses(pool))

    assert _turn(pool, prompt["A"], REPLY["A"][:50], anchors=(len(S),)) == [("cold", 0)]
    latest["A"] = len(prompt["A"]) - 1
    check()
    assert _turn(pool, prompt["B"], REPLY["B"][:50], anchors=(len(S),)) == [
        ("apc", len(S))
    ]
    latest["B"] = len(prompt["B"]) - 1
    check()
    for k in range(3):
        for chat in "AB":
            call = ECHO[chat][60 * k : 60 * k + 60]
            result = USER[chat][100 + 60 * k : 160 + 60 * k]
            prompt[chat] = prompt[chat] + call + result
            route = _turn(pool, prompt[chat], REPLY[chat][:50])
            assert route == [("apc", latest[chat])], (chat, k, _losses(pool))
            latest[chat] = len(prompt[chat]) - 1
            check()


# ---------------------------------------------------------------------------
# Item 2: the warm budget reserves no step workspace
# ---------------------------------------------------------------------------


class _Workspace:
    def __init__(self, load):
        self.load = load

    def prefill_bytes(self, suffix, context, chunk=None):
        return self.load

    def step_bytes(self, rows, context, *, verify=False, verify_rows=None):
        return self.load

    def load_bytes(self):
        return self.load


def _v_pool(limit):
    """V at the run's figures (``i3p-new2-worker.log``: weights, floor, the
    load workspace at 45 GB / ``max_hot 2``)."""
    return serial.SerialSlotPool(
        apc.APCManager(num_blocks=2, block_size=16),
        max_hot=2,
        limit_bytes=limit,
        state_factory=PromptCacheState,
        baseline_bytes=19_684_320_130,
        floor_bytes=5_317_132_288,
        reserve_bytes=1 << 30,
        reader=lambda: 0,
        workspace=_Workspace(2_509_684_736),
    )


def test_vs_warm_budget_at_45_gb_reserves_no_workspace():
    pool = _v_pool(48_318_382_080)
    pool.check_feasible()
    # Before (fix round 5): 19 733 503 102 B, the workspace subtracted.
    assert pool.warm_budget == 48_318_382_080 - 19_684_320_130 - 5_317_132_288 - (
        1 << 30
    )
    assert pool.warm_budget == 22_243_187_838
    assert pool.manager.memory_max_bytes == pool.warm_budget
    assert pool.health()["warm_budget_bytes"] == 22_243_187_838


def test_load_feasibility_still_counts_one_chunks_workspace():
    exact = 19_684_320_130 + 5_317_132_288 + (1 << 30) + 2_509_684_736
    with pytest.raises(serial.APCSerialFeasibilityError, match="workspace"):
        _v_pool(exact - 1).check_feasible()
    ok = _v_pool(exact)
    ok.check_feasible()
    assert ok.warm_budget == 2_509_684_736  # the workspace is not reserved


# ---------------------------------------------------------------------------
# Item 3: window ordinals and the window count
# ---------------------------------------------------------------------------


def test_each_window_carries_its_ordinal_and_the_report_the_count():
    pool, _ = _pool(budget=1 << 30)
    windows = serial.MemoryWindows("w")
    for kind in ("admission", "compact", "admission", "restore", "prefill", "decode"):
        windows.begin(kind)
    windows.begin("retire")
    windows.close()
    report = pool.request_report(windows)
    assert [w["ordinal"] for w in report["windows"]] == list(range(7))
    assert [w["kind"] for w in report["windows"]] == [
        "admission",
        "compact",
        "admission",
        "restore",
        "prefill",
        "decode",
        "retire",
    ]
    assert report["window_count"] == 7
    # A fresh request numbers from 0 again.
    other = serial.MemoryWindows("x")
    other.begin("admission")
    other.close()
    again = pool.request_report(other)
    assert again["window_count"] == 1 and again["windows"][0]["ordinal"] == 0


def test_the_ordinal_reaches_the_stderr_line(capsys):
    pool, _ = _pool(budget=1 << 30)
    windows = serial.MemoryWindows("s")
    windows.begin("admission")
    windows.begin("prefill")
    windows.close()
    serial.print_memory_line("s", pool.request_report(windows))
    line = capsys.readouterr().err.strip()
    body = serial.json.loads(line[len("SABLE_APC request=s memory ") :])
    assert body["window_count"] == 2
    assert [w["ordinal"] for w in body["windows"]] == [0, 1]


# ---------------------------------------------------------------------------
# Negative-control helper: round 5's class order
# ---------------------------------------------------------------------------


def _round5_order(monkeypatch):
    """Round 5's drop order: interiors of a hot chat (as duplicates), other
    interiors, parked entries; oldest first within a class; additions
    displace any entry."""

    def warm_class(self, entry):
        if entry.parked:
            return 2
        n = len(entry.token_ids)
        for slot in self.slots:
            ids = slot.state.token_ids or ()
            if (
                slot.state.cache is not None
                and len(ids) >= n
                and tuple(ids[:n]) == tuple(entry.token_ids)
            ):
                return 0
        return 1

    def eviction_order(self, items, adding=None):
        return sorted(list(items), key=lambda item: warm_class(self, item[1]))

    monkeypatch.setattr(serial.SerialSlotPool, "eviction_order", eviction_order)
