"""M87 stage 1, scopes 1, 2, 4 and 5: the hot set, routing and admission.

Synthetic small caches drive ``SerialSlotPool``.  A scripted reader stands in
for synchronised MLX active + allocator-cache bytes where a schedule needs one.

M87 stage 2: the pool holds chat records (scope 1).  A parked entry is a
record compacted in place; stage 1's interior checkpoints are gone (scope 1:
"every capture becomes a rewind point ... instead of a checkpoint with its
own KV"), so the tests that used one as "another warm entry" use another
chat's parked record.  Tests whose stage 1 behaviour a stage 2 line
contradicts were changed or retired; each says which line.
"""

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm

H = 11
# Well above the KV allocation step (256 rows), so compaction saves bytes.
FLOOR = 2048
BASE = list(range(100, 200))


@pytest.fixture(autouse=True)
def _restore_cache_limit():
    # Fork (M87 s1): begin_request lowers MLX's process-wide allocator-cache limit; tests that never finish the request
    # must not leak it into later tests.
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    yield
    mx.set_cache_limit(before)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    with mx.stream(mx.cpu):
        yield
    serial.conversion_fault_hook = None


def _extend(layer, count):
    start = layer.offset
    x = mx.arange(start * 32, (start + count) * 32).reshape(1, 1, count, 32)
    layer.update_and_fetch(
        ((x % 53 - 26) / 16).astype(mx.float16),
        ((x % 31 - 15) / 32).astype(mx.float16),
    )
    mx.eval(layer.state)


def _arrays_layer():
    layer = lm.ArraysCache(2)
    layer.cache = [mx.ones((1, 4, 8), dtype=mx.float16), mx.zeros((1, 4, 8))]
    return layer


def _layers(n, *, hybrid=False, floor=FLOOR):
    kv = lm.PreallocKVCache(floor)
    _extend(kv, n)
    return [kv, _arrays_layer()] if hybrid else [kv]


def _state(tokens, *, hybrid=False, floor=FLOOR):
    state = PromptCacheState(rewind_enabled=not hybrid)
    state.update(list(tokens), _layers(len(tokens), hybrid=hybrid, floor=floor))
    state.serial_apc_hash = H
    return state


def _pool(max_hot=2, *, limit=64 << 30, reader=None, floor_bytes=0, reserve=0):
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    return serial.SerialSlotPool(
        manager,
        max_hot=max_hot,
        limit_bytes=limit,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reserve_bytes=reserve,
        floor_bytes=floor_bytes,
        reader=reader or (lambda: 0),
    )


def _park(pool, state):
    """A finished turn: the slot is parked (no KV copied)."""
    pool.begin_request(None)
    pool.lease = serial.SerialLease(
        slot=serial.ChatRecord(state),
        route="live",
        written=True,
        extra_hash=state.serial_apc_hash,
    )
    pool.end_request(True)
    return next(s for s in pool.slots if s.state is state)


def _parked(pool, tokens, *, hybrid=False):
    """Another chat's parked record (M87 s2: compacted in place)."""
    record = serial.ChatRecord(
        _state(tokens, hybrid=hybrid), extra_hash=H, last_used=pool._next_tick()
    )
    pool.records.append(record)
    assert pool._compacted(record, release=True)
    return record


def _select(pool, tokens, **kw):
    reports = []
    restored, n = pool.select(
        list(tokens),
        extra_hash=kw.pop("extra_hash", H),
        maximum=len(tokens) - 1,
        capacity=FLOOR,
        chunk_size=kw.pop("chunk_size", 1024),
        suffix_is_text_only=lambda n: True,
        prime_rope=lambda: True,
        report=lambda route, b, layers=0, reason="none", replay=0: reports.append(
            (route, b)
        ),
        **kw,
    )
    return restored, n, reports


def _finish(pool, tokens, *, write=True, completed=True):
    """Complete the leased request: extend its cache to ``tokens`` and publish."""
    lease = pool.lease
    state = lease.slot.state
    if write:
        lease.written = True
        cache = state.cache if lease.route == "live" else lease.restored
        if cache is None:
            cache = _layers(0)
        for layer in cache:
            if isinstance(layer, lm.KVCache):
                _extend(layer, len(tokens) - layer.offset)
        if completed:
            state.update(list(tokens), cache)
            state.serial_apc_hash = H
    pool.end_request(completed)


def _entries(pool):
    """Compact records by boundary (stage 1's ``parked`` flag is always True)."""
    return {r.boundary: True for r in pool.records if not r.hot and r.layers}


def _warm_bytes(pool):
    return sum(r.nbytes() for r in pool.records if not r.hot)


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


# ---------------------------------------------------------------------------
# Scope 1: one total order
# ---------------------------------------------------------------------------


def test_longer_warm_beats_hot_and_longer_hot_beats_warm():
    pool = _pool()
    _park(pool, _state(BASE[:20]))
    _parked(pool, BASE[:32])
    _, n, reports = _select(pool, BASE[:48])
    assert (n, reports) == (32, [("apc", 32)])
    pool.end_request(False)

    pool = _pool()
    _park(pool, _state(BASE[:20]))
    _parked(pool, BASE[:16])
    _, n, reports = _select(pool, BASE[:48])
    assert (n, reports) == (20, [("live", 20)])


def test_tie_hot_beats_warm():
    pool = _pool()
    _park(pool, _state(BASE[:20]))
    _parked(pool, BASE[:20])
    _, n, reports = _select(pool, BASE[:40])
    assert reports == [("live", 20)]


def test_between_hot_slots_the_kept_tail_then_mru():
    pool = _pool()
    a = _park(pool, _state(BASE[:16]))  # this use keeps A's whole tail
    b = _park(pool, _state(BASE[:16] + [1, 2, 3, 4]))  # B is the MRU
    _, n, reports = _select(pool, BASE[:16] + [9, 9, 9])
    assert pool.lease.slot is a and reports == [("live", 16)]
    assert b.state.token_ids == BASE[:16] + [1, 2, 3, 4]

    pool = _pool()
    a = _park(pool, _state(BASE[:16] + [5, 6, 7]))
    b = _park(pool, _state(BASE[:16] + [1, 2, 3, 4]))
    _, n, reports = _select(pool, BASE[:16] + [9, 9, 9])
    assert pool.lease.slot is b  # both lose a tail: the MRU wins


def test_unrelated_chat_sharing_a_prefix_with_two_hot_chats():
    pool = _pool()
    a = _park(pool, _state(BASE[:16] + [5, 6, 7]))
    b = _park(pool, _state(BASE[:16] + [1, 2, 3, 4]))
    restored, n, reports = _select(pool, BASE[:16] + [42, 43])
    # The MRU slot is taken in place, its retained tail compacted first.
    assert pool.lease.slot is b and n == 16 and reports == [("live", 16)]
    assert _entries(pool) == {20: True}
    assert a.state.token_ids == BASE[:16] + [5, 6, 7]  # the other is unchanged
    assert _losses(pool) == []
    _finish(pool, BASE[:16] + [42, 43, 44])
    assert {tuple(s.state.token_ids) for s in pool.slots} == {
        tuple(BASE[:16] + [5, 6, 7]),
        tuple(BASE[:16] + [42, 43, 44]),
    }


def test_probing_is_non_destructive():
    pool = _pool()
    slot = _park(pool, _state(BASE[:16] + [5, 6]))
    before = (list(slot.state.token_ids), slot.state.cache[0].offset)
    found = pool._candidates(
        BASE[:30], extra_hash=H, maximum=29, suffix_ok=lambda n: True
    )
    assert [c.boundary for c in found] == [16]
    assert (list(slot.state.token_ids), slot.state.cache[0].offset) == before
    assert _entries(pool) == {}


def test_max_hot_one_is_a_one_slot_shape():
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20]))
    _park(pool, _state(BASE[50:74]))
    assert pool.hot_count() == 1
    assert _entries(pool) == {20: True}  # the LRU slot left by compaction
    _, n, reports = _select(pool, BASE[:30])
    assert reports == [("apc", 20)]
    assert pool.hot_count() == 0  # B compacted before A's floor is built
    assert _entries(pool) == {24: True}  # A moved out, B parked


# ---------------------------------------------------------------------------
# T1: a slot or entry that differs below the claimed boundary is never used
# ---------------------------------------------------------------------------


def test_t1_mismatched_entries_and_slots_are_never_selected():
    pool = _pool()
    entry = _parked(pool, BASE[:32])
    tampered = list(entry.label)
    # M87 s2: a layout without recurrent state is usable at any cut (scope 1),
    # so a label that differs from the first token on shares nothing.
    tampered[0] = -1
    entry.label = tuple(tampered)
    other = _state(BASE[:24])
    other.serial_apc_hash = H + 1  # another tenant / layout
    _park(pool, other)
    mislabelled = _state(BASE[:24])
    mislabelled.token_ids = BASE[:25]  # label disagrees with the cache offset
    pool.records.append(serial.ChatRecord(mislabelled, last_used=99, extra_hash=H))
    _, n, reports = _select(pool, BASE[:48])
    assert (n, reports) == (0, [("cold", 0)])
    assert pool.lease.route == "cold"


def test_t1_extra_hash_isolates_warm_entries():
    pool = _pool()
    _parked(pool, BASE[:32])
    _, n, reports = _select(pool, BASE[:48], extra_hash=H + 1)
    assert reports == [("cold", 0)]


# ---------------------------------------------------------------------------
# Scope 2: a hot slot used below its retained boundary
# ---------------------------------------------------------------------------


def test_rewind_compacts_the_retained_tail_first():
    pool = _pool()
    slot = _park(pool, _state(BASE[:30]))
    restored, n, reports = _select(pool, BASE[:20] + [7, 8])
    assert reports == [("live", 20)] and restored is slot.state.cache
    assert slot.state.cache[0].offset == 20
    (entry,) = [r for r in pool.records if not r.hot]  # the old branch
    assert entry.tokens == tuple(BASE[:30]) and entry.chat_id is None
    assert apc.serial_cache_boundary(entry.compact) == 30
    assert _losses(pool) == []


def _no_room_for_the_tail():
    """M87 s2 (one threshold, no warm budget): a limit that holds the in-place
    use of a 30-token chat but not also its old branch's compact copy."""
    probe = _pool()
    slot = _park(probe, _state(BASE[:30]))
    compact, stage, _ = probe._compact_plan(slot)
    need = probe.manager.memory_plan.serial_bytes(
        slot.state.cache, 20, FLOOR, 2, live=True
    )
    return _pool(limit=need + (compact + stage) // 2)


def test_rewind_without_budget_records_rewound():
    pool = _no_room_for_the_tail()
    slot = _park(pool, _state(BASE[:30]))
    _, n, reports = _select(pool, BASE[:20] + [7, 8])
    assert reports == [("live", 20)]
    assert _entries(pool) == {}
    assert _losses(pool) == [(30, "rewound")]


def test_unaffordable_rewind_leaves_the_slot_unchanged():
    # M87 s2: a reader that counts the records, so the drop order's estimate
    # is the real one; memory outside the pool fills the limit.
    reader = _Bytes(base=(1 << 30) - 1)
    pool = _pool(limit=1 << 30, reader=reader)
    reader.pool = pool
    slot = _park(pool, _state(BASE[:30]))
    with pytest.raises(apc.APCColdCapacityError):
        _select(pool, BASE[:20] + [7, 8])
    assert slot.state.token_ids == BASE[:30] and slot.state.cache[0].offset == 30
    assert (30, "rewound") not in _losses(pool)


# ---------------------------------------------------------------------------
# Expansion: parked moves, interior copies
# ---------------------------------------------------------------------------


def test_parked_expansion_moves_the_entry_out_of_the_store():
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20]))
    _park(pool, _state(BASE[50:74]))
    assert _entries(pool) == {20: True}
    restored, n, reports = _select(pool, BASE[:30])
    assert reports == [("apc", 20)]
    assert 20 not in _entries(pool)
    assert apc.serial_cache_boundary(restored) == 20
    assert restored[0].keys.shape[2] >= FLOOR  # the full floor before any write


# Retired (M87 s2): test_interior_expansion_stays_warm_and_an_edit_still_reuses_it
# -- scope 1, "Every capture becomes a rewind point on the chat's record,
# instead of a checkpoint with its own KV": no interior is copied and kept.
# An edit served from a point is in test_m87s2_records.py.


def test_expansion_failure_drops_the_chat_and_serves_the_next_candidate():
    pool = _pool()
    _parked(pool, BASE[:16])
    _parked(pool, BASE[:32])

    def fault(kind, i):
        if kind == "restore":
            serial.conversion_fault_hook = None  # only the first attempt fails
            raise MemoryError("injected")

    serial.conversion_fault_hook = fault
    restored, n, reports = _select(pool, BASE[:48])
    assert reports == [("apc", 16)]
    assert _entries(pool) == {}  # the 16-token record moved to the request
    assert _losses(pool) == [(32, "conversion_failed")]


def test_expansion_failure_of_a_parked_entry_falls_back_to_cold():
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20]))
    _park(pool, _state(BASE[50:74]))
    serial.conversion_fault_hook = lambda kind, i: (
        (_ for _ in ()).throw(MemoryError("x")) if kind == "restore" else None
    )
    restored, n, reports = _select(pool, BASE[:30])
    serial.conversion_fault_hook = None
    assert restored is None and reports == [("cold", 0)]
    assert 20 not in _entries(pool)  # nothing half-converted stays reachable
    assert (20, "conversion_failed") in _losses(pool)


def test_compaction_failure_drops_only_that_chat():
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20]))
    serial.conversion_fault_hook = lambda kind, i: (
        (_ for _ in ()).throw(RuntimeError("x")) if kind == "compact" else None
    )
    _park(pool, _state(BASE[50:70]))
    serial.conversion_fault_hook = None
    assert [s.state.token_ids for s in pool.slots] == [BASE[50:70]]
    assert _entries(pool) == {}
    assert _losses(pool) == [(20, "conversion_failed")]


# ---------------------------------------------------------------------------
# Scope 4: commit point, first write, cancel
# ---------------------------------------------------------------------------


def _fingerprint(pool):
    return (
        [(tuple(s.state.token_ids), s.state.cache[0].offset) for s in pool.slots],
        sorted(_entries(pool).items()),
    )


def test_cancel_before_the_commit_point_changes_nothing():
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:30]))
    _parked(pool, BASE[:16])
    before = _fingerprint(pool)
    restored, n, reports = _select(pool, BASE[:20] + [1], cancelled=lambda: True)
    assert (restored, n, reports) == (None, 0, [])
    pool.end_request(False)
    assert _fingerprint(pool) == before and _losses(pool) == []


def test_cancel_after_commit_before_first_write_parks_intact():
    pool = _pool()
    _parked(pool, BASE[:32])
    restored, n, _ = _select(pool, BASE[:40])
    assert pool.lease.route == "apc" and not pool.lease.written
    pool.end_request(False)  # cancelled before the prefill wrote anything
    (slot,) = pool.slots
    assert slot.state.token_ids == BASE[:32]
    assert slot.state.cache is restored and _losses(pool) == []


def test_abnormal_exit_after_first_write_invalidates_only_the_leased_slot():
    """Changed (M87 s2, scope 1: "after a cancel or an error past the first
    write, the latest prompt end, never a part of the unfinished answer"):
    the leased record ends at its retained state; the other is untouched."""
    pool = _pool()
    other = _park(pool, _state(BASE[50:70]))
    leased = _park(pool, _state(BASE[:20]))
    _select(pool, BASE[:30])
    # At the retained boundary routing mutates nothing; the prefill writes.
    assert pool.lease.slot is leased and not pool.lease.written
    _finish(pool, BASE[:30], completed=False)
    assert other.state.token_ids == BASE[50:70] and other in pool.slots
    assert leased in pool.slots and leased.state.token_ids == BASE[:20]
    assert leased.state.cache[0].offset == 20 and _losses(pool) == []


def test_abnormal_exit_with_no_prompt_end_below_drops_the_chat():
    """Scope 1: "Only when no such state exists is the record dropped, with
    a reason."  A hybrid chat cut below its only point has none."""
    pool = _pool()
    leased = _park(pool, _state(BASE[:20], hybrid=True))
    leased.points.clear()  # no rewind point at all
    _select(pool, BASE[:20] + [7])
    _finish(pool, BASE[:21], completed=False)
    assert leased not in pool.records
    assert _losses(pool) == [(20, "abnormal_exit")]


def test_hot_continuation_at_the_retained_boundary_is_unwritten_until_prefill():
    """Scope 4 (D1): routing a continuation at exactly the retained boundary
    mutates nothing, so a cancel before the first prefill chunk keeps the chat."""
    pool = _pool()
    other = _park(pool, _state(BASE[50:70]))
    leased = _park(pool, _state(BASE[:20]))
    layers = [id(layer) for layer in leased.state.cache]
    _, n, reports = _select(pool, BASE[:20] + [7, 8, 9])
    assert reports == [("live", 20)] and n == 20 and pool.lease.slot is leased
    assert not pool.lease.written
    pool.end_request(False)
    assert leased in pool.slots and other in pool.slots
    assert leased.state.token_ids == BASE[:20]
    assert [id(layer) for layer in leased.state.cache] == layers
    assert leased.state.cache[0].offset == 20 and _losses(pool) == []
    # The chat is still hot: its next turn routes live again.
    _, n, reports = _select(pool, BASE[:20] + [7, 8, 9])
    assert reports == [("live", 20)] and pool.lease.slot is leased
    pool.end_request(False)


def test_a_rewinding_hot_route_is_written_at_routing():
    """A trim below the retained boundary is the lease's first write."""
    pool = _pool()
    leased = _park(pool, _state(BASE[:20]))
    _, n, reports = _select(pool, BASE[:12] + [7, 8, 9])
    assert reports == [("live", 12)] and pool.lease.slot is leased
    assert pool.lease.written and leased.state.cache[0].offset == 12
    pool.end_request(False)
    assert leased not in pool.slots and (20, "abnormal_exit") in _losses(pool)


def test_zero_token_path_after_first_write_is_an_abnormal_exit():
    pool = _pool()
    _parked(pool, BASE[:32])
    _select(pool, BASE[:40])
    pool.lease.written = True
    pool.lease.slot.state.clear()  # dispatch clears an unpublished slot
    pool.end_request(True)
    assert pool.slots == [] and _losses(pool) == [(32, "abnormal_exit")]
    # Changed (M87 s2): the record itself was moved (no interior copy stands).
    assert _entries(pool) == {}


def test_cold_lease_failure_records_no_chat_loss():
    pool = _pool()
    _select(pool, BASE[:40])
    assert pool.lease.route == "cold"
    pool.lease.written = True
    pool.end_request(False)
    assert pool.slots == [] and _losses(pool) == []


def test_reset_clears_every_slot_and_entry_with_a_reason():
    pool = _pool()
    _park(pool, _state(BASE[:20]))
    _parked(pool, BASE[:32])
    pool.clear("reset")
    assert pool.slots == [] and _entries(pool) == {}
    assert sorted(_losses(pool)) == [(20, "reset"), (32, "reset")]


def test_every_reason_code_is_produced():
    seen = set()
    # evicted: the warm LRU drop.
    pool = _pool()
    record = _parked(pool, BASE[:32])
    pool._drop(record, "evicted")
    seen |= {r for _, r in _losses(pool)}
    # rewound, conversion_failed, abnormal_exit, reset: see the tests above.
    for test in (
        test_rewind_without_budget_records_rewound,
        test_compaction_failure_drops_only_that_chat,
        test_abnormal_exit_with_no_prompt_end_below_drops_the_chat,
        test_reset_clears_every_slot_and_entry_with_a_reason,
    ):
        recorded = []
        original = serial.SerialSlotPool.record_loss

        def spy(self, boundary, reason, chat_id=None, recorded=recorded):
            recorded.append(reason)
            return original(self, boundary, reason, chat_id)

        serial.SerialSlotPool.record_loss = spy
        try:
            test()
        finally:
            serial.SerialSlotPool.record_loss = original
        seen |= set(recorded)
    assert seen == set(serial.REASON_CODES)


def test_losses_reach_the_request_windows():
    pool = _pool()
    windows = serial.MemoryWindows("w")
    windows.begin("admission")
    pool.begin_request(windows)
    pool._drop(_parked(pool, BASE[:32]), "evicted")
    windows.close()
    report = pool.request_report(windows)
    # M87 s2 (scope 1, "Report"): each loss carries the chat_id of its record.
    assert report["losses"] == [
        {"chat_boundary": 32, "reason": "evicted", "chat_id": None}
    ]
    assert set(report) == {
        "windows",
        "window_count",  # C465
        "hot_count",
        "hot_bytes",
        "warm_parked_bytes",
        "warm_interior_bytes",
        "duplicate_bytes",
        "record_count",  # M87 s2
        "kv_backings",  # M87 s2
        "records",  # M87 s2
        "limit_bytes",
        "losses",
    }


def test_conversion_windows_are_recorded_per_attempt():
    pool = _pool(max_hot=1)
    windows = serial.MemoryWindows("w")
    windows.begin("admission")
    pool.begin_request(windows)
    _park(pool, _state(BASE[:20]))
    pool.windows = windows
    pool.lease = serial.SerialLease(
        slot=serial.ChatRecord(_state(BASE[50:70])),
        route="live",
        written=True,
        extra_hash=H,
    )
    pool.end_request(True)  # parks B, compacting A
    pool.windows = windows
    _select(pool, BASE[:30])  # expands A after compacting B
    windows.close()
    kinds = [w.kind for w in windows.windows]
    assert kinds == [
        "admission",
        "compact",  # A leaves the hot set when B parks
        "admission",
        "compact",  # B leaves before A's floor is built
        "admission",
        "restore",  # A's parked entry is expanded (moved)
        "admission",
    ]
    for window in windows.windows:
        if window.kind in ("compact", "restore"):
            assert window.largest_allocated > 0 and window.outcome == "done"
    assert windows.windows[-2].largest_released > 0  # moved layers released


# ---------------------------------------------------------------------------
# Scope 5: the warm store and admission order on scripted schedules
# ---------------------------------------------------------------------------


def test_warm_store_holds_more_than_todays_count_of_two():
    pool = _pool()
    for n in (16, 24, 32, 40, 48):
        _parked(pool, BASE[:n])
    assert sorted(_entries(pool)) == [16, 24, 32, 40, 48]


def test_warm_bytes_beyond_the_old_8_gib_cap(monkeypatch):
    pool = _pool(limit=1 << 40)
    manager = pool.manager
    assert manager.memory_max_bytes > 8 << 30  # derived from the threshold
    gib4 = 4 << 30
    monkeypatch.setattr(apc, "_cache_nbytes", lambda c: gib4 if c else 0)
    monkeypatch.setattr(serial, "cache_nbytes", lambda c: gib4 if c else 0)
    monkeypatch.setattr(
        manager.memory_plan, "serial_snapshot_bytes", lambda cache, n: gib4
    )
    for n in (16, 24, 32):
        _parked(pool, BASE[:n])
    assert len(pool.records) == 3
    assert _warm_bytes(pool) == 12 << 30


class _Bytes:
    """A scripted resident reader: base + every hot floor + every warm entry."""

    def __init__(self, base=0):
        self.base = base
        self.pool = None

    def __call__(self):
        return self.base + sum(r.nbytes() for r in self.pool.records)


def _scripted(max_hot, slack):
    reader = _Bytes()
    floor = lm.cache_nbytes(_state(BASE[:20]).cache)
    pool = _pool(max_hot=max_hot, limit=3 * floor + slack, reader=reader)
    reader.pool = pool
    return pool, floor


def test_compaction_before_a_warm_drop():
    pool, floor = _scripted(3, 0)
    _parked(pool, BASE[:16])
    _park(pool, _state(BASE[:20]))
    _park(pool, _state(BASE[50:70]))
    # A new floor needs room: the LRU idle hot slot is compacted first.
    assert pool.ensure_room(floor)
    assert pool.hot_count() == 1 and _entries(pool) == {16: True, 20: True}
    assert _losses(pool) == []


def test_warm_drop_only_after_compaction_cannot_cover_the_need():
    pool, floor = _scripted(3, 0)
    _parked(pool, BASE[:16])
    _park(pool, _state(BASE[:20]))
    _park(pool, _state(BASE[50:70]))
    # Fix round 4 (R3): a need no reclamation could cover changes nothing.
    assert not pool.ensure_room(10 * floor)
    assert pool.hot_count() == 2 and _losses(pool) == []
    # A need both compactions do not cover, one warm drop does: the drop
    # (LRU: the interior checkpoint) comes only after both compactions.
    parked = lm.cache_nbytes(apc._clone_prompt_cache_for_apc(_layers(20), compact=True))
    assert pool.ensure_room(3 * floor - 2 * parked)
    assert pool.hot_count() == 0
    assert _losses(pool) == [(16, "evicted")]


def test_no_compaction_when_the_saving_does_not_cover_the_cost():
    reader = _Bytes()
    pool = _pool(reader=reader, limit=1 << 30)
    reader.pool = pool
    state = _state(BASE[:20], floor=0)  # no floor beyond the used rows
    slot = _park(pool, state)
    compact, stage, floor = pool._compact_plan(slot)
    assert floor - compact <= 0
    reader.base = (1 << 30) - floor
    # M87 s2, scope 4 (c): compacted only "where that saves memory".
    assert pool.make_room(1, drops=False) is False
    assert pool.slots == [slot] and _entries(pool) == {}


def test_a_working_set_need_on_a_live_slot_compacts_another_slot():
    reader = _Bytes()
    floor = lm.cache_nbytes(_state(BASE[:20]).cache)
    chunk = 1024
    need = apc.APCManager(num_blocks=2, block_size=16).memory_plan.serial_bytes(
        _layers(20), 20, FLOOR, chunk, live=True
    )
    # Room for the compaction's own staging layer, not for the working set.
    pool = _pool(limit=2 * floor + need // 2, reader=reader)
    reader.pool = pool
    other = _park(pool, _state(BASE[50:70]))
    live = _park(pool, _state(BASE[:20]))
    assert not pool.fits(need)
    _, n, reports = _select(pool, BASE[:20] + list(range(1000, 1000 + chunk + 8)))
    assert reports == [("live", 20)] and pool.lease.slot is live
    assert other not in pool.slots and _entries(pool) == {20: True}
    assert pool.fits(need)


def test_a_working_set_need_that_cannot_fit_leaves_the_slot_and_goes_cold():
    reader = _Bytes()
    floor = lm.cache_nbytes(_state(BASE[:20]).cache)
    pool = _pool(limit=floor + 1, reader=reader)
    reader.pool = pool
    live = _park(pool, _state(BASE[:20]))
    layers = list(live.state.cache)
    _, n, reports = _select(pool, BASE[:20] + list(range(1000, 2100)))
    # The slot it could not afford is never trimmed.  Changed (M87 s2, scope 4
    # (d): whole records, "hot or parked", are dropped for the cold floor, a
    # loss recorded): it is dropped whole, not kept beside a refusal.
    assert reports == [("cold", 0)] and n == 0
    assert live not in pool.records and _losses(pool) == [(20, "evicted")]
    assert [layer.offset for layer in layers] == [20]


def test_count_driven_compaction_when_a_third_chat_parks():
    pool = _pool(max_hot=2)
    _park(pool, _state(BASE[:20]))
    _park(pool, _state(BASE[30:50]))
    _park(pool, _state(BASE[60:80]))
    assert pool.hot_count() == 2 and _entries(pool) == {20: True}
    assert _losses(pool) == []


def test_parking_copies_no_kv():
    pool = _pool()
    state = _state(BASE[:20])
    layer = state.cache[0]
    slot = _park(pool, state)
    assert slot.state.cache[0] is layer and _entries(pool) == {}


def test_exactly_one_lease_at_a_time():
    pool = _pool()
    _park(pool, _state(BASE[:20]))
    _select(pool, BASE[:30])
    first = pool.lease
    pool.end_request(True)
    _select(pool, BASE[:30])
    assert pool.lease is not first


# ---------------------------------------------------------------------------
# Scope 5 (D4): the decode / verify working set is charged before decode
# ---------------------------------------------------------------------------

MTP_ROWS = 33  # an MTP verify block, wider than one decode row


def _prefilled(pool, reader, suffix=(7, 8, 9)):
    """Two hot chats; the second is leased live and its suffix prefilled."""
    other = _park(pool, _state(BASE[50:70]))
    leased = _park(pool, _state(BASE[:20]))
    reader.pool = pool
    _select(pool, BASE[:20] + list(suffix))
    assert pool.lease.slot is leased
    pool.lease.written = True
    _extend(leased.state.cache[0], len(suffix))
    return other, leased


def _decode_charge(pool, cache, capacity, rows):
    return pool.manager.memory_plan.serial_bytes(
        cache, cache[0].offset, capacity, rows, live=True
    )


@pytest.mark.parametrize("rows", [1, MTP_ROWS])
def test_decode_charge_is_admitted_at_the_inclusive_limit_without_changes(rows):
    reader = _Bytes()
    pool = _pool(limit=1 << 40, reader=reader)
    other, leased = _prefilled(pool, reader)
    cache = leased.state.cache
    charge = _decode_charge(pool, cache, FLOOR, rows)
    assert charge > 0
    pool.limit_bytes = reader() + charge
    assert pool.admit_decode(cache, cache[0].offset, FLOOR, rows) == charge
    assert pool.slots == [other, leased] and _entries(pool) == {}
    assert _losses(pool) == []


def test_mtp_verify_rows_cost_at_least_one_decode_row():
    reader = _Bytes()
    pool = _pool(reader=reader)
    _, leased = _prefilled(pool, reader)
    cache = leased.state.cache
    plain = _decode_charge(pool, cache, FLOOR, 1)
    verify = _decode_charge(pool, cache, FLOOR, MTP_ROWS)
    wide = _decode_charge(pool, cache, FLOOR, 300)  # past one allocation step
    assert verify >= plain and wide > plain


def test_decode_charge_that_does_not_fit_compacts_an_idle_chat_first():
    reader = _Bytes()
    pool = _pool(reader=reader)
    other, leased = _prefilled(pool, reader)
    cache = leased.state.cache
    capacity = 2 * FLOOR  # the decode grows the leased floor
    charge = _decode_charge(pool, cache, capacity, MTP_ROWS)
    pool.limit_bytes = reader() + charge - 1
    assert not pool.fits(charge)
    assert pool.admit_decode(cache, cache[0].offset, capacity, MTP_ROWS) == charge
    # Room was made by compacting the idle chat; the leased slot is untouched.
    assert other not in pool.slots and _entries(pool) == {20: True}
    assert leased in pool.slots and pool.lease.slot is leased
    assert cache[0].offset == 23 and _losses(pool) == []
    assert pool.fits(charge)


def test_decode_charge_that_cannot_fit_is_refused_before_decode():
    reader = _Bytes()
    pool = _pool(reader=reader)
    other, leased = _prefilled(pool, reader)
    cache = leased.state.cache
    charge = _decode_charge(pool, cache, FLOOR, MTP_ROWS)
    # Below the leased slot's own floor: nothing can make the room.
    pool.limit_bytes = lm.cache_nbytes(leased.state.cache) + charge // 2
    with pytest.raises(apc.APCAdmissionError, match="decode / verify"):
        pool.admit_decode(cache, cache[0].offset, FLOOR, MTP_ROWS)
    # The leased slot is neither grown nor freed by the refusal.
    assert pool.lease.slot is leased and cache[0].offset == 23
    assert lm.cache_nbytes(leased.state.cache) <= pool.limit_bytes
    pool.end_request(False)  # the existing rejection
    # Changed (M87 s2, scope 1): the turn ends at its latest prompt end.
    assert leased.state.token_ids == BASE[:20] and _losses(pool) == []


# ---------------------------------------------------------------------------
# Fix round 2, Sol 1: cancellation between committed operations (real select)
# ---------------------------------------------------------------------------


class _Cancel:
    def __init__(self):
        self.on = False

    def __call__(self):
        return self.on


def _after(monkeypatch, pool, name, flag, *, when=lambda result: True):
    """Flip ``flag`` right after ``pool.<name>`` returns (a committed step)."""
    real = getattr(pool, name)

    def wrapped(*a, **kw):
        result = real(*a, **kw)
        if when(result):
            flag.on = True
        return result

    monkeypatch.setattr(pool, name, wrapped)


def _slot_state(slot):
    return (list(slot.state.token_ids), slot.state.cache[0].offset)


def test_cancel_after_the_preservation_copy_keeps_the_chat_once(monkeypatch):
    """Scope 2 copy made, then a cancel before the in-place use: the slot stays
    hot and intact, the copy just made is discarded (no duplicate, no loss)."""
    pool = _pool()
    slot = _park(pool, _state(BASE[:30]))
    before = _slot_state(slot)
    cancel = _Cancel()
    _after(monkeypatch, pool, "_compacted", cancel)
    restored, n, reports = _select(pool, BASE[:20] + [7, 8], cancelled=cancel)
    assert (restored, n, reports) == (None, 0, [])
    pool.end_request(False)
    assert pool.slots == [slot] and _slot_state(slot) == before
    assert _entries(pool) == {} and _losses(pool) == []


def test_cancel_before_the_preservation_copy_changes_nothing(monkeypatch):
    calls = []

    def _second():
        calls.append(1)
        return len(calls) == 2

    pool = _pool()
    slot = _park(pool, _state(BASE[:30]))
    before = _slot_state(slot)
    cancel = _Cancel()
    # Room made for the old branch, its copy not begun (M87 s2: the second
    # ``make_room`` of the in-place use, the one that drops nothing).
    _after(monkeypatch, pool, "make_room", cancel, when=lambda ok: ok and _second())
    copies = []
    real_compact = pool._compacted

    def counting(*a, **kw):
        copies.append(1)
        return real_compact(*a, **kw)

    monkeypatch.setattr(pool, "_compacted", counting)
    assert _select(pool, BASE[:20] + [7, 8], cancelled=cancel)[2] == []
    pool.end_request(False)
    assert copies == [] and _slot_state(slot) == before
    assert _entries(pool) == {} and _losses(pool) == []


def test_rewound_is_recorded_only_when_the_in_place_use_discards_the_tail(
    monkeypatch,
):
    # The limit cannot hold the tail; the cancel lands before the trim.
    pool = _no_room_for_the_tail()
    slot = _park(pool, _state(BASE[:30]))
    before = _slot_state(slot)
    cancel = _Cancel()
    # Fix round 4 (R3): the infeasible copy is refused by the feasibility check.
    _after(monkeypatch, pool, "make_room", cancel, when=lambda ok: not ok)
    assert _select(pool, BASE[:20] + [7, 8], cancelled=cancel)[2] == []
    pool.end_request(False)
    assert _slot_state(slot) == before and _losses(pool) == []
    # Uncancelled, the same use trims the slot and records the loss.
    _, n, reports = _select(pool, BASE[:20] + [7, 8])
    assert reports == [("live", 20)] and slot.state.cache[0].offset == 20
    assert _losses(pool) == [(30, "rewound")]


def test_cancel_immediately_before_moving_a_warm_entry_keeps_it_warm(monkeypatch):
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20]))
    _park(pool, _state(BASE[50:74]))  # A (20) is now a parked entry
    assert _entries(pool) == {20: True}
    cancel = _Cancel()
    _after(monkeypatch, pool, "make_room", cancel, when=lambda ok: ok)
    restored, n, reports = _select(pool, BASE[:30], cancelled=cancel)
    assert (restored, n, reports) == (None, 0, [])
    pool.end_request(False)
    # The count-driven compaction of B (committed) stands; A was not moved.
    assert _entries(pool) == {20: True, 24: True}
    assert pool.hot_count() == 0 and _losses(pool) == []
    # The other side of the edge: uncancelled, A is moved out of the store.
    _, n, reports = _select(pool, BASE[:30])
    assert reports == [("apc", 20)] and _entries(pool) == {24: True}


def test_a_cancel_between_room_making_compactions_stops_after_the_current_one(
    monkeypatch,
):
    reader = _Bytes()
    floor = lm.cache_nbytes(_state(BASE[:20]).cache)
    pool = _pool(max_hot=3, limit=3 * floor, reader=reader)
    reader.pool = pool
    first = _park(pool, _state(BASE[:20]))
    second = _park(pool, _state(BASE[50:70]))
    cancel = _Cancel()
    pool._cancel_check = cancel
    _after(monkeypatch, pool, "_compacted", cancel)
    assert not pool.ensure_room(3 * floor)  # would need both compacted
    pool._cancel_check = None
    assert first not in pool.slots and second in pool.slots  # LRU first, then stop
    assert _entries(pool) == {20: True} and _losses(pool) == []


def test_parking_at_request_end_is_not_stopped_by_the_requests_cancel():
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20]))
    pool._cancel_check = lambda: True  # left over from a cancelled request
    _park(pool, _state(BASE[50:70]))
    assert pool.hot_count() == 1 and _entries(pool) == {20: True}


# ---------------------------------------------------------------------------
# Fix round 2, Sol 2: one admission plan; the selected source is protected
# ---------------------------------------------------------------------------


def _one_slot_swap():
    """max_hot 1: A parked (the oldest warm entry), B hot."""
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20]))
    b = _park(pool, _state(BASE[50:74]))
    assert _entries(pool) == {20: True}
    return pool, b


def test_a_full_warm_store_never_drops_the_selected_source_for_the_swap():
    """Changed (M87 s2): there is no warm budget (one threshold, scope 4), so
    the shape is the plain swap; the restore source is never in the drop
    order (``test_m87s2_records.py`` pins it under pressure)."""
    pool, b = _one_slot_swap()
    restored, n, reports = _select(pool, BASE[:30])
    assert reports == [("apc", 20)] and n == 20
    assert _entries(pool) == {24: True}  # B compacted, A moved out
    assert _losses(pool) == []


def test_a_count_driven_swap_that_fits_only_after_the_allocator_cache_release(
    monkeypatch,
):
    pool, b = _one_slot_swap()
    cache = {"bytes": 1 << 41}  # far above the threshold until released
    real_clear = mx.clear_cache

    def clear():
        cache["bytes"] = 0
        real_clear()

    monkeypatch.setattr(mx, "clear_cache", clear)
    pool.reader = lambda: cache["bytes"]
    restored, n, reports = _select(pool, BASE[:30])
    # Released first, B's staging fits: B is compacted (not dropped), A moved.
    assert reports == [("apc", 20)]
    assert _entries(pool) == {24: True} and _losses(pool) == []


# Retired (M87 s2):
# test_a_count_driven_compaction_whose_staging_cannot_fit_drops_no_warm_entry
# -- scope 4: "the least recently used idle hot chat is compacted; room for
# that is made as below, and if it would cost a more recently used record,
# that chat is dropped itself" (an older record may be dropped for it).
# test_m87s2_records.py pins the new rule.


# ---------------------------------------------------------------------------
# Fix round 2, Sol 3: conversions credit no bytes still resident
# ---------------------------------------------------------------------------


class _FakeAllocator:
    """Active bytes of live fake layers; freed bytes stay cached until a clear."""

    def __init__(self, monkeypatch):
        import weakref

        self._weakref = weakref
        self.active = 0
        self.cache = 0
        self.samples = []
        real_clear = mx.clear_cache

        def clear():
            self.cache = 0
            real_clear()

        monkeypatch.setattr(mx, "clear_cache", clear)

    def layer(self, size):
        layer = type("FakeLayer", (), {})()
        layer.size = size
        self.active += size
        self._weakref.finalize(layer, self._free, size)
        self.sample()
        return layer

    def _free(self, size):
        self.active -= size
        self.cache += size

    def sample(self):
        self.samples.append(self.active + self.cache)

    @property
    def total(self):
        return self.active + self.cache


@pytest.mark.parametrize("kind", ["restore", "compact"])
def test_conversion_total_resident_stays_within_the_admitted_overlap(monkeypatch, kind):
    """Sol 3: the allocator keeps a released source layer cached until a clear;
    total resident (active + cache) is measured at every allocation inside the
    conversion, not only at its ends."""
    alloc = _FakeAllocator(monkeypatch)
    sources_sizes = [1000, 3000, 2000, 1500]
    if kind == "restore":
        dest = {s: 4 * s for s in sources_sizes}  # compact -> floor
    else:
        dest = {s: s // 4 for s in sources_sizes}  # floor -> compact
    layers = [alloc.layer(s) for s in sources_sizes]
    start = alloc.total
    alloc.samples.clear()

    def clone(source, targets):
        return alloc.layer(dest[source.size])

    out = serial.convert_layers(
        layers,
        clone,
        release=True,
        kind=kind,
        nbytes=lambda layer: layer.size,
        sync=lambda: None,
    )
    assert [layer.size for layer in out] == [dest[s] for s in sources_sizes]
    largest_source = max(sources_sizes)
    if kind == "restore":
        # The parked restore's admission: floor - source + 2 x largest layer.
        admitted = sum(dest.values()) - sum(sources_sizes) + 2 * largest_source
    else:
        # A compaction's admission: one staging layer (its saving comes after).
        admitted = max(dest.values())
    assert alloc.samples and max(alloc.samples) <= start + admitted
    alloc.sample()
    assert alloc.total == sum(dest.values())  # nothing released is still cached


def test_served_conversions_reclaim_at_every_layer_handoff(monkeypatch):
    """The pool's own compaction and expansion clear the allocator cache at
    every layer handoff (the mechanism the fake-allocator test bounds)."""
    calls = []
    real_clear = mx.clear_cache

    def counting_clear():
        calls.append(1)
        real_clear()

    monkeypatch.setattr(mx, "clear_cache", counting_clear)
    pool = _pool(max_hot=1)
    _park(pool, _state(BASE[:20], hybrid=True))
    hooks = []
    serial.conversion_fault_hook = lambda kind, i: hooks.append((kind, i, len(calls)))
    _park(pool, _state(BASE[50:74], hybrid=True))  # compacts A (2 layers)
    _select(pool, BASE[:30])  # compacts B, then expands A
    serial.conversion_fault_hook = None
    pairs = [
        (a, b) for a, b in zip(hooks, hooks[1:]) if a[0] == b[0] and b[1] == a[1] + 1
    ]
    assert len(pairs) == 3  # A's, B's compaction and A's expansion, 2 layers each
    for (kind, i, seen), (_, _, later) in pairs:
        assert later > seen, (kind, i)  # a clear between layer i and i + 1
