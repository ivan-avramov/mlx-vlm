"""Checker (M87 s1): pool-level behaviour the implementer's tests do not assert.

Synthetic small fp16 caches on CPU; today's live probe/rewind; a real APCManager warm store.
Each test carries its class in the docstring: DEFECT / INVARIANT / NEW.
"""

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm
from mlx_vlm.models.cache import cache_nbytes

H = 11
FLOOR = 2048
BASE = list(range(100, 400))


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


def _layers(n):
    kv = lm.PreallocKVCache(FLOOR)
    _extend(kv, n)
    return [kv]


def _state(tokens):
    state = PromptCacheState(rewind_enabled=True)
    state.update(list(tokens), _layers(len(tokens)))
    state.serial_apc_hash = H
    return state


def _pool(
    max_hot=2, *, limit=64 << 30, reader=None, reserve=0, floor_bytes=0, baseline=0
):
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    return serial.SerialSlotPool(
        manager,
        max_hot=max_hot,
        limit_bytes=limit,
        state_factory=PromptCacheState,
        baseline_bytes=baseline,
        reserve_bytes=reserve,
        floor_bytes=floor_bytes,
        reader=reader or (lambda: 0),
    )


def _park(pool, state):
    pool.begin_request(None)
    pool.lease = serial.SerialLease(
        slot=serial.ChatRecord(state), route="live", written=True, extra_hash=H
    )
    pool.end_request(True)
    return next(s for s in pool.slots if s.state is state)


def _select(pool, tokens, **kw):
    reports = []
    restored, n = pool.select(
        list(tokens),
        extra_hash=H,
        maximum=len(tokens) - 1,
        capacity=FLOOR,
        chunk_size=1024,
        suffix_is_text_only=lambda n: True,
        prime_rope=lambda: True,
        report=lambda route, b, layers=0, reason="none", replay=0: reports.append(
            (route, b)
        ),
        **kw,
    )
    return restored, n, reports


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


def test_hot_continuation_at_retained_boundary_cancelled_before_any_write_keeps_the_chat():
    """DEFECT (spec scope 4: a slot is invalidated by an abnormal exit only after its first write).

    A request that continues a hot chat exactly at its retained boundary performs no trim and no
    rewind. If it is cancelled before its first prefill chunk, nothing was written: the chat must
    stay hot, and no `abnormal_exit` may be recorded.
    """
    pool = _pool()
    a = _park(pool, _state(BASE[:64]))
    snapshot_ids = [id(l) for l in a.state.cache]
    pool.begin_request(None)
    # the next turn extends the retained 64 tokens: usable boundary == retained boundary
    restored, n, reports = _select(pool, BASE[:64] + [5, 6, 7, 8])
    assert reports == [("live", 64)] and pool.lease.slot is a
    # cancelled right after routing, before generate_step's first prefill chunk
    pool.end_request(False)
    assert (
        a in pool.slots and a.state.cache is not None
    ), "the unwritten chat was invalidated"
    assert a.state.token_ids == BASE[:64]
    assert "abnormal_exit" not in [r for _, r in _losses(pool)]
    assert [id(l) for l in a.state.cache] == snapshot_ids


def test_threshold_never_crossed_on_a_scripted_three_chat_schedule():
    """INVARIANT (T4): with a reader that sums the real resident bytes, no admission leaves the
    resident bytes above the limit, whatever the conversions and drops chosen."""
    chats = [BASE[:96] + [i] * 8 for i in (1, 2, 3, 4)]
    one_floor = cache_nbytes(_layers(0)) or 0

    def resident_of(pool):
        total = 0
        for s in pool.slots:
            if s.state.cache is not None:
                total += cache_nbytes(s.state.cache)
        if pool.lease is not None and pool.lease.slot is not None:
            st = pool.lease.slot.state
            if st.cache is not None and pool.lease.slot not in pool.slots:
                total += cache_nbytes(st.cache)
            # M87 s2: once written the state holds the restored floor itself
            # (the copy route); count those arrays once.
            if pool.lease.restored is not None and pool.lease.restored is not st.cache:
                total += cache_nbytes(pool.lease.restored)
        # M87 s2: the pool's compact records (the manager's store is unused).
        total += sum(cache_nbytes(r.compact) for r in pool.records if not r.hot)
        return total

    floor = cache_nbytes(_state(BASE[:96]).cache)
    limit = int(floor * 2.5)
    holder = {}
    pool = _pool(
        max_hot=2,
        limit=limit,
        reader=lambda: resident_of(holder["p"]),
        floor_bytes=floor,
    )
    holder["p"] = pool
    peak = 0
    for turn in range(3):
        for i, tokens in enumerate(chats[:3]):
            full = tokens + [turn] * 4
            pool.begin_request(None)
            try:
                restored, n, reports = _select(pool, full)
            except Exception:
                pool.end_request(False)
                continue
            peak = max(peak, resident_of(pool))
            lease = pool.lease
            st = lease.slot.state
            cache = (
                st.cache if lease.route == "live" else (lease.restored or _layers(0))
            )
            lease.written = True
            for layer in cache:
                _extend(layer, len(full) - layer.offset)
            st.update(list(full), cache)
            st.serial_apc_hash = H
            peak = max(peak, resident_of(pool))
            pool.end_request(True)
            peak = max(peak, resident_of(pool))
    assert peak <= limit, f"resident {peak} crossed the limit {limit}"


def test_fits_boundary_is_inclusive_and_reserve_is_charged():
    """INVARIANT: fits() admits exactly up to limit - reserve - resident and not a byte more."""
    pool = _pool(limit=1000, reserve=100, reader=lambda: 300)
    assert pool.fits(600) and not pool.fits(601)


def test_cancel_during_ensure_room_commit_leaves_leased_chat_parked():
    """INVARIANT: a cancel noticed after a committed compaction stands but the request ends and the
    hot chat's own slot is unchanged (spec scope 4, cancel after commit point)."""
    pool = _pool(max_hot=2)
    a = _park(pool, _state(BASE[:64]))
    b = _park(pool, _state(BASE[:32] + [9] * 40))
    calls = {"n": 0}

    def cancelled():
        calls["n"] += 1
        return calls["n"] > 3

    pool.begin_request(None)
    restored, n, reports = _select(pool, BASE[:64] + [1, 2], cancelled=cancelled)
    pool.end_request(False)
    assert {id(s) for s in pool.slots} <= {id(a), id(b)}
    for s in pool.slots:
        assert s.state.cache is not None
    assert not [r for _, r in _losses(pool) if r == "conversion_failed"]


@pytest.mark.xfail(
    strict=True,
    reason="API-level hardening gap only: on the served path reset runs as a GPU-thread control "
    "item between requests, so no lease is out; the pool itself does not refuse",
)
def test_clear_while_a_hot_slot_is_leased_does_not_free_it():
    """DEFECT candidate (spec scope 4: no free while a lease is out): Pool.clear() called with a
    lease out must not free the leased slot's cache."""
    pool = _pool()
    a = _park(pool, _state(BASE[:64]))
    pool.begin_request(None)
    _select(pool, BASE[:64] + [1, 2, 3])
    assert pool.lease.slot is a
    try:
        pool.clear("reset")
    except Exception:
        pass
    assert a.state.cache is not None, "a leased slot was freed by clear()"


def test_d1_cancelled_continuation_routes_live_again_and_a_trimming_route_counts_as_written():
    """INVARIANT (delivery 2, D1 rule): an unwritten at-boundary continuation, once cancelled, leaves
    the chat routable live; a route that trims below the retained boundary is written at routing, so
    its abnormal exit drops only that chat, with `abnormal_exit`."""
    pool = _pool()
    a = _park(pool, _state(BASE[:64]))
    pool.begin_request(None)
    _select(pool, BASE[:64] + [5, 6])
    assert pool.lease.written is False
    pool.end_request(False)
    pool.begin_request(None)
    _, n, reports = _select(pool, BASE[:64] + [7, 8, 9])
    assert reports == [("live", 64)] and pool.lease.slot is a
    pool.end_request(False)

    pool = _pool(max_hot=1)
    b = _park(pool, _state(BASE[:64]))
    pool.begin_request(None)
    _, n, reports = _select(
        pool, BASE[:40] + [999, 998]
    )  # edit below the retained boundary
    assert reports == [("live", 40)] and pool.lease.written is True
    pool.end_request(False)
    assert b not in pool.slots and ("abnormal_exit" in [r for _, r in _losses(pool)])


def test_d4_admit_decode_charges_exactly_against_the_threshold_and_refuses_without_side_effects():
    """NEW (delivery 2, D4): admit_decode admits at the exact limit, refuses one byte below with
    APCAdmissionError, and a refusal changes no slot or entry."""
    state = _state(BASE[:64])
    cap = FLOOR * 2  # growth above the existing floor makes the charge non-zero
    probe = _pool(limit=1 << 40)
    charge = probe.manager.memory_plan.serial_bytes(state.cache, 64, cap, 1, live=True)
    assert charge > 0
    resident = 10_000

    def pool_with(limit):
        p = _pool(limit=limit, reader=lambda: resident, reserve=0)
        _park(p, state)
        return p

    ok = pool_with(resident + charge)
    assert ok.admit_decode(state.cache, 64, cap, 1) == charge
    tight = pool_with(resident + charge - 1)
    tight.begin_request(None)  # the request's own slot is leased and protected
    tight.lease = serial.SerialLease(slot=tight.slots[0], route="live", written=True)
    before = (len(tight.slots), len(tight.records))
    with pytest.raises(apc.APCAdmissionError):
        tight.admit_decode(state.cache, 64, cap, 1)
    assert (len(tight.slots), len(tight.records)) == before
    assert state.cache is not None
