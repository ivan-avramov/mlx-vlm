"""Checker (M87 s1, delivery 9, fix round 6 follow-ups 2 and 3), written against the delivery-8
candidate (`fix6-mlx-vlm.diff`) first, then run on the final one (`fix6final-mlx-vlm.diff`).

Rules under test (designer, `brief-fix6c.md` / `brief-fix6d.md`):

 * A request continues a chat's lineage only when it routes from that chat's hot slot, its parked
   entry or its latest prompt-end interior.  Any other restore (a shared >= 1 024-token prefix, an
   edit below the prompt end, a regenerate from an older prompt end) starts a branch: the old
   branch's entries rank as another chat's, by least-recent use, never as superseded.
 * A branch root that is an interval interior ranks LAST in class (1): non-root interval interiors
   go first, then branch roots, then the other classes.  One ranking for every path: the pool's own
   drops, the manager's idle eviction and the capture victim loop.  A root never outranks a chat's
   latest prompt end.

Scenarios are judged by outcome (routes, surviving entries), as in round 8, and use the same
gated-delta model of a hot slot (``_gated_probe``).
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
INTERVAL = 1024

A = list(range(10_000, 12_000))
B = list(range(20_000, 22_000))
C = list(range(30_000, 32_000))
X = list(range(90_000, 92_000))
REPLY = {
    k: list(range(60_000 + 1000 * i, 60_000 + 1000 * i + 300))
    for i, k in enumerate("ABC")
}
ECHO = {
    k: list(range(70_000 + 1000 * i, 70_000 + 1000 * i + 300))
    for i, k in enumerate("ABC")
}
USER = {
    k: list(range(80_000 + 1000 * i, 80_000 + 1000 * i + 300))
    for i, k in enumerate("ABC")
}
PE = 1800 - 1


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


def _state(tokens):
    state = PromptCacheState(rewind_enabled=True)
    state.update(list(tokens), _layers(len(tokens)))
    state.serial_apc_hash = H
    return state


class _Bytes:
    def __init__(self):
        self.pool = None

    def __call__(self):
        pool = self.pool
        hot = sum(
            serial._slot_bytes(s.state) for s in pool.slots if s.state.cache is not None
        )
        return WEIGHTS + hot + pool._warm_bytes()


def _pool(budget, max_hot=2):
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
    assert pool.manager.memory_max_bytes == budget
    return pool


def _gated_probe(state, tokens, **kw):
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


def _capture(pool, prefix, root=False):
    return pool.manager._store_serial_exact(
        tuple(prefix), _layers(len(prefix)), extra_hash=H, root=root
    )


def _turn(pool, tokens, served):
    pool.begin_request(None)
    _, n, reports = _select(pool, tokens)
    lease = pool.lease
    end = len(tokens) - pool.manager.exact_cache_guard_tokens
    for boundary in (INTERVAL, end):
        if n < boundary <= end:
            _capture(pool, tokens[:boundary])
    retained = list(tokens) + list(served)
    lease.slot.state.update(retained, _layers(len(retained)))
    lease.slot.state.serial_apc_hash = H
    lease.written = True
    pool.end_request(True)
    pool.finish_request()
    return reports


def _stored(pool):
    with pool.manager.lock:
        return {e.token_ids for e in pool.manager._exact_cache.values()}


def _warm(pool):
    with pool.manager.lock:
        return {
            (e.token_ids[0], len(e.token_ids)): e.parked
            for e in pool.manager._exact_cache.values()
        }


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


def _mark_root(pool, first, length):
    with pool.manager.lock:
        (entry,) = [
            e
            for e in pool.manager._exact_cache.values()
            if e.token_ids[0] == first and len(e.token_ids) == length
        ]
        entry.serial_root = True


# ---------------------------------------------------------------------------
# 1. F1 probe (round 8): marker removed, kept as a passing test (see test_checker_round8.py)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 2. the lineage rule
# ---------------------------------------------------------------------------


def test_a_shared_prefix_chat_leaves_the_sharing_chat_its_prompt_end_and_it_can_return():
    """C (older), A, then N sharing A's first 1100 tokens (a >= 1024-token system prompt) and
    diverging.  N is a new lineage: A's prompt end survives N's captures (C's, less recently used,
    goes first), and A, returning with a diverging body, restores from its own prompt end.
    """
    pool = _pool(900_000, max_hot=1)
    _turn(pool, C[:1800], REPLY["C"][:100])
    _turn(pool, A[:1800], REPLY["A"][:100])
    n_prompt = A[:1100] + X[:700]
    assert _turn(pool, n_prompt, REPLY["B"][:50])[0] == ("apc", INTERVAL)
    assert tuple(A[:PE]) in _stored(pool), (
        sorted(map(len, _stored(pool))),
        _losses(pool),
    )
    a2 = A[:1800] + ECHO["A"][:100] + USER["A"][:50]
    assert _turn(pool, a2, REPLY["A"][:50]) == [("apc", PE)], (
        _warm(pool),
        _losses(pool),
    )


@pytest.mark.parametrize("edit_at", [1100, 1500, 1790])
def test_an_edit_below_the_prompt_end_is_a_branch_and_the_old_branch_ranks_as_another_chat(
    edit_at,
):
    """A edits its own earlier text below the prompt end (the body diverges at `edit_at`; the prompt end
    is 1799).  The edit restores from A's interval interior, which is not its latest prompt end: a new
    branch.  A's old prompt end must then be dropped by recency like any other chat's, never as
    'superseded' ahead of an older chat's: C (older) goes before A's old branch."""
    pool = _pool(900_000, max_hot=1)
    _turn(pool, C[:1800], REPLY["C"][:100])
    _turn(pool, A[:1800], REPLY["A"][:100])
    edit = A[:edit_at] + X[: 1800 - edit_at]
    assert _turn(pool, edit, REPLY["B"][:50])[0][0] == "apc"
    stored = _stored(pool)
    a_pe, c_pe = tuple(A[:PE]), tuple(C[:PE])
    assert _losses(
        pool
    ), "the scenario must create memory pressure (else it proves nothing)"
    assert not (a_pe not in stored and c_pe in stored), (
        sorted(map(len, stored)),
        _losses(pool),
    )


@pytest.mark.parametrize("budget", [760_000, 850_000])
def test_a_regenerate_from_an_older_prompt_end_is_a_branch_and_the_latest_prompt_end_stays_ranked_as_a_chat(
    budget,
):
    """An agentic chat A runs two tool turns (prompt ends 999, 1159, 1319) beside an older chat B.
    The user then regenerates the first tool turn: the new body extends A's 1159 prompt end, an
    OLDER prompt end of A (its latest is 1319).  That is a branch.  A's latest prompt end (1319) then
    ranks as another chat's (by recency, A is newer than B): B's prompt end goes before it.
    """
    pool = _pool(budget, max_hot=1)
    _turn(pool, B[:1500], REPLY["B"][:100])
    prompt = A[:1000]
    _turn(pool, prompt, REPLY["A"][:60])
    prompts = []
    for k in range(2):
        prompt = (
            prompt
            + ECHO["A"][100 * k : 100 * k + 60]
            + USER["A"][100 * k : 100 * k + 100]
        )
        prompts.append(prompt)
        assert _turn(pool, prompt, REPLY["A"][:60])[0][0] == "apc"
    assert tuple(prompts[0][:1159]) in _stored(
        pool
    ), "the older prompt end must still be warm"
    latest = tuple(
        prompts[-1][: len(prompts[-1]) - pool.manager.exact_cache_guard_tokens]
    )
    older = prompts[0]  # 1160 tokens; its prompt end 1159 is an older prompt end of A
    regen = older + ECHO["A"][100:160] + X[:100]
    reports = _turn(pool, regen, REPLY["A"][:60])
    assert reports == [("apc", len(older) - 1)], reports
    stored = _stored(pool)
    b_pe = tuple(B[:1499])
    assert _losses(
        pool
    ), "the scenario must create memory pressure (else it proves nothing)"
    assert not (latest not in stored and b_pe in stored), (
        sorted(map(len, stored)),
        _losses(pool),
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "FINDING F2 (residual, documented by the implementer, designer rule 'a hot route continues the "
        "slot's chat'): on a model that rewinds a hot slot IN PLACE, an unrelated chat sharing a >= 1 024-token "
        "prefix with a hot slot routes to that slot, continues its lineage, and the first chat's prompt end "
        "(which the new request does not extend) drops as 'superseded' before an older chat's."
    ),
)
def test_a_shared_prefix_chat_through_the_hot_route_costs_the_sharing_chat_its_prompt_end(
    monkeypatch,
):
    import sys

    monkeypatch.setattr(
        sys.modules[__name__], "_gated_probe", dispatch._probe_live_prefix
    )
    pool = _pool(900_000, max_hot=1)
    _turn(pool, C[:1800], REPLY["C"][:100])
    _turn(pool, A[:1800], REPLY["A"][:100])
    assert _turn(pool, A[:1100] + X[:700], REPLY["B"][:50]) == [("live", 1100)]
    stored = _stored(pool)
    a_pe, c_pe = tuple(A[:PE]), tuple(C[:PE])
    assert not (a_pe not in stored and c_pe in stored), (
        sorted(map(len, stored)),
        _losses(pool),
    )


# ---------------------------------------------------------------------------
# 3. the shared-prefix agentic shape
# ---------------------------------------------------------------------------

SHARED = A[:1100]  # a >= 1024-token system prompt / tool list shared by both chats


def _agentic(pool, check):
    """Two chats sharing SHARED alternate three tool-call turns (the body = previous prompt + a tool
    call and its result; the served reply is not retained, so each turn rewinds to its own chat's
    previous prompt end).  ``check(turn, tag)`` runs after each turn."""
    prompts = {"A": SHARED + A[1100:1700], "B": SHARED + X[:600]}
    expect = {}
    for k in range(3):
        for tag in "AB":
            if k:
                prompts[tag] = (
                    prompts[tag]
                    + ECHO[tag][100 * (k - 1) : 100 * (k - 1) + 60]
                    + USER[tag][100 * (k - 1) : 100 * (k - 1) + 100]
                )
            reports = _turn(pool, prompts[tag], REPLY[tag][:60])
            expect[tag] = len(prompts[tag]) - pool.manager.exact_cache_guard_tokens
            check(k, tag, reports, dict(prompts), dict(expect))


@pytest.mark.parametrize("budget", [800_000, 900_000, 1_000_000, 1_300_000])
def test_two_agentic_chats_sharing_a_system_prefix_keep_their_rewind_points(budget):
    pool = _pool(budget, max_hot=2)
    seen = {}

    def check(k, tag, reports, prompts, expect):
        route = reports[0]
        if k == 0 and tag == "A":
            assert route == ("cold", 0), reports
        elif k == 0:
            # B's first turn: the shared prefix restores from A's interval interior (a branch)
            assert route[0] == "apc" and route[1] >= INTERVAL, (reports, _losses(pool))
        else:
            # every later turn rewinds to its own chat's previous prompt end
            assert route == ("apc", seen[tag]), (
                k,
                tag,
                reports,
                _warm(pool),
                _losses(pool),
            )
        seen[tag] = expect[tag]
        stored = _stored(pool)
        for other in "AB":
            if other not in seen:
                continue
            latest = tuple(prompts[other][: seen[other]])
            intervals = [s for s in stored if len(s) == INTERVAL]
            assert latest in stored or not intervals, (
                k,
                tag,
                "chat",
                other,
                "lost its latest prompt end while an interval interior remains",
                sorted(map(len, stored)),
                _losses(pool),
            )

    _agentic(pool, check)


# ---------------------------------------------------------------------------
# 4. branch roots last in class (1), on every path
# ---------------------------------------------------------------------------


def _two_chats_with_a_root(budget=2_000_000, max_hot=3):
    pool = _pool(budget, max_hot=max_hot)
    _turn(pool, A[:1800], REPLY["A"][:100])
    _mark_root(
        pool, A[0], INTERVAL
    )  # A's interval interior (the older one) is a branch root
    _turn(pool, B[:1800], REPLY["B"][:100])
    warm = _warm(pool)
    assert {(A[0], 1024), (A[0], PE), (B[0], 1024), (B[0], PE)} <= set(warm), warm
    return pool


def test_the_managers_idle_eviction_takes_non_root_intervals_then_roots_then_prompt_ends():
    pool = _two_chats_with_a_root()
    order = []
    for _ in range(4):
        before = set(_warm(pool))
        with pool.manager.lock:
            pool.manager._evict_idle_locked()
        gone = before - set(_warm(pool))
        assert len(gone) == 1, gone
        order.extend(gone)
    # the non-root interval (B,1024) first; the root (A,1024) second; then prompt ends (any order of chats)
    assert order[0] == (B[0], 1024), order
    assert order[1] == (A[0], 1024), order
    assert {order[2][1], order[3][1]} == {PE}, order


def test_the_pools_own_drop_takes_non_root_intervals_then_roots_then_prompt_ends():
    pool = _two_chats_with_a_root()
    order = []
    for _ in range(4):
        before = set(_warm(pool))
        assert pool._drop_lru_warm()
        gone = before - set(_warm(pool))
        assert len(gone) == 1, gone
        order.extend(gone)
    assert order[0] == (B[0], 1024), order
    assert order[1] == (A[0], 1024), order
    assert {order[2][1], order[3][1]} == {PE}, order


def test_the_capture_victim_loop_takes_a_non_root_interval_before_a_root():
    """A fresh chat's interval capture needs 131 kB of room.  Candidates: A's root interval and B's
    non-root interval (A's is older).  B's goes; A's root stays."""
    pool = _two_chats_with_a_root()
    # shrink the warm budget so that the four entries fill it (a fifth does not fit)
    with pool.manager.lock:
        held = sum(
            apc._cache_nbytes(e.prompt_cache)
            for e in pool.manager._exact_cache.values()
        )
    pool.manager.memory_max_bytes = held + 1000
    pool.begin_request(None)
    _select(pool, C[:1800])
    assert _capture(pool, C[:INTERVAL])
    warm = _warm(pool)
    pool.end_request(False)
    pool.finish_request()
    assert (A[0], 1024) in warm, (warm, _losses(pool))
    assert (B[0], 1024) not in warm, (warm, _losses(pool))
    assert (A[0], PE) in warm and (B[0], PE) in warm, (warm, _losses(pool))


def test_an_interval_capture_skips_rather_than_displace_a_root_or_a_prompt_end():
    """With only a root interval and prompt ends left, a non-root interval capture ranks before the
    root: it displaces nothing and is skipped (the memory skip counts), never taking the root or a
    prompt end."""
    pool = _two_chats_with_a_root()
    with pool.manager.lock:
        key = next(
            k
            for k, e in pool.manager._exact_cache.items()
            if e.token_ids[0] == B[0] and len(e.token_ids) == 1024
        )
        del pool.manager._exact_cache[key]
        held = sum(
            apc._cache_nbytes(e.prompt_cache)
            for e in pool.manager._exact_cache.values()
        )
    pool.manager.memory_max_bytes = held + 1000
    before = _warm(pool)
    pool.begin_request(None)
    _select(pool, C[:1800])
    assert _capture(pool, C[:INTERVAL]) is False
    pool.end_request(False)
    pool.finish_request()
    assert _warm(pool) == before, (before, _warm(pool))


def test_a_prompt_end_capture_takes_a_shared_prefix_root_before_another_chats_latest_prompt_end():
    """The shared-prefix shape at a budget that holds only two prompt ends and one 1024 interval:
    chat A's interval is a root (B restores from it).  B's prompt-end capture needs room: the root
    interval goes (class 1, last of it), never A's or B's prompt end -- the capture path's old 'never
    drop a root' guard would take A's prompt end instead."""
    pool = _pool(520_000, max_hot=2)
    _turn(pool, A[:1100] + A[1100:1800], REPLY["A"][:60])
    _mark_root(pool, A[0], INTERVAL)
    reports = _turn(pool, SHARED + X[:700], REPLY["B"][:60])
    assert reports[0] == ("apc", INTERVAL), (reports, _warm(pool), _losses(pool))
    stored = _stored(pool)
    assert tuple(A[:PE]) in stored and tuple((SHARED + X[:700])[:PE]) in stored, (
        sorted(map(len, stored)),
        _losses(pool),
    )
