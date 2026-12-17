"""Checker (M87 s1, delivery 8, fix round 6 / C464, C465), written against spec v0.3.6 before the fix
was applied and run on `274a5fe0` first.

Scenarios are continuation reuse (spec scope 5, "Evaluation"), judged by OUTCOME -- the route a
returning chat takes and which entries survive -- not by the pool's internal ranks:

 (a) the run's two-chat shape with turn bodies that diverge after the prompt; an agentic chat of
     tool-call turns beside a warm chat; a canonical continuation; a fresh chat's interval
     captures; the manager's own eviction paths.
 (b) the warm budget without the step workspace (V at 45 GB, max_hot 2) while load feasibility and
     every admission still count it.
 (c) window ordinals and the count on every publication surface.
 (d) documented limits of the chat attribution (strict xfail where the order drops a returning
     chat's rewind point while a lower-value entry remains).

A gated-delta layer's recurrent state rewinds only through a snapshot at the cut, so the scenarios
route through ``_gated_probe``: ``_probe_live_prefix`` refusing an in-place rewind below a hot slot's
retained boundary (what it returns for a non-trimmable cache whose snapshot ring has no snapshot at
the cut).  Every turn is driven as a served request: ``select``, the prefill's captures
(``_store_serial_exact``: the interval boundary and the guarded prompt end), the slot retaining prompt
+ served reply, ``end_request``.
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
TOKEN = 128  # bytes of one compact token (1 fp16 layer, 1 head x 32)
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
    """A pool whose warm budget is ``budget`` bytes and whose threshold never binds otherwise."""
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


def _capture(pool, prefix):
    return pool.manager._store_serial_exact(
        tuple(prefix), _layers(len(prefix)), extra_hash=H, root=False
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


def _warm(pool):
    with pool.manager.lock:
        return {
            (e.token_ids[0], len(e.token_ids)): e.parked
            for e in pool.manager._exact_cache.values()
        }


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


PE = 1800 - 1


# ---------------------------------------------------------------------------
# (a) continuation reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [740_000, 800_000, 900_000, 1_000_000, 1_200_000])
def test_two_full_chats_each_return_from_their_own_prompt_end(budget):
    """The run's `two/*` shape: A and B (about full chats) both hot at max_hot 2, a budget that holds
    three prompt ends and then some.  Turn 2 of each carries a fixed echo, not the served reply, so
    the hot slot cannot rewind and the parked form cannot serve it: each returns from its own
    prompt-end interior (not cold)."""
    pool = _pool(budget, max_hot=2)
    assert _turn(pool, A[:1800], REPLY["A"][:100]) == [("cold", 0)]
    assert _turn(pool, B[:1800], REPLY["B"][:100]) == [("cold", 0)]
    a2 = A[:1800] + ECHO["A"][:100] + USER["A"][:50]
    assert _turn(pool, a2, REPLY["A"][:50]) == [("apc", PE)], _losses(pool)
    b2 = B[:1800] + ECHO["B"][:100] + USER["B"][:50]
    assert _turn(pool, b2, REPLY["B"][:50]) == [("apc", PE)], _losses(pool)


@pytest.mark.parametrize("budget", [450_000, 600_000, 800_000, 1_100_000])
def test_an_agentic_chat_rewinds_every_tool_turn_and_the_warm_chat_still_returns(
    budget,
):
    """An agentic chat A (body = previous prompt + a tool call + the result: the served reply is not
    retained, so each turn rewinds to the previous prompt end) runs three tool turns beside a warm
    chat B (max_hot 1).  Every tool turn restores A's previous prompt end, and B, returning with a
    diverging body, still restores its own prompt end."""
    pool = _pool(budget, max_hot=1)
    _turn(pool, B[:1500], REPLY["B"][:100])
    prompt = A[:1000]
    assert _turn(pool, prompt, REPLY["A"][:60]) == [("cold", 0)]
    routes = []
    for k in range(3):
        prompt = (
            prompt
            + ECHO["A"][100 * k : 100 * k + 60]
            + USER["A"][100 * k : 100 * k + 100]
        )
        routes.append(_turn(pool, prompt, REPLY["A"][:60]))
    assert routes == [[("apc", 999)], [("apc", 1159)], [("apc", 1319)]], _losses(pool)
    b2 = B[:1500] + ECHO["B"][:100] + USER["B"][:50]
    assert _turn(pool, b2, REPLY["B"][:50]) == [("apc", 1499)], (
        _warm(pool),
        _losses(pool),
    )


@pytest.mark.parametrize("budget", [600_000, 800_000, 1_200_000])
def test_a_canonical_continuation_restores_the_parked_entry(budget):
    """B's chat is compacted when A arrives (max_hot 1).  B's next turn is the canonical continuation
    (prompt + the served reply + a new user turn): it restores the parked entry at the retained
    boundary, past B's prompt end."""
    pool = _pool(budget, max_hot=1)
    _turn(pool, B[:1500], REPLY["B"][:100])
    _turn(pool, A[:1500], REPLY["A"][:100])
    b2 = B[:1500] + REPLY["B"][:100] + USER["B"][:60]
    assert _turn(pool, b2, REPLY["B"][:30]) == [("apc", 1600)], (
        _warm(pool),
        _losses(pool),
    )


def test_a_fresh_chats_interval_capture_does_not_take_another_chats_prompt_end():
    """A and B are warm (each a prompt-end interior; B also an interval interior).  A fresh third chat
    C starts and its interval capture needs room: it may displace an interval interior, never another
    chat's prompt end."""
    pool = _pool(720_000, max_hot=2)
    _turn(pool, A[:1800], REPLY["A"][:100])
    _turn(pool, B[:1800], REPLY["B"][:100])
    assert (A[0], PE) in _warm(pool) and (B[0], PE) in _warm(pool)
    pool.begin_request(None)
    _select(pool, C[:1800])
    assert _capture(pool, C[:INTERVAL])
    warm = _warm(pool)
    assert (A[0], PE) in warm and (B[0], PE) in warm, (warm, _losses(pool))
    pool.end_request(False)
    pool.finish_request()


def test_the_managers_idle_eviction_takes_an_interval_interior_before_a_prompt_end():
    """The manager's own eviction path (`_evict_idle_locked`, used by prepare_serial_cold /
    _make_room) follows the value order: with the oldest entry a hot chat's prompt end and a newer
    one an interval interior, the interval interior goes."""
    pool = _pool(2_000_000, max_hot=2)
    _turn(pool, A[:1000], REPLY["A"][:100])  # A: its prompt end only (the OLDEST entry)
    _turn(pool, B[:1800], REPLY["B"][:100])  # B: interval + prompt end
    before = _warm(pool)
    assert (A[0], 999) in before
    with pool.manager.lock:
        pool.manager._evict_idle_locked()
    gone = set(before) - set(_warm(pool))
    assert gone and all(length == INTERVAL for _, length in gone), gone


def test_the_manager_capture_victim_loop_takes_an_interval_interior_before_a_prompt_end():
    """The manager's capture path over the warm budget evicts an interval interior, not the hot chats'
    prompt ends."""
    pool = _pool(2_000_000, max_hot=2)
    _turn(pool, A[:1000], REPLY["A"][:100])  # the oldest entry is A's prompt end
    _turn(pool, B[:1800], REPLY["B"][:100])
    pool.begin_request(None)
    _select(pool, C[:1800])
    with pool.manager.lock:
        resident = pool.manager._resident_bytes_locked()
    pool.manager.memory_max_bytes = resident + INTERVAL * TOKEN - 1  # one drop needed
    assert _capture(pool, C[:INTERVAL])
    warm = _warm(pool)
    assert (A[0], 999) in warm and (B[0], PE) in warm, (warm, _losses(pool))
    pool.end_request(False)
    pool.finish_request()


# ---------------------------------------------------------------------------
# (b) the warm budget without the step workspace
# ---------------------------------------------------------------------------

V_LIMIT = 48_318_382_080
V_WEIGHTS = 19_684_320_130
V_FLOOR = 5_317_132_288
V_ALLOWANCE = 1_073_741_824
V_WORKSPACE = 2_509_684_736


class _FixedWorkspace:
    def load_bytes(self):
        return V_WORKSPACE

    def prefill_bytes(self, suffix, context, chunk=None):
        return V_WORKSPACE

    def step_bytes(self, rows, context, *, verify=False, verify_rows=None):
        return 0


def _v_pool(limit=V_LIMIT):
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    return serial.SerialSlotPool(
        manager,
        max_hot=2,
        limit_bytes=limit,
        state_factory=PromptCacheState,
        baseline_bytes=V_WEIGHTS,
        reserve_bytes=V_ALLOWANCE,
        floor_bytes=V_FLOOR,
        reader=lambda: 0,
        workspace=_FixedWorkspace(),
    )


def test_vs_warm_budget_reserves_no_workspace():
    """V at 45 GB / max_hot 2: weights, one floor and the allowance come off the threshold, the step
    workspace does not (spec v0.3.6): 22 243 187 838 B, and the manager's warm cap follows it.
    """
    pool = _v_pool()
    assert (
        pool.warm_budget
        == V_LIMIT - V_WEIGHTS - V_FLOOR - V_ALLOWANCE
        == 22_243_187_838
    )
    assert pool.manager.memory_max_bytes == 22_243_187_838


def test_load_feasibility_still_counts_one_chunks_workspace():
    exact = V_WEIGHTS + V_FLOOR + V_ALLOWANCE + V_WORKSPACE
    _v_pool(exact).check_feasible()
    with pytest.raises(serial.APCSerialFeasibilityError, match="workspace"):
        _v_pool(exact - 1).check_feasible()


def test_a_prefills_workspace_is_still_charged_at_admission_without_the_budget_reserve():
    """With the warm budget no longer reserving the workspace, the admission must: a cold request at
    a threshold that fits floor + allowance but not the workspace drops warm entries (or refuses);
    it never leaves less than the workspace free."""
    workspace = 600_000
    holds = []
    for limit_extra in range(0, 1_400_000, 50_000):
        pool = _pool(10_000_000, max_hot=2)

        class _Ws(_FixedWorkspace):
            def load_bytes(self):
                return workspace

            def prefill_bytes(self, suffix, context, chunk=None):
                return workspace

        pool.workspace = _Ws()
        _turn(pool, A[:1800], REPLY["A"][:100])
        pool.manager.store_parked(
            B[:1500],
            apc._clone_prompt_cache_for_apc(_layers(1500), compact=True),
            extra_hash=H,
        )
        reader = pool.reader
        pool.limit_bytes = (
            reader() + pool.floor_bytes + pool.reserve_bytes + limit_extra
        )
        pool.manager._serial_limit_bytes = pool.limit_bytes
        pool.begin_request(None)
        try:
            _select(pool, C[:1800])
        except (apc.APCAdmissionError, apc.APCColdCapacityError):
            pool.end_request(False)
            pool.finish_request()
            continue
        holds.append(
            reader() + pool.floor_bytes + workspace + pool.reserve_bytes
            <= pool.limit_bytes
        )
        pool.end_request(False)
        pool.finish_request()
    assert holds and all(holds)


# ---------------------------------------------------------------------------
# (c) window ordinals and the count
# ---------------------------------------------------------------------------


class _Clock:
    def __init__(self, monkeypatch):
        self.now = 100.0
        monkeypatch.setattr(serial, "window_clock", lambda: self.now)
        monkeypatch.setattr(serial, "sync_streams", self.fence)

    def fence(self):
        self.now += 0.25
        return True


def test_each_window_carries_its_ordinal_and_the_report_the_count(monkeypatch):
    _Clock(monkeypatch)
    pool = _pool(10_000_000)
    windows = serial.MemoryWindows("ord")
    for kind in (
        "admission",
        "compact",
        "admission",
        "restore",
        "prefill",
        "decode",
        "retire",
    ):
        windows.begin(kind)
    windows.close()
    report = pool.request_report(windows)
    assert [w["ordinal"] for w in report["windows"]] == list(range(7))
    assert report["window_count"] == 7
    assert [w["kind"] for w in report["windows"]][:3] == [
        "admission",
        "compact",
        "admission",
    ]
    again = serial.MemoryWindows("two")
    again.begin("prefill")
    again.close()
    assert [w.as_dict()["ordinal"] for w in again.windows] == [
        0
    ]  # a new request starts at 0


def test_the_ordinal_and_count_reach_every_publication_surface(monkeypatch, capsys):
    from mlx_vlm.server.generation import ServerMetricsStore, _build_metrics_envelope

    _Clock(monkeypatch)
    pool = _pool(10_000_000)
    windows = serial.MemoryWindows("pub")
    windows.begin("admission")
    windows.begin("prefill")
    windows.close()
    report = pool.request_report(windows)
    serial.print_memory_line("pub", report)
    line = capsys.readouterr().err.strip()
    prefix = "SABLE_APC request=pub memory "
    assert line.startswith(prefix)
    printed = serial.json.loads(line[len(prefix) :])
    assert printed["window_count"] == 2 and [
        w["ordinal"] for w in printed["windows"]
    ] == [0, 1]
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
    latest = store.snapshot()["latest"]["apc_memory"]
    assert latest["window_count"] == 2 and [
        w["ordinal"] for w in latest["windows"]
    ] == [0, 1]
    store.record_apc_memory({"request_id": "pub", "apc_memory": report})
    (terminal,) = store.snapshot()["apc_memory_terminal"]
    assert terminal["apc_memory"]["window_count"] == 2
    assert [w["ordinal"] for w in terminal["apc_memory"]["windows"]] == [0, 1]


def test_a_conversion_record_carries_an_ordinal_of_zero():
    layers = [_layers(300)[0] for _ in range(2)]
    _, record = serial.measure_conversion("compact", layers, release=True)
    assert record["ordinal"] == 0


# ---------------------------------------------------------------------------
# (d) limits of the chat attribution
# ---------------------------------------------------------------------------


def test_a_new_chat_sharing_a_prefix_does_not_cost_the_sharing_chat_its_rewind_point():
    """FINDING F1 (delivery 8), fixed by follow-up 2: the strict-xfail marker is removed (delivery 9);
    on the fix-6 candidate this test failed (xfail), on the final candidate it passes.

    Chats C (older), then A; a new chat N starts with A's first 1100 tokens (a shared system prompt)
    and diverges.  N restores from A's interval interior at 1024.  A, more recently used than C, must
    not lose its prompt end while C's prompt end (less recently used) is still warm."""
    pool = _pool(900_000, max_hot=1)
    _turn(pool, C[:1800], REPLY["C"][:100])
    _turn(pool, A[:1800], REPLY["A"][:100])
    shared = A[:1100] + X[:700]
    pool.begin_request(None)
    _, n, reports = _select(pool, shared)
    assert reports == [
        ("apc", INTERVAL)
    ], reports  # N restored from A's interval interior
    assert _capture(pool, shared[: len(shared) - pool.manager.exact_cache_guard_tokens])
    with pool.manager.lock:
        stored = {e.token_ids for e in pool.manager._exact_cache.values()}
    losses = _losses(pool)
    pool.end_request(False)
    pool.finish_request()
    a_pe, c_pe = tuple(A[:PE]), tuple(
        C[:PE]
    )  # by tokens: N's own prompt end also starts with A's tokens
    assert not (a_pe not in stored and c_pe in stored), (
        sorted(map(len, stored)),
        losses,
    )
