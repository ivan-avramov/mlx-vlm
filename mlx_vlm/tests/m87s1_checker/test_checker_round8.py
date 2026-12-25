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

M87 stage 2: (a) and (d) are retired -- scope 4 replaces stage 1's classes (C464) and scope 1 its
interior checkpoints (a capture is a rewind point on the chat's record); ``test_m87s2_records.py``
pins the new routing and drop order.  (b) and (c) stand, driven through the record pool.
"""

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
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
        return WEIGHTS + sum(r.nbytes() for r in self.pool.records)


def _pool(budget, max_hot=2):
    """A pool whose warm budget is ``budget`` bytes and whose threshold never binds otherwise."""
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    reader = _Bytes()
    floor = lm.cache_nbytes(_state(A[:16]).cache)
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
    )
    return restored, n, reports


def _capture(pool, prefix):
    """M87 s2: a capture is a rewind point on the leased record (scope 1)."""
    return pool.capture(len(prefix), _layers(len(prefix)), "interval")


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


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


# (a) retired (M87 s2): test_two_full_chats_each_return_from_their_own_prompt_end,
# test_an_agentic_chat_rewinds_every_tool_turn_and_the_warm_chat_still_returns,
# test_a_canonical_continuation_restores_the_parked_entry,
# test_a_fresh_chats_interval_capture_does_not_take_another_chats_prompt_end,
# test_the_managers_idle_eviction_takes_an_interval_interior_before_a_prompt_end,
# test_the_manager_capture_victim_loop_takes_an_interval_interior_before_a_prompt_end
# -- scope 4, "This replaces stage 1's classes (C464)", and scope 1, "Every capture becomes a
# rewind point ... instead of a checkpoint with its own KV".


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
        parked = serial.ChatRecord(
            _state(B[:1500]), extra_hash=H, last_used=pool._next_tick()
        )
        pool.records.append(parked)  # another chat's parked record (M87 s2)
        assert pool._compacted(parked, release=True)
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


# (d) retired (M87 s2): test_a_new_chat_sharing_a_prefix_does_not_cost_the_sharing_chat_its_rewind_point
# -- scope 2: a request from another chat's record copies its prefix and leaves the source as it
# was; scope 4 replaces the chat attribution of C464.
