"""M87 stage 1, scope 7: phase memory windows and the process high-water.

Includes assumption A2a's known-value test on the installed MLX: a reset sets
the peak to zero and the allocator raises it to the absolute active bytes.
"""

import json

import mlx.core as mx
import pytest

from mlx_vlm import apc_serial as serial
from mlx_vlm.server.generation import GenerationMetrics, _build_metrics_envelope

MIB = 1 << 20


def _alloc(nbytes):
    a = mx.zeros((nbytes // 4,), dtype=mx.float32)
    mx.eval(a)
    return a


def test_a2a_reset_peak_known_values():
    """allocate a known amount, reset, allocate, free, read."""
    mx.synchronize()
    mx.clear_cache()
    first = _alloc(64 * MIB)
    mx.synchronize()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    assert mx.get_peak_memory() == 0  # the reset sets the counter to zero
    second = _alloc(32 * MIB)
    mx.synchronize()
    raised = mx.get_peak_memory()
    # The allocator raises the peak to the ABSOLUTE active bytes, not a delta.
    assert raised >= base + 32 * MIB
    assert raised >= mx.get_active_memory()
    del second
    mx.synchronize()
    # Freed backing may stay in the allocator cache; the peak does not fall.
    assert mx.get_peak_memory() == raised
    assert mx.get_active_memory() <= raised - 32 * MIB + MIB
    assert mx.get_cache_memory() >= 0
    del first
    mx.clear_cache()


def test_windows_are_contiguous_and_complete():
    windows = serial.MemoryWindows("r1")
    kinds = ["admission", "compact", "admission", "restore", "prefill", "decode"]
    kinds += ["retire"]
    held = []
    for kind in kinds:
        windows.begin(kind)
        held.append(_alloc(MIB))
    windows.mark("cancelled")
    windows.close()
    windows.close()  # idempotent
    records = [w.as_dict() for w in windows.windows]
    assert [r["kind"] for r in records] == kinds
    for before, after in zip(records, records[1:]):
        # One synchronised edge closes a window and opens the next.
        assert after["start_active"] == before["end_active"]
        assert after["start_cache"] == before["end_cache"]
    for record in records:
        assert set(record) == {
            "kind",
            "start_active",
            "start_cache",
            "end_active",
            "end_cache",
            "peak",
            "largest_released",
            "largest_allocated",
            "outcome",
            "reason",
            "cache_limit",
            "resident_bound",
            "fence_failed",
            "elapsed_s",  # C462 follow-up (L25)
            "ordinal",  # C465
        }
        assert type(record["elapsed_s"]) is float and record["elapsed_s"] >= 0.0
        assert record["peak"] >= max(record["start_active"], record["end_active"])
        assert record["resident_bound"] >= max(
            record["start_active"] + record["start_cache"],
            record["end_active"] + record["end_cache"],
            record["peak"] + record["cache_limit"],
        )
        assert all(
            type(record[k]) is int
            for k in ("start_active", "start_cache", "end_active", "end_cache", "peak")
        )
    assert records[-1]["outcome"] == "cancelled"
    with pytest.raises(ValueError):
        windows.begin("bogus")
    with pytest.raises(ValueError):
        windows.record_loss(3, "bogus")
    del held


def test_window_peak_sees_a_transient_inside_the_window():
    windows = serial.MemoryWindows("r2")
    windows.begin("prefill")
    transient = _alloc(48 * MIB)
    del transient
    windows.close()
    (record,) = windows.windows
    assert record.peak >= record.end_active + 48 * MIB - MIB


def test_process_high_water_is_monotone_across_window_resets():
    mx.synchronize()
    mx.clear_cache()
    # A large non-serial allocation (no window open).
    big = _alloc(256 * MIB)
    mx.synchronize()
    del big
    mx.clear_cache()
    # A smaller serial request: its windows reset the raw peak, folding first.
    windows = serial.MemoryWindows("r3")
    windows.begin("admission")
    small = _alloc(8 * MIB)
    windows.begin("prefill")
    windows.close()
    del small
    after_serial = serial.process_peak_memory()
    assert after_serial >= 256 * MIB  # the peak in no window is still counted
    # A following non-serial response reads the same high-water.
    assert serial.process_peak_memory() >= after_serial
    assert serial.process_peak_memory_gb() * 1e9 >= after_serial - 1
    # Monotone even after a raw reset elsewhere is folded.
    serial.reset_window_peak()
    assert serial.process_peak_memory() >= after_serial


def test_every_peak_readout_uses_the_accumulator():
    import inspect

    from mlx_vlm.generate import ar, audio, diffusion, dispatch
    from mlx_vlm.server import generation

    for module in (dispatch, ar, audio, diffusion, generation):
        source = inspect.getsource(module)
        assert "get_peak_memory()" not in source, module.__name__


def test_envelope_carries_the_apc_memory_block():
    report = {
        "windows": [],
        "hot_count": 1,
        "hot_bytes": 10,
        "warm_parked_bytes": 2,
        "warm_interior_bytes": 3,
        "duplicate_bytes": 0,
        "limit_bytes": 100,
        "losses": [{"chat_boundary": 5, "reason": "evicted"}],
    }
    metrics = GenerationMetrics()
    metrics.record_result(type("R", (), {"apc_memory": report, "peak_memory": 1.0})())
    assert metrics.apc_memory == report
    common = dict(
        endpoint="/v1/chat/completions",
        model="m",
        stream=False,
        backend="cached_session",
        prompt_tokens=1,
        completion_tokens=1,
        generated_tokens=1,
        request_elapsed_s=1.0,
        request_started_s=0.0,
    )
    assert _build_metrics_envelope(**common, apc_memory=report)["apc_memory"] == report
    assert "apc_memory" not in _build_metrics_envelope(**common)


def _pool_for_windows(reserve):
    from mlx_vlm import apc
    from mlx_vlm.generate.common import PromptCacheState

    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    return serial.SerialSlotPool(
        manager,
        max_hot=2,
        limit_bytes=1 << 40,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reserve_bytes=reserve,
        reader=lambda: 0,
    )


def test_a_window_resident_bound_covers_interior_totals():
    """Sol 5: per window, an upper bound of active + allocator cache valid
    inside the window (not edge samples alone): an interior allocate / free /
    allocate sequence that leaves the edges low stays under the bound."""
    pool = _pool_for_windows(reserve=8 * MIB)
    before = serial.cache_limit_in_force()
    windows = serial.MemoryWindows("bound")
    pool.begin_request(windows)
    try:
        # The pool holds the allocator-cache limit at its reserve.
        assert serial.cache_limit_in_force() == min(before, 8 * MIB)
        mx.synchronize()
        mx.clear_cache()
        windows.begin("prefill")
        totals = []

        def sample():
            mx.synchronize()
            totals.append(mx.get_active_memory() + mx.get_cache_memory())

        a = _alloc(64 * MIB)
        sample()
        del a
        sample()
        b = [_alloc(3 * MIB) for _ in range(4)]  # different sizes: fresh memory
        sample()
        del b
        sample()
        c = _alloc(16 * MIB)
        sample()
        del c
        windows.finish("done")
    finally:
        pool.finish_request()
    assert serial.cache_limit_in_force() == before  # restored at the request end
    (record,) = [w.as_dict() for w in windows.windows]
    assert record["cache_limit"] == min(before, 8 * MIB)
    assert max(totals) <= record["resident_bound"]
    # The edges alone would miss the interior total.
    assert max(totals) > record["end_active"] + record["end_cache"]


def test_outcomes_are_validated_and_finish_keeps_an_earlier_mark():
    windows = serial.MemoryWindows("o")
    windows.begin("decode")
    with pytest.raises(ValueError):
        windows.mark("bogus")
    windows.mark("refused", "APCAdmissionError")
    windows.finish("failed", "RuntimeError")  # the first actual outcome stands
    (record,) = windows.windows
    assert (record.outcome, record.reason) == ("refused", "APCAdmissionError")
    windows = serial.MemoryWindows("o2")
    windows.begin("prefill")
    windows.finish("cancelled")
    assert windows.windows[0].outcome == "cancelled"


def test_a_failed_stream_fence_is_recorded_not_swallowed(monkeypatch, caplog):
    """Sol 5: a raising fence marks the window, counts and logs."""
    windows = serial.MemoryWindows("f")
    windows.begin("admission")
    real = mx.synchronize
    calls = {"n": 0}

    def failing(*args):
        calls["n"] += 1
        if args:  # the generation stream's fence
            raise RuntimeError("fence lost")
        return real()

    before = serial.fence_failures()
    monkeypatch.setattr(mx, "synchronize", failing)
    with caplog.at_level("WARNING", logger="mlx_vlm.apc"):
        windows.begin("prefill")
    monkeypatch.setattr(mx, "synchronize", real)
    windows.close()
    first, second = windows.windows
    assert first.fence_failed and second.fence_failed  # the shared edge
    assert first.as_dict()["fence_failed"] is True
    assert serial.fence_failures() == before + 1
    assert "fence failed" in caplog.text and "fence lost" in caplog.text
    assert serial.sync_streams() is True  # a healthy fence reports success


def test_terminal_reports_are_published_in_metrics():
    from mlx_vlm.server.generation import ServerMetricsStore

    store = ServerMetricsStore()
    assert "apc_memory_terminal" not in store.snapshot()
    store.record_apc_memory({"request_id": "r", "outcome": "cancelled"})
    assert store.snapshot()["apc_memory_terminal"] == [
        {"request_id": "r", "outcome": "cancelled"}
    ]


def test_memory_line_is_one_json_stderr_line(capsys):
    serial.print_memory_line("abc", {"hot_count": 1, "losses": []})
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1
    prefix = "SABLE_APC request=abc memory "
    assert err[0].startswith(prefix)
    assert json.loads(err[0][len(prefix) :]) == {"hot_count": 1, "losses": []}
