"""M87 stage 1, fix round 6 (C464, C465): no step workspace in the warm
budget, window ordinals.

Item 1 (C464, warm drops by value for continuations; chat lineage of warm
entries) is retired: M87 stage 2 scope 4 replaces stage 1's classes (C464)
with one drop order, and scope 1 replaces interior checkpoints by rewind
points on the chat's record.  ``test_m87s2_records.py`` pins both.
Item 2: the warm budget no longer subtracts a prefill chunk's workspace; load
feasibility still does.
Item 3 (C465): every window carries its 0-based ordinal; the report the count.
"""

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    with mx.stream(mx.cpu):
        yield
    mx.set_cache_limit(before)


def _pool(*, budget):
    manager = apc.APCManager(num_blocks=2, block_size=16)
    pool = serial.SerialSlotPool(
        manager,
        max_hot=2,
        limit_bytes=1 << 40,
        state_factory=PromptCacheState,
        baseline_bytes=(1 << 40) - budget,
        reserve_bytes=0,
        reader=lambda: 0,
    )
    return pool, None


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
