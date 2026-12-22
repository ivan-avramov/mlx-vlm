"""M87 stage 1, fix round 4: R1 (unload / reset teardown), R2 (cancel through
decode admission and retire), R3 (infeasible capture / preservation, swap
credit), R4 (window labels, setup-failure report), R5 (failed fence).

Synthetic small fp16 caches on CPU drive ``SerialSlotPool`` with today's live
probe / rewind and a real ``APCManager`` warm store; R1 uses a worker thread
standing in for the GPU thread, R4's setup failure the tiny real CPU worker.
"""

import asyncio
import importlib
import threading
import time
from queue import Queue
from types import SimpleNamespace

import httpx
import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate import dispatch
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm
from mlx_vlm.models.cache import cache_nbytes

H = 11
FLOOR = 2048
BASE = list(range(100, 1000))
OTHER = list(range(3000, 3400))


@pytest.fixture(autouse=True)
def _restore_cache_limit():
    # begin_request lowers MLX's process-wide allocator-cache limit.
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
    pool.begin_request(None)
    pool.lease = serial.SerialLease(
        slot=serial.HotSlot(state), route="live", written=True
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
        probe=dispatch._probe_live_prefix,
        restore_live=dispatch._restore_live_prefix,
        **kw,
    )
    return restored, n, reports


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


def _warm(pool):
    with pool.manager.lock:
        return {len(e.token_ids): e.parked for e in pool.manager._exact_cache.values()}


# ---------------------------------------------------------------------------
# R1: the worker owns serial-pool teardown on unload and reset
# ---------------------------------------------------------------------------


def _blocked_worker(pool, release):
    """A ResponseGenerator whose GPU thread is busy (a long prefill) until
    ``release`` is set; its real ``_run`` teardown then runs on that thread."""
    from mlx_vlm.server import generation

    host = generation.ResponseGenerator.__new__(generation.ResponseGenerator)
    host.__dict__["serial_pool"] = pool
    host.apc_manager = pool.manager
    host.requests = Queue()
    host._stop = False
    host._admission_lock = threading.Lock()
    host._load_error = None
    host._requests_ready = True
    host._serial_prefix_state = None
    host._run_impl = lambda: release.wait(30)
    host._thread = threading.Thread(target=host._run, name="gpu-worker", daemon=True)
    host._thread.start()
    return host


def _unload_group(monkeypatch, cache):
    app_module = importlib.import_module("mlx_vlm.server.app")
    groups = {"text_generation": cache}
    registry = SimpleNamespace(
        for_kind=lambda kind: groups.get(kind),
        pop=lambda kind: groups.pop(kind, None),
    )
    monkeypatch.setattr(app_module, "_model_cache_registry", lambda: registry)
    monkeypatch.setattr(app_module.runtime, "apc_manager", cache["apc_manager"])
    monkeypatch.setattr(
        app_module.runtime, "response_generator", cache["response_generator"]
    )
    return app_module, app_module._unload_model_cache_group("text_generation")


def test_unload_whose_join_times_out_leaves_teardown_to_the_worker(
    monkeypatch, caplog, capfd
):
    """R1: the join outlasts the timeout while another chat is warm.  The HTTP
    thread clears nothing; unload reports that teardown is pending; the worker
    tears the pool down when it finishes, recording ``reset`` for the warm chat."""
    pool = _pool()
    pool.manager.store_parked(OTHER[:16], _compact(16), extra_hash=H)
    release = threading.Event()
    host = _blocked_worker(pool, release)
    app_module = importlib.import_module("mlx_vlm.server.app")
    monkeypatch.setattr(app_module, "_UNLOAD_JOIN_TIMEOUT_S", 0.1, raising=False)
    monkeypatch.setattr(app_module, "_SERIAL_TEARDOWN_WAIT_S", 0.1, raising=False)
    cache = {
        "model_path": "m",
        "adapter_path": None,
        "apc_manager": pool.manager,
        "response_generator": host,
    }
    try:
        with caplog.at_level("ERROR"):
            _, unloaded = _unload_group(monkeypatch, cache)
        assert unloaded
        # Nothing was cleared off the GPU thread while the worker is busy.
        assert _warm(pool) == {16: True}
        assert pool.log == []
        assert "teardown pending" in caplog.text
        assert "teardown=pending" in capfd.readouterr().err
        assert app_module.runtime.apc_manager is None
    finally:
        release.set()
        host._thread.join(10)
    assert not host._thread.is_alive()
    # The worker cleared every entry, each with a recorded reason, and published it.
    assert _warm(pool) == {}
    assert _losses(pool) == [(16, "reset")]
    assert host.serial_teardown == {
        "status": "cleared",
        "losses": [{"chat_boundary": 16, "reason": "reset"}],
    }
    err = capfd.readouterr().err
    assert "SABLE_APC reset=teardown" in err and '"reason":"reset"' in err


def test_unload_waits_for_the_worker_teardown(monkeypatch, capfd):
    """R1: when the worker finishes within the teardown wait, unload completes
    after the worker tore down; the warm chat carries ``reset``."""
    pool = _pool()
    pool.manager.store_parked(OTHER[:16], _compact(16), extra_hash=H)
    release = threading.Event()
    host = _blocked_worker(pool, release)
    app_module = importlib.import_module("mlx_vlm.server.app")
    monkeypatch.setattr(app_module, "_UNLOAD_JOIN_TIMEOUT_S", 0.05, raising=False)
    monkeypatch.setattr(app_module, "_SERIAL_TEARDOWN_WAIT_S", 10.0, raising=False)
    threading.Timer(0.3, release.set).start()
    real_clear, off_thread = pool.manager.clear, []

    def clear():
        if threading.current_thread() is not host._thread:
            off_thread.append(threading.current_thread().name)
        real_clear()

    pool.manager.clear = clear
    cache = {"apc_manager": pool.manager, "response_generator": host}
    try:
        _, unloaded = _unload_group(monkeypatch, cache)
    finally:
        release.set()
        host._thread.join(10)
    assert unloaded and not host._thread.is_alive()
    assert off_thread == []  # no clear of the pool's store off the GPU thread
    assert _warm(pool) == {}
    assert _losses(pool) == [(16, "reset")]
    assert "teardown=pending" not in capfd.readouterr().err


def _queue_worker(pool):
    from mlx_vlm.server import generation

    host = generation.ResponseGenerator.__new__(generation.ResponseGenerator)
    host.__dict__["serial_pool"] = pool
    host.requests = Queue()
    host._stop = False
    host._admission_lock = threading.Lock()
    host._load_error = None

    def worker():
        item = host.requests.get()
        if item is not None:  # None: the stop sentinel
            item.run(host)

    host._thread = threading.Thread(target=worker, name="gpu-worker")
    host._thread.start()
    return host


def test_reset_returns_the_worker_result_and_its_losses():
    """R1: a reset run by the worker returns its losses (recorded ``reset``)."""
    pool = _pool()
    a = _park(pool, _state(BASE[:32]))
    pool.manager.store_parked(OTHER[:16], _compact(16), extra_hash=H)
    host = _queue_worker(pool)
    result = host.reset_serial_pool(timeout=5)
    host._thread.join(5)
    assert result["status"] == "cleared"
    assert sorted(
        (loss["chat_boundary"], loss["reason"]) for loss in result["losses"]
    ) == [(16, "reset"), (32, "reset")]
    assert a.state.cache is None and _warm(pool) == {}


def test_reset_declined_by_a_stopping_worker_is_reported_as_declined():
    pool = _pool()
    pool.manager.store_parked(OTHER[:16], _compact(16), extra_hash=H)
    host = _queue_worker(pool)
    host._stop = True
    result = host.reset_serial_pool(timeout=5)
    host.requests.put(None)
    host._thread.join(5)
    assert result["status"] == "declined" and result["reason"]
    assert _warm(pool) == {16: True}  # nothing cleared


@pytest.mark.parametrize("status", ["cleared", "declined"])
def test_reset_endpoint_returns_the_worker_result(monkeypatch, status):
    """R1: the endpoint never says ``cleared`` when the worker declined."""
    app_module = importlib.import_module("mlx_vlm.server.app")
    pool = _pool()
    losses = [{"chat_boundary": 16, "reason": "reset"}]
    result = (
        {"status": "cleared", "losses": losses}
        if status == "cleared"
        else {"status": "declined", "reason": "worker_stopping"}
    )
    fake = SimpleNamespace(reset_serial_pool=lambda: result)
    monkeypatch.setattr(app_module.runtime, "apc_manager", pool.manager)
    monkeypatch.setattr(app_module.runtime, "response_generator", fake)
    pool.manager.clear = lambda: pytest.fail("cleared on the HTTP thread")

    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_module.app), base_url="http://t"
        ) as client:
            return await client.post("/v1/cache/reset")

    response = asyncio.run(send())
    body = response.json()
    if status == "cleared":
        assert response.status_code == 200
        assert body["status"] == "cleared" and body["losses"] == losses
    else:
        assert response.status_code != 200
        assert body["status"] == "declined" and body["reason"] == "worker_stopping"


# ---------------------------------------------------------------------------
# R2: the request's cancel check stays active through decode admission
# ---------------------------------------------------------------------------


def test_a_cancel_during_decode_admission_stops_the_next_compaction():
    """R2: routing returns; decode admission then needs room.  A cancel seen
    after its first compaction stops further compactions and drops."""
    resident = {"v": 0}
    limit = 1 << 30
    pool = _pool(max_hot=3, limit=limit, reader=lambda: resident["v"])
    _park(pool, _state(BASE[:64]))
    _park(pool, _state(OTHER[:64]))
    c = _park(pool, _state([7] * 8 + BASE[:56]))
    pool.manager.store_parked(OTHER[50:66], _compact(16), extra_hash=H)
    cancel = {"set": False}
    pool.begin_request(None)
    _, n, reports = _select(
        pool, [7] * 8 + BASE[:56] + [1, 2], cancelled=lambda: cancel["set"]
    )
    assert reports == [("live", 64)] and pool.lease.slot is c
    real = pool.compact_slot
    calls = []

    def compact_then_cancel(slot, **kw):
        calls.append(slot.boundary)
        ok = real(slot, **kw)
        cancel["set"] = True  # the client disconnects during this conversion
        return ok

    pool.compact_slot = compact_then_cancel
    # Decode needs room: a compaction's staging fits, the charge does not.
    resident["v"] = limit // 2 + 1
    assert not pool.admit_working_set(limit // 2)
    assert len(calls) == 1  # the conversion finished; nothing after it ran
    assert len(pool.slots) == 2 and c in pool.slots
    assert "evicted" not in [r for _, r in _losses(pool)]
    assert _warm(pool)[16] is True  # no warm drop after the cancel
    pool.end_request(False)


# ---------------------------------------------------------------------------
# R3: feasibility before eviction
# ---------------------------------------------------------------------------


def test_a_capture_larger_than_the_warm_budget_evicts_nothing():
    """R3: a capture that cannot fit even an empty warm store is skipped
    before any warm entry is drained."""
    small = cache_nbytes(_compact(16))
    probe = _pool()
    size = probe.manager.memory_plan.serial_snapshot_bytes(_layers(600), 600)
    assert size > 2 * small
    pool = _pool(limit=small + (size - small) // 2)
    assert small <= pool.warm_budget < size
    pool.manager.store_parked(OTHER[:16], _compact(16), extra_hash=H)
    skips = pool.manager.stats.memory_skips
    assert not pool.manager._store_serial_exact(
        tuple(BASE[:600]), _layers(600), extra_hash=H, root=False
    )
    assert _warm(pool) == {16: True}
    assert pool.log == []
    assert pool.manager.stats.memory_skips == skips + 1


def test_an_infeasible_preservation_copy_records_rewound_and_evicts_nothing():
    """R3 (scope 2): an edit below a hot chat's retained boundary whose
    preservation copy cannot fit evicts no other chat; the tail is ``rewound``."""
    probe = _pool()
    a_probe = _park(probe, _state(BASE[:64]))
    compact, stage, _ = probe._compact_plan(a_probe)
    need = probe.manager.memory_plan.serial_bytes(
        a_probe.state.cache, 40, FLOOR, 2, live=True
    )
    warm_small = cache_nbytes(_compact(8))
    limit = need + compact // 2
    assert need <= limit < compact + stage + need - warm_small
    pool = _pool(limit=limit)
    _park(pool, _state(BASE[:64]))
    pool.manager.store_parked(OTHER[:8], _compact(8), extra_hash=H)
    pool.begin_request(None)
    _, n, reports = _select(pool, BASE[:40] + [999, 998])
    assert reports == [("live", 40)]
    assert _warm(pool) == {8: True}
    assert _losses(pool) == [(64, "rewound")]
    pool.end_request(False)


def _swap_pool(**kw):
    """max_hot 1: B hot, A parked; the warm budget holds one compact chat, so
    B's compaction is admitted only on the credit of A moving out."""
    # 256 tokens: the plan's compact size equals the stored entry's bytes.
    # The floor estimate only lowers the warm budget: the limit leaves room
    # for A's expansion charge while the budget holds one compact chat.
    floor = cache_nbytes(_state(BASE[:256]).cache) + (1 << 20)
    one = cache_nbytes(_compact(256))
    pool = _pool(max_hot=1, limit=floor + one + one // 2, floor_bytes=floor, **kw)
    a = _park(pool, _state(BASE[:256]))
    assert pool._compact_plan(a)[0] == one
    assert pool.compact_slot(a, release=True)
    _park(pool, _state(OTHER[:256]))
    assert _warm(pool) == {256: True} and pool.hot_count() == 1
    assert pool._warm_bytes() <= pool.warm_budget < 2 * one
    return pool


def test_a_swap_cancelled_after_its_credited_compaction_stays_within_budget():
    """R3: B is compacted on A's credit, then the request is cancelled.  The
    warm store never ends the request above its budget; no chat is lost
    without a reason."""
    pool = _swap_pool()
    cancel = {"set": False}
    real = pool.compact_slot

    def compact_then_cancel(slot, **kw):
        ok = real(slot, **kw)
        cancel["set"] = True
        return ok

    pool.compact_slot = compact_then_cancel
    pool.begin_request(None)
    _select(pool, BASE[:256] + [1, 2], cancelled=lambda: cancel["set"])
    pool.end_request(False)
    assert pool._warm_bytes() <= pool.warm_budget
    held = pool.hot_count() + len(_warm(pool))
    lost = [r for _, r in _losses(pool)]
    assert held + len(lost) == 2 and set(lost) <= {"evicted"}


def test_a_swap_refused_after_its_credited_compaction_stays_within_budget():
    """R3: B is compacted on A's credit, then A's expansion is refused by the
    threshold: the warm store is settled back within its budget (``evicted``)."""
    pool = _swap_pool()
    real = pool.compact_slot
    state = {"compacted": False}

    def compact(slot, **kw):
        state["compacted"] = True
        return real(slot, **kw)

    pool.compact_slot = compact
    pool.manager.serial_headroom = lambda n, **kw: not state["compacted"]
    pool.begin_request(None)
    try:
        _select(pool, BASE[:256] + [1, 2])
    except Exception:
        pass  # the cold fallback may be refused too
    pool.end_request(False)
    assert state["compacted"]
    assert pool._warm_bytes() <= pool.warm_budget
    assert set(r for _, r in _losses(pool)) <= {"evicted"}


# ---------------------------------------------------------------------------
# R4: window labels resume; a setup failure publishes the report
# ---------------------------------------------------------------------------


def test_a_compaction_during_decode_admission_resumes_the_decode_window():
    resident = {"v": 0}
    limit = 1 << 30
    pool = _pool(max_hot=3, limit=limit, reader=lambda: resident["v"])
    _park(pool, _state(BASE[:64]))
    c = _park(pool, _state(OTHER[:64]))
    windows = serial.MemoryWindows("r4")
    pool.begin_request(windows)
    pool.lease = serial.SerialLease(slot=c, route="live", written=True)
    windows.begin("prefill")
    windows.begin("decode")
    real = pool.compact_slot

    def compact(slot, **kw):
        ok = real(slot, **kw)
        resident["v"] = 0  # the released floor made the room
        return ok

    pool.compact_slot = compact
    resident["v"] = limit // 2 + 1
    assert pool.admit_working_set(limit // 2)
    assert windows.current_kind == "decode"
    assert [w.kind for w in windows.windows] == ["prefill", "decode", "compact"]
    windows.close()
    pool.finish_request()


def test_a_failed_expansion_resumes_the_interrupted_window():
    pool = _pool(max_hot=2)
    a = _park(pool, _state(BASE[:64]))
    assert pool.compact_slot(a, release=True)
    windows = serial.MemoryWindows("r4b")
    pool.begin_request(windows)
    windows.begin("prefill")
    (candidate,) = pool.manager.probe_serial_exact(
        BASE[:66],
        extra_hash=H,
        max_prefix_tokens=65,
        capacity=FLOOR,
        chunk_size=1024,
    )
    serial.conversion_fault_hook = lambda kind, i: (_ for _ in ()).throw(
        MemoryError("injected")
    )
    assert pool._expand(candidate, BASE[:66], FLOOR, H) is None
    assert windows.current_kind == "prefill"
    windows.close()
    pool.finish_request()


def test_a_setup_failure_after_begin_request_publishes_the_report(monkeypatch, capfd):
    """R4 (GLM B): setup raises after the pool began the request; the request's
    report is published (terminal record ``failed`` + reason, stderr line) and
    the cache limit restored, by the same request-lifetime cleanup."""
    from mlx_vlm.server import generation as gen
    from mlx_vlm.server.generation import GenerationArguments, ServerMetricsStore
    from mlx_vlm.tests.test_native_retention_capacity import (
        tiny_model,
        tokenizer,
        worker,
    )

    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    store = ServerMetricsStore()
    monkeypatch.setattr(gen.runtime, "metrics", store, raising=False)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        mx.set_cache_limit(10 << 30)
        before = serial.cache_limit_in_force()
        patch.setattr(
            gen,
            "_inline_draft_kwargs",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("setup")),
        )
        args = GenerationArguments(
            max_tokens=3,
            temperature=0,
            tenant_id="oracle-owner",
            enable_thinking=False,
            thinking_start_token="<think>",
            thinking_end_token="</think>",
        )
        _, result = host.generate(
            "Invoice. " + " ".join(f"word{i}" for i in range(10, 40)),
            prompt_cache_state=PromptCacheState(),
            args=args,
        )
        try:
            list(result)
        except Exception:
            pass
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if store.snapshot().get("apc_memory_terminal"):
                break
            time.sleep(0.05)
        while time.monotonic() < deadline and serial.cache_limit_in_force() != before:
            time.sleep(0.05)
        assert serial.cache_limit_in_force() == before
    (record,) = store.snapshot()["apc_memory_terminal"]
    assert (record["outcome"], record["reason"]) == ("failed", "RuntimeError")
    windows = record["apc_memory"]["windows"]
    assert [w["kind"] for w in windows] == ["admission"]
    assert windows[-1]["outcome"] == "failed"
    assert " memory {" in capfd.readouterr().err


# ---------------------------------------------------------------------------
# R5: a failed fence is not a valid bound and fails the conversion
# ---------------------------------------------------------------------------


def test_a_window_whose_fence_failed_has_no_bound_and_is_not_done(monkeypatch):
    windows = serial.MemoryWindows("r5")
    windows.begin("compact")
    monkeypatch.setattr(serial, "sync_streams", lambda: False)
    windows.close()
    (record,) = windows.windows
    data = record.as_dict()
    assert data["fence_failed"] is True
    assert data["resident_bound"] is None
    assert data["outcome"] == "failed" and data["reason"] == "fence_failed"


def test_a_healthy_window_keeps_its_bound_and_outcome():
    windows = serial.MemoryWindows("r5ok")
    windows.begin("compact")
    windows.close()
    data = windows.windows[0].as_dict()
    assert data["resident_bound"] is not None and data["outcome"] == "done"


def test_a_conversion_whose_layer_fence_failed_is_a_failed_conversion(monkeypatch):
    """R5: the conversion loop does not ignore a failed fence: the compaction
    is failed and the chat dropped ``conversion_failed`` (scope 4)."""
    pool = _pool()
    a = _park(pool, _state(BASE[:64]))
    monkeypatch.setattr(serial, "sync_streams", lambda: False)
    assert pool.compact_slot(a, release=True) is False
    assert a not in pool.slots and _warm(pool) == {}
    assert _losses(pool) == [(64, "conversion_failed")]


def test_convert_layers_raises_on_a_failed_fence():
    layers = _layers(16)
    with pytest.raises(serial.ConversionError):
        serial.convert_layers(
            layers,
            lambda layer, targets: layer,
            release=False,
            sync=lambda: False,
        )
