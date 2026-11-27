"""CPU-only fork acceptance. Run real selected methods with NumPy-backed storage."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


def source_root():
    if value := os.environ.get("SABLE_WORKER_SOURCE"):
        return Path(value)
    return next(
        p
        for p in Path(__file__).resolve().parents
        if (p / "mlx_vlm/server/generation.py").is_file()
    )


WORKER = source_root()
PKG = WORKER / "mlx_vlm"
CACHE = PKG / "models/cache.py"
GEN = PKG / "server/generation.py"
APC = PKG / "apc.py"


def selected(path, names, scope=None):
    tree = ast.parse(path.read_text())
    parent = (
        next(n for n in tree.body if getattr(n, "name", None) == scope)
        if scope
        else tree
    )
    nodes = [n for n in parent.body if getattr(n, "name", None) in names]
    assert len(nodes) == len(
        names
    ), f"Required CPU seams missing in {path.name}: {set(names) - {n.name for n in nodes}}"
    return nodes


def bind(module, nodes, path):
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias("annotations")], level=0
    )
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), module.__dict__)


@pytest.fixture
def modules(monkeypatch):
    # Original module imports resolve only within this synthetic package.
    # No MLX module is imported or queried anywhere in the harness.
    monkeypatch.setitem(sys.modules, "mlx", None)
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    mx = SimpleNamespace(
        zeros=np.zeros,
        concatenate=np.concatenate,
        take=np.take,
        arange=np.arange,
        eval=lambda *args: None,
    )

    def new(name):
        full = "sable_cpu" + ("." + name if name else "")
        result = ModuleType(full)
        result.__package__ = full.rpartition(".")[0]
        result.__path__ = []
        result.mx = mx
        monkeypatch.setitem(sys.modules, full, result)
        if name:
            parent, _, leaf = full.rpartition(".")
            setattr(sys.modules[parent], leaf, result)
        return result

    new("")
    new("models")
    cache = new("models.cache")
    bind(
        cache,
        selected(CACHE, ["_BaseCache", "KVCache", "PreallocKVCache", "cache_nbytes"]),
        CACHE,
    )
    adapters = new("apc_adapters")
    bind(
        adapters,
        selected(PKG / "apc_adapters.py", ["clone_cache_entry"]),
        PKG / "apc_adapters.py",
    )
    apc = new("apc")
    apc._cache_nbytes = cache.cache_nbytes
    apc.np, apc.dataclass, apc.hashlib, apc.os = np, dataclass, hashlib, os
    apc.apc_trace = lambda *_a, **_kw: None
    bind(
        apc,
        selected(
            APC,
            [
                "_sequence_hash",
                "_clone_cache_entry_for_apc",
                "_clone_prompt_cache_for_apc",
                "_checkpoint_match_len",
                "_dense_checkpoint_trimmable",
                "_kv_prealloc_floor",
                "APCExactCacheEntry",
            ],
        ),
        APC,
    )
    bind(
        apc,
        selected(
            APC,
            ["_put_exact_locked", "store_exact_cache", "lookup_exact_cache"],
            "APCManager",
        ),
        APC,
    )
    new("server")
    gen = new("server.generation")
    calls = []
    new("generate").stream_generate = lambda **kw: (calls.append(kw), iter(()))[1]
    gen.os, gen.sys, gen.time, gen.Event, gen.Thread = os, sys, time, Event, Thread
    gen.runtime = SimpleNamespace(distributed_worker=None)
    gen.Lock, gen.QueueEmpty = Lock, Empty
    gen.GenerationContext, gen.BACKEND_CACHED_SESSION = (
        SimpleNamespace,
        "cached_session",
    )
    gen.get_prefill_step_size, gen.get_kv_prealloc_tokens = lambda: 32, lambda: None
    gen.CACHED_PATH_HEARTBEAT_INTERVAL_SECS = 60
    bind(
        gen, selected(GEN, ["_inline_draft_kwargs", "_TokenIterator", "KeepAlive"]), GEN
    )
    bind(
        gen,
        selected(
            GEN,
            [
                "_effective_prefill_step_size",
                "_process_cached_request",
                "_process_serial_request",
                "_request_log_id",
                "_serial_before_user_configured",
                "_serial_text_apc",
                "serial_prefix_policy",
            ],
            "ResponseGenerator",
        ),
        GEN,
    )
    return SimpleNamespace(cache=cache, apc=apc, gen=gen, calls=calls)


@pytest.fixture
def route(monkeypatch, modules):
    monkeypatch.setenv("MLX_VLM_SERIAL_TEXT_APC", "1")
    monkeypatch.setenv("APC_DEFAULT_TENANT", "synthetic-owner")
    args = SimpleNamespace(
        tenant_id="synthetic-owner",
        to_generate_kwargs=lambda: {},
        serial_request_local=False,
        cache_prefix=None,
        temperature=0,
        seed=None,
    )
    args.to_generate_kwargs = lambda: {"apc_tenant": args.tenant_id}
    manager = SimpleNamespace(disk=None)
    host = SimpleNamespace(
        apc_mode="exact",
        kv_bits=None,
        kv_quant_scheme="turboquant",
        quantized_kv_start=0,
        apc_manager=manager,
        model=object(),
        processor=object(),
        vision_cache=None,
        _serial_prefix_state=None,
        _log_prefill_started=lambda *a, **kw: None,
    )
    for name in (
        "_effective_prefill_step_size",
        "_process_cached_request",
        "_request_log_id",
        "_serial_before_user_configured",
        "_serial_text_apc",
        "serial_prefix_policy",
    ):
        setattr(host, name, getattr(modules.gen, name).__get__(host))
    request = SimpleNamespace(
        args=args,
        images=[],
        videos=[],
        audio=[],
        raw_inputs={"input_ids": [1, 2]},
        request_id="test",
        prompt="x",
        prompt_tokens=2,
        serial_cancel=Event(),
        session_retention=None,
        is_asymmetric_rendering=None,
        rqueue=Queue(),
    )
    return host, request


def test_serial_handler_passes_opt_in_to_generation_and_preserves_default(
    modules, route, monkeypatch
):
    host, req = route
    live = object()
    host._serial_prefix_state = live
    for toggle in (None, "0", "1"):
        if toggle is None:
            monkeypatch.delenv("MLX_VLM_SERIAL_TEXT_APC", raising=False)
        else:
            monkeypatch.setenv("MLX_VLM_SERIAL_TEXT_APC", toggle)
        if toggle == "1":
            host.serial_before_user = host._serial_before_user_configured()
            modules.gen._process_serial_request(host, req)
            sent = modules.calls[-1]
            assert sent["apc_manager"] is host.apc_manager
            assert sent["prompt_cache_state"] is live
            assert sent["_serial_apc"] is True
            assert isinstance(req.rqueue.get_nowait(), modules.gen.KeepAlive)
            assert req.rqueue.get_nowait() is None
        else:
            assert host._serial_text_apc(req) is None
            q = Queue()
            host._process_cached_request(q, "x", [], req.args, 2, live)
            sent = modules.calls[-1]
            assert sent["prompt_cache_state"] is live
            assert "apc_manager" not in sent
            assert "_serial_apc" not in sent
            assert q.get_nowait().prompt_tokens == 2
            assert q.get_nowait() is None


@pytest.mark.parametrize(
    "case",
    [
        "no_manager",
        "disk",
        "foreign",
        "missing",
        "blank",
        "no_default",
        "block_mode",
        "unsupported_quantization",
        "request_local",
        "images",
        "audio",
        "videos",
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "input_features",
        "input_values",
        "inputs_embeds",
        "position_ids",
        "rope_deltas",
        "mm_token_type_ids",
    ],
)
def test_untrusted_or_nontext_request_is_excluded(route, monkeypatch, case):
    host, req = route
    if case == "no_manager":
        host.apc_manager = None
    elif case == "disk":
        host.apc_manager.disk = object()
    elif case == "foreign":
        req.args.tenant_id = "other-synthetic-owner"
    elif case == "missing":
        req.args.tenant_id = None
    elif case == "blank":
        req.args.tenant_id = ""
    elif case == "no_default":
        monkeypatch.delenv("APC_DEFAULT_TENANT")
    elif case == "block_mode":
        host.apc_mode = "block"
    elif case == "unsupported_quantization":
        host.kv_bits = 8
    elif case == "request_local":
        req.args.serial_request_local = True
    elif case in ("images", "audio", "videos"):
        setattr(req, case, ["synthetic-media"])
    else:
        req.raw_inputs[case] = np.zeros((1,), dtype=np.float16)
    assert host._serial_text_apc(req) is None


def test_zero_start_tq4_has_the_same_tenant_boundary(route):
    host, req = route
    host.kv_bits = 4
    assert host._serial_text_apc(req) is host.apc_manager
    host.quantized_kv_start = 1
    assert host._serial_text_apc(req) is None


def test_real_store_lookup_charge_logical_bytes_and_restore_detached_floor(
    modules, monkeypatch
):
    cache_class = modules.cache.PreallocKVCache
    live = cache_class(prealloc_tokens=512)
    data = np.arange(12, dtype=np.float16).reshape((1, 1, 4, 3))
    live.update_and_fetch(data, data + 8)
    baseline = data.copy()
    compact = 2 * data.nbytes
    assert live.nbytes > 100 * compact
    calls = []

    def room(size=0, *, retain_bytes=0):
        calls.append((size, retain_bytes))
        return retain_bytes <= compact

    manager = SimpleNamespace(
        disk=None,
        exact_cache_min_tokens=1,
        _exact_cache_max=2,
        memory_max_bytes=compact,
        memory_plan=SimpleNamespace(
            observe_cache=lambda *a, **kw: 0, restore_bytes=lambda *a: 1
        ),
        _make_room=room,
        _exact_cache=OrderedDict(),
        _exact_leases=set(),
        lock=Lock(),
        block_size=2,
        stats=SimpleNamespace(
            exact_stores=0, exact_hits=0, hits=0, matched_tokens=0, memory_skips=0
        ),
    )
    manager._put_exact_locked = modules.apc._put_exact_locked.__get__(manager)
    tokens = [4, 5, 6, 7]
    assert modules.apc.store_exact_cache(manager, tokens, [live], extra_hash=42)
    assert (compact, compact) in calls
    saved = next(iter(manager._exact_cache.values())).prompt_cache[0]
    assert (
        saved.nbytes == compact
        and saved.prealloc_tokens == 512
        and saved._needs_refloor
    )
    for arr in live.state:
        arr[:] = -1
    np.testing.assert_array_equal(saved.state[0], baseline)
    np.testing.assert_array_equal(saved.state[1], baseline + 8)
    assert modules.apc.lookup_exact_cache(manager, tokens + [8], extra_hash=43) == (
        None,
        0,
    )
    monkeypatch.setenv("KV_PREALLOC_TOKENS", "512")
    first, length = modules.apc.lookup_exact_cache(manager, tokens + [8], extra_hash=42)
    assert length == len(tokens)
    a = first[0]
    assert a.prealloc_tokens == 512 and a._needs_refloor is False
    assert a.keys.shape[2] == 512 and a.offset == len(tokens)
    a.state[0][:] = -9
    a.update_and_fetch(data[:, :, :1], data[:, :, :1] + 8)
    b = modules.apc.lookup_exact_cache(manager, tokens + [9], extra_hash=42)[0][0]
    assert b.offset == len(tokens)
    np.testing.assert_array_equal(b.state[0], baseline)
    np.testing.assert_array_equal(b.state[1], baseline + 8)
    np.testing.assert_array_equal(saved.state[0], baseline)
    # Direct from_state must also initialize the fields used by update_and_fetch.
    standalone = cache_class.from_state((data.copy(), data.copy()), "")
    assert standalone.prealloc_tokens == 0 and standalone._needs_refloor is False
    standalone.update_and_fetch(data[:, :, :1], data[:, :, :1])
    assert standalone.offset == 5


def test_server_resolves_headerless_requests_into_configured_single_tenant(
    modules, route, monkeypatch
):
    app_source = PKG / "server/app.py"
    bind(modules.gen, selected(app_source, ["_read_tenant_id"]), app_source)
    host, request = route
    headerless = SimpleNamespace(headers={})
    request.args.tenant_id = modules.gen._read_tenant_id(headerless)
    assert request.args.tenant_id == "synthetic-owner"
    assert modules.gen._serial_text_apc(host, request) is host.apc_manager
    explicit = SimpleNamespace(headers={"x-apc-tenant": "another-owner"})
    request.args.tenant_id = modules.gen._read_tenant_id(explicit)
    assert modules.gen._serial_text_apc(host, request) is None
    monkeypatch.delenv("APC_DEFAULT_TENANT")
    request.args.tenant_id = modules.gen._read_tenant_id(headerless)
    assert request.args.tenant_id is None
    assert modules.gen._serial_text_apc(host, request) is None


@pytest.mark.parametrize(
    "boundary,serial,mode,quantized,disk,budget,interval,expected",
    [
        ("1", "1", "exact", False, None, 2, 2048, True),
        ("0", "1", "exact", False, None, 2, 2048, False),
        ("1", "0", "exact", False, None, 2, 2048, False),
        ("1", "1", "block", False, None, 2, 2048, False),
        ("1", "1", "exact", True, None, 2, 2048, True),
        ("1", "1", "exact", False, object(), 2, 2048, False),
        ("1", "1", "exact", False, None, 1, 2048, False),
        ("1", "1", "exact", False, None, 2, 0, False),
    ],
)
def test_reported_before_user_policy(
    modules,
    route,
    monkeypatch,
    boundary,
    serial,
    mode,
    quantized,
    disk,
    budget,
    interval,
    expected,
):
    host, _ = route
    host.apc_mode = mode
    host.kv_bits = 4 if quantized else None
    host.apc_manager.disk = disk
    host.apc_manager._exact_cache_max = budget
    host.apc_manager.checkpoint_interval_tokens = interval
    monkeypatch.setenv("MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER", boundary)
    monkeypatch.setenv("MLX_VLM_SERIAL_TEXT_APC", serial)
    assert host._serial_before_user_configured() is expected


def serial_iterator(gen, output, cancellation, worker_alive=lambda: True):
    return gen._TokenIterator(
        output,
        1,
        lambda uid: cancellation.set(),
        0.025,
        serial_cancel=cancellation,
        worker_alive=worker_alive,
    )


def test_serial_queue_delay_does_not_consume_the_token_deadline(modules):
    q, cancellation, entered = Queue(), Event(), Event()
    iterator = serial_iterator(modules.gen, q, cancellation)

    def receive():
        entered.set()
        return next(iterator)

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(receive)
        assert entered.wait(1)
        time.sleep(0.06)
        assert not result.done()
        assert not cancellation.is_set()
        q.put(modules.gen.KeepAlive())
        token = SimpleNamespace(finish_reason="stop", text="decoded")
        q.put(token)
        assert result.result(timeout=1) is token


def test_serial_dequeue_arms_next_token_timeout(modules):
    q, cancellation = Queue(), Event()
    iterator = serial_iterator(modules.gen, q, cancellation)
    q.put(modules.gen.KeepAlive())
    with pytest.raises(RuntimeError, match="Timed out waiting"):
        next(iterator)
    assert cancellation.is_set()


@pytest.mark.parametrize("running", (False, True), ids=("queued", "running"))
def test_serial_close_releases_the_stream_consumer(modules, running):
    q, cancellation = Queue(), Event()
    iterator = serial_iterator(modules.gen, q, cancellation)
    if running:
        q.put(modules.gen.KeepAlive())
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(list, iterator)
        iterator.close()
        assert cancellation.is_set()
        assert result.result(timeout=1) == []


def test_serial_queue_observes_worker_failure(modules):
    cancellation = Event()
    iterator = serial_iterator(
        modules.gen, Queue(), cancellation, worker_alive=lambda: False
    )
    with pytest.raises(RuntimeError, match="generation worker stopped"):
        next(iterator)


def test_nonstream_disconnect_cancels_the_serial_consumer(modules):
    class HTTPException(Exception):
        def __init__(self, status_code, detail):
            super().__init__(detail)
            self.status_code = status_code

    gen = modules.gen
    gen.asyncio, gen.HTTPException = asyncio, HTTPException
    source = PKG / "server/openai.py"
    bind(gen, selected(source, ["_wait_for_serial_chat"]), source)
    q, cancellation, finished = Queue(), Event(), Event()
    iterator = serial_iterator(gen, q, cancellation)

    class DisconnectedRequest:
        async def is_disconnected(self):
            return True

    def consume():
        try:
            assert list(iterator) == []
        finally:
            finished.set()

    async def disconnect():
        with pytest.raises(HTTPException) as error:
            await gen._wait_for_serial_chat(
                DisconnectedRequest(), consume, cancellation
            )
        assert error.value.status_code == 499

    asyncio.run(disconnect())
    assert cancellation.is_set()
    assert finished.is_set()
