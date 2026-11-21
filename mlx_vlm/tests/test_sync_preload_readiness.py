"""Fork-only sync invariant: HTTP 200 readiness follows preload completion.

Run the actual worker app under uvicorn on a reserved ephemeral loopback socket.
A fake loader pauses without loading a model. Serve treats every health HTTP 200
as READY, so JSON progress fields cannot substitute for a non-200 pending state.
Failure outcomes are observed separately from the pending readiness invariant.
"""

import asyncio
import importlib
import json
import os
import socket
import time
from threading import Event, Thread
from types import SimpleNamespace as NS

import httpx
import mlx.core as mx
import pytest
import uvicorn

from mlx_vlm.server.runtime import ModelCacheRegistry, runtime


@pytest.mark.parametrize("outcome", ["success", "primary-failure", "optional-failure"])
def test_preload_health_never_reports_ready_while_loader_is_paused(
    monkeypatch, request, outcome
):
    app_module = importlib.import_module("mlx_vlm.server.app")
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    for key in list(os.environ):
        if key.startswith("MLX_VLM_PRELOAD_"):
            monkeypatch.delenv(key)
    monkeypatch.delenv("MLX_VLM_SERVER_API_KEY", raising=False)
    monkeypatch.setattr(runtime, "response_generator", None)
    monkeypatch.setattr(runtime, "audio_queue", None)
    monkeypatch.setattr(runtime, "realtime_engine", None)
    monkeypatch.setattr(runtime, "model_cache", ModelCacheRegistry())
    monkeypatch.setattr(runtime, "preload_failures", {})
    env = (
        "MLX_VLM_PRELOAD_STT_MODEL"
        if outcome == "optional-failure"
        else "MLX_VLM_PRELOAD_MODEL"
    )
    monkeypatch.setenv(env, "sync-fake-preload")
    entered, release, done = Event(), Event(), Event()
    failures = []

    def preload(*args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise AssertionError("test did not release the paused loader")
        if outcome != "success":
            raise RuntimeError("sync fake preload failed")
        return NS(), NS(), NS(model_type="qwen2_vl")

    monkeypatch.setattr(app_module, "get_cached_model", preload)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    address = f"http://127.0.0.1:{sock.getsockname()[1]}/health"
    config = uvicorn.Config(
        app_module.app, loop="asyncio", lifespan="on", log_config=None, access_log=False
    )
    worker = uvicorn.Server(config)

    def serve():
        try:
            asyncio.run(worker.serve(sockets=[sock]))
        except BaseException as exc:
            failures.append(f"{type(exc).__name__}: {exc}")
        finally:
            done.set()

    thread = Thread(target=serve, daemon=True)
    thread.start()
    observations = []

    def probe(client):
        try:
            response = client.get(address, timeout=0.1)
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            return {
                "status": response.status_code,
                "model_ready": payload.get("model_ready", "absent"),
                "payload": payload,
            }
        except httpx.TransportError as exc:
            return {"status": None, "transport": type(exc).__name__}

    try:
        assert entered.wait(5), "actual app lifespan did not invoke the fake preload"
        with httpx.Client(trust_env=False) as client:
            deadline = time.monotonic() + 0.4
            while time.monotonic() < deadline:
                result = probe(client)
                observations.append(result)
                assert (
                    result["status"] != 200
                ), f"Serve would mark a pending preload READY: {result}"
                done.wait(0.01)
            assert not release.is_set()
            release.set()
            after = {"status": None}
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                after = probe(client)
                if done.is_set() or after["status"] == 200:
                    break
                done.wait(0.01)
            if outcome == "success":
                assert after["status"] == 200, after
            elif outcome == "optional-failure":
                assert after["status"] == 200, after
                assert (
                    "sync fake preload failed"
                    in runtime.preload_failures["audio_stt"]["error"]
                )
            else:
                # Primary failure historically aborts startup; a caught failure
                # may expose an explicit failure health response after release.
                assert done.is_set() or after["status"] is not None, after
            request.node.user_properties.append(
                (
                    "readiness_observation",
                    json.dumps(
                        dict(
                            outcome=outcome,
                            pending=observations,
                            after=after,
                            router_would_mark_ready=after["status"] == 200,
                            preload_failures=runtime.preload_failures,
                            server_errors=failures,
                        ),
                        sort_keys=True,
                    ),
                )
            )
    finally:
        release.set()
        worker.should_exit = True
        thread.join(5)
        sock.close()
        mx.set_default_device(previous_device)
        assert not thread.is_alive(), "test worker survived cleanup"
