"""Exercise the actual worker ASGI protocol with a fake model loader."""

import asyncio
import importlib
import os
from threading import Event
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

pytestmark = pytest.mark.asyncio

KEY_ENV = "MLX_VLM_SERVER_API_KEY"
LAUNCH_ENV = "MLX_VLM_WORKER_LAUNCH_ID"
LAUNCH_HEADER = "X-MLX-Worker-Launch"
LAUNCH_ID = "0123456789abcdef" * 2
BEARER = "fixture-worker-key"
AUTH = {"Authorization": f"Bearer {BEARER}"}
MODEL = "fixture/primary"


@pytest_asyncio.fixture
async def worker(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("MLX_VLM_PRELOAD_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("MLX_VLM_PRELOAD_MODEL", MODEL)
    monkeypatch.setenv(KEY_ENV, BEARER)
    monkeypatch.setenv(LAUNCH_ENV, LAUNCH_ID)
    server = importlib.import_module("mlx_vlm.server.app")

    runtime = server.runtime
    for field in (
        "apc_manager",
        "audio_queue",
        "cluster_manager",
        "distributed_coordinator",
        "distributed_worker",
        "mesh_jobs",
        "model_load_progress",
        "realtime_engine",
        "response_generator",
    ):
        monkeypatch.setattr(runtime, field, None)
    monkeypatch.setattr(runtime, "model_cache", server.ModelCacheRegistry())
    monkeypatch.setattr(runtime, "preload_failures", {})
    monkeypatch.setattr(runtime, "preload_in_progress", False)
    # Unload still clears the fake worker data and stops its fake generator.
    monkeypatch.setattr(server.mx, "clear_cache", lambda: None)
    monkeypatch.setattr(server, "clear_session_caches", lambda: None)

    rig = SimpleNamespace(
        runtime=runtime,
        model_type="qwen2_vl",
        fail=False,
        entered=Event(),
        release=Event(),
        head_body_sent=False,
        lifespan=lambda: server.app.router.lifespan_context(server.app),
    )
    rig.release.set()

    def preload(path, adapter, *, model_kind, **kwargs):
        assert path == MODEL and model_kind == "text_generation"
        rig.entered.set()
        if not rig.release.wait(5):
            raise AssertionError("test did not release the fake preload")
        if rig.fail:
            raise RuntimeError("fixture primary preload failed")
        model = object()
        processor = None
        config = SimpleNamespace(
            model_type=rig.model_type,
            text_config=SimpleNamespace(max_position_embeddings=4096),
        )
        generator = SimpleNamespace(ready_for_requests=True, stop_and_join=lambda: None)
        runtime.model_cache.set(
            model_kind,
            {
                "model_path": path,
                "adapter_path": adapter,
                "model_kind": model_kind,
                "model": model,
                "processor": processor,
                "config": config,
                "response_generator": generator,
            },
        )
        runtime.response_generator = generator
        return model, processor, config

    monkeypatch.setattr(server, "get_cached_model", preload)

    async def observe_raw_head(scope, receive, send):
        async def observe(message):
            # HTTPX discards any HEAD body, so check the actual ASGI frames.
            if (
                scope["method"] == "HEAD"
                and message["type"] == "http.response.body"
                and message.get("body")
            ):
                rig.head_body_sent = True
            await send(message)

        await server.app(scope, receive, observe)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=observe_raw_head), base_url="http://worker"
    ) as client:
        rig.client = client
        yield rig


async def assert_handshake(worker, status):
    worker.head_body_sent = False
    response = await worker.client.head("/_mlx_ready")
    assert response.status_code == status
    if status == 204:
        own_identity = response.headers.get(LAUNCH_HEADER) == LAUNCH_ID
        assert own_identity, "the ready worker did not return its own launch identifier"
    else:
        assert LAUNCH_HEADER not in response.headers
    assert not worker.head_body_sent


@pytest.mark.parametrize("model_type", ["llama", "qwen2_vl"], ids=["text", "vision"])
async def test_handshake_tracks_actual_preload_and_unload(worker, model_type):
    worker.model_type = model_type
    worker.release.clear()
    lifespan = worker.lifespan()
    startup = asyncio.create_task(lifespan.__aenter__())
    try:
        try:
            assert await asyncio.to_thread(worker.entered.wait, 5)
            health = await worker.client.get("/health", headers=AUTH)
            assert health.status_code == 503
            assert health.headers.get("Retry-After") == "1"
            assert health.json()["status"] == "loading"
            assert health.json()["model_ready"] is False
            await assert_handshake(worker, 503)
        finally:
            worker.release.set()
            await asyncio.wait_for(startup, timeout=5)

        await assert_handshake(worker, 204)
        unloaded = await worker.client.post("/unload", headers=AUTH)
        assert unloaded.status_code == 200
        assert unloaded.json()["status"] == "success"
        await assert_handshake(worker, 503)
    finally:
        if startup.done() and not startup.cancelled() and startup.exception() is None:
            await lifespan.__aexit__(None, None, None)


@pytest.mark.parametrize("missing", ["configured-model", "generator"])
async def test_handshake_requires_configured_model_and_ready_generator(worker, missing):
    async with worker.lifespan():
        if missing == "configured-model":
            worker.runtime.model_cache["model_path"] = "fixture/another-model"
        else:
            worker.runtime.response_generator = None
            worker.runtime.model_cache["response_generator"] = None
        await assert_handshake(worker, 503)


async def test_handshake_rejects_generator_outside_request_loop(worker):
    async with worker.lifespan():
        worker.runtime.response_generator.ready_for_requests = False
        await assert_handshake(worker, 503)


async def test_failed_primary_preload_never_confirms_readiness(worker):
    worker.fail = True
    with pytest.raises(RuntimeError, match="fixture primary preload failed"):
        async with worker.lifespan():
            pytest.fail("primary preload failure was published as ASGI startup success")

    response = await worker.client.get("/health", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["status"] == "failed"
    assert response.json()["preload_failures"]["text_generation"]["model"] == MODEL
    await assert_handshake(worker, 503)


@pytest.mark.parametrize("setting", ["keyless", "no-id", "malformed-id"])
async def test_unconfigured_handshake_stays_status_only_404(
    worker, monkeypatch, setting
):
    if setting == "keyless":
        monkeypatch.delenv(KEY_ENV)
    elif setting == "no-id":
        monkeypatch.delenv(LAUNCH_ENV)
    else:
        monkeypatch.setenv(LAUNCH_ENV, "invalid-fixture-id")

    async with worker.lifespan():
        # Ordinary health is available for keyless workers with a loaded model.
        if setting == "keyless":
            health = await worker.client.get("/health")
            assert health.status_code == 200
            assert health.json()["model_ready"] is True
        await assert_handshake(worker, 404)


async def test_health_retains_bearer_and_detailed_payload(worker):
    async with worker.lifespan():
        for headers in ({}, {"Authorization": "Bearer fixture-wrong-key"}):
            response = await worker.client.get("/health", headers=headers)
            assert response.status_code == 401
            assert response.headers.get("WWW-Authenticate") == "Bearer"
            assert response.json() == {"detail": "Invalid API key"}

        response = await worker.client.get("/health", headers=AUTH)
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "healthy"
        assert payload["loaded_model"] == MODEL
        assert payload["model_ready"] is True
        assert payload["preload_in_progress"] is False
        assert payload["preload_failures"] == {}
        assert payload["loaded_context_size"] == 4096
        assert payload["loaded_models"]["text_generation"]["model"] == MODEL
        assert LAUNCH_HEADER not in response.headers
        credential_in_body = BEARER in response.text or LAUNCH_ID in response.text
        assert not credential_in_body


@pytest.mark.parametrize(
    ("path", "malformed_status"),
    [("/v1/chat/completions", 422), ("/v1/completions", 400)],
)
async def test_inference_routes_still_require_the_worker_bearer(
    worker, path, malformed_status
):
    for headers in (
        {},
        {"Authorization": "Bearer fixture-wrong-key"},
        {LAUNCH_HEADER: LAUNCH_ID},
    ):
        response = await worker.client.post(path, json={}, headers=headers)
        assert response.status_code == 401
        assert response.headers.get("WWW-Authenticate") == "Bearer"
        assert response.json() == {"detail": "Invalid API key"}

    # Correct credentials reach the existing request validator without a load.
    response = await worker.client.post(path, json={}, headers=AUTH)
    assert response.status_code == malformed_status
