"""Fork-only sync invariants: ordinary chat keeps cached routing without compaction.

Model generation is mocked; real session resolution, endpoint routing and token
iterator cleanup run on CPU. Worker cache retirement is covered independently by
 test_mtp_session_cancel.py.
"""

import asyncio
import importlib
from collections import OrderedDict
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import mlx.core as mx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import mlx_vlm.server as server
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.server import generation, session_manager

MODEL = "Qwen3.8-27B-mlx-uniform-4bit"


@pytest.fixture
def ordinary_chat(monkeypatch):
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    for key in list(__import__("os").environ):
        if key.startswith("MLX_VLM_PRELOAD_"):
            monkeypatch.delenv(key)
    monkeypatch.delenv("MLX_VLM_CHAT_COMPACTION", raising=False)
    monkeypatch.setattr(session_manager, "_session_caches", OrderedDict())
    monkeypatch.setattr(session_manager, "_session_cache_max", 1)
    monkeypatch.setattr(session_manager, "_cache_anon_sessions", True)
    compaction = importlib.import_module("mlx_vlm.server.compaction")
    compact = AsyncMock(side_effect=AssertionError("ordinary chat compacted"))
    prepare = Mock(side_effect=AssertionError("compaction tokenized ordinary chat"))
    monkeypatch.setattr(compaction, "compact_response_context", compact)
    monkeypatch.setattr(compaction, "prepare_inputs", prepare)
    tokenizer = NS(
        encode=lambda *a, **kw: [1, 2, 3],
        decode=lambda *a, **kw: "ok",
        chat_template="",
    )
    processor = NS(tokenizer=tokenizer)
    monkeypatch.setattr(
        server,
        "get_cached_model",
        lambda *a, **kw: (NS(), processor, NS(model_type="qwen2_vl")),
    )
    monkeypatch.setattr(
        server, "apply_chat_template", lambda *a, **kw: "ordinary prompt"
    )
    calls, cancelled = [], []

    class Generator:
        tokenizer = processor.tokenizer

        def validate_context_budget(self, *a, **kw):
            return None

        def stop_and_join(self):
            return None

        def generate(self, prompt=None, images=None, audio=None, args=None, **kw):
            calls.append((prompt, args, kw))
            queue = Queue()
            queue.put(
                server.StreamingToken(
                    text="ok", token=1, logprobs=0.0, finish_reason=None
                )
            )
            queue.put(
                server.StreamingToken(
                    text="!", token=2, logprobs=0.0, finish_reason="stop"
                )
            )
            iterator = generation._TokenIterator(queue, 47, cancelled.append, 1)
            return (
                server.GenerationContext(
                    uid=47, prompt_tokens=3, backend=server.BACKEND_CACHED_SESSION
                ),
                iterator,
            )

    monkeypatch.setattr(server.runtime, "response_generator", Generator())
    body = dict(
        model=MODEL,
        messages=[dict(role="user", content="Hi")],
        max_tokens=32,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        enable_thinking=True,
        thinking_budget=16,
        seed=123,
    )
    yield NS(
        body=body, calls=calls, cancelled=cancelled, compact=compact, prepare=prepare
    )
    mx.set_default_device(previous_device)


def session_headers(explicit):
    return {session_manager._chat_id_header: "sync-session"} if explicit else {}


def assert_cached_call(rig, explicit):
    assert len(rig.calls) == 1
    prompt, args, kwargs = rig.calls[0]
    assert prompt == "ordinary prompt"
    state = kwargs["prompt_cache_state"]
    assert isinstance(state, PromptCacheState)
    entries = session_manager._session_caches
    assert len(entries) == 1
    session_id, entry = next(iter(entries.items()))
    assert session_id == "sync-session" if explicit else session_id.startswith("anon:")
    assert entry["state"] is state
    assert (
        args.temperature,
        args.top_p,
        args.top_k,
        args.min_p,
        args.thinking_budget,
        args.enable_thinking,
        args.seed,
    ) == (0.6, 0.95, 20, 0.0, 16, True, 123)
    rig.compact.assert_not_called()
    rig.prepare.assert_not_called()
    return state


@pytest.mark.parametrize("explicit", [False, True], ids=["anonymous", "explicit"])
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
def test_default_chat_without_context_management_keeps_cached_route(
    ordinary_chat, explicit, stream
):
    rig = ordinary_chat
    warm = None
    if explicit:
        warm = session_manager.get_or_create_prompt_cache_state("sync-session")
        warm.token_ids = [3, 5]
        warm.cache = [object()]
    assert "context_management" not in rig.body
    with TestClient(server.app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={**rig.body, "stream": stream},
            headers=session_headers(explicit),
        )
        text = response.text
        assert response.status_code == 200, text
        assert "ok" in text
        state = assert_cached_call(rig, explicit)
        if explicit:
            assert state is warm
            assert state.token_ids == [3, 5] and len(state.cache) == 1
        else:
            assert state.token_ids is None and state.cache is None
    assert rig.cancelled == []


@pytest.mark.parametrize("explicit", [False, True], ids=["anonymous", "explicit"])
def test_default_chat_stream_close_cancels_the_actual_token_iterator(
    ordinary_chat, explicit
):
    rig = ordinary_chat
    openai = importlib.import_module("mlx_vlm.server.openai")
    headers = [
        (key.lower().encode(), value.encode())
        for key, value in session_headers(explicit).items()
    ]

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    request = Request({"type": "http", "headers": headers}, receive=receive)

    async def run():
        response = await openai.chat_completions_endpoint(
            server.ChatRequest(**rig.body, stream=True), request
        )
        first = await anext(response.body_iterator)
        assert "ok" in first
        await response.body_iterator.aclose()

    asyncio.run(run())
    assert_cached_call(rig, explicit)
    assert rig.cancelled == [47]
