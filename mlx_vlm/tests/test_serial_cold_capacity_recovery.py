"""Serial cold-capacity recovery on a tiny real CPU worker."""

import asyncio

import httpx
import mlx.core as mx
import pytest

from mlx_vlm.generate import PromptCacheState
from mlx_vlm.server.generation import GenerationArguments
from mlx_vlm.tests.test_native_retention_capacity import (
    app,
    tiny_model,
    tokenizer,
    worker,
)


def args(**kw):
    return GenerationArguments(
        max_tokens=1,
        temperature=0,
        tenant_id="oracle-owner",
        enable_thinking=False,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
        **kw,
    )


def request(host, **kw):
    _, result = host.generate(
        "Invoice.", prompt_cache_state=PromptCacheState(), args=args(**kw)
    )
    return list(result)


def pressure(host, patch, *, persistent=False, replay_drop=False):
    manager = host.apc_manager
    prepare = manager.prepare_serial_cold
    refusals = []
    rechecks = []
    headroom = manager.serial_headroom
    original_forward = host.model.language_model.__class__.__call__
    forwards = []

    def forward(model, *a, **kw):
        forwards.append(1)
        return original_forward(model, *a, **kw)

    def checked(required):
        ok = prepare(required)
        if not ok:
            refusals.append((required, len(forwards)))
        return ok

    def observe(required, **kw):
        if refusals:
            rechecks.append((required, len(forwards)))
        return headroom(required, **kw)

    def memory():
        measured = manager.memory_plan.has_serial_layout()
        shortage = measured and (
            not refusals
            or persistent
            or (replay_drop and len(forwards) > refusals[0][1])
        )
        return manager.memory_reserve_bytes + (0 if shortage else 8 << 30)

    patch.setattr(host.model.language_model.__class__, "__call__", forward)
    patch.setattr(manager, "prepare_serial_cold", checked)
    patch.setattr(manager, "serial_headroom", observe)
    patch.setattr(manager, "_memory_headroom", memory)
    return refusals, forwards, rechecks


def test_transient_measured_capacity_retries_with_same_processor_state():
    def run(transient):
        tk = tokenizer()
        with worker(tk, tiny_model, True, False, 512) as (host, patch):
            calls = []

            def processor(tokens, logits):
                calls.append(1)
                chosen = 7 if len(calls) == 1 else 9
                return mx.broadcast_to(
                    mx.where(mx.arange(logits.shape[-1]) == chosen, 0.0, -1000.0),
                    logits.shape,
                )

            if transient:
                refused, _, checks = pressure(host, patch)
            chunks = request(host, logits_processors=[processor])
            if transient:
                assert refused and refused[0][0] > 0
                assert any(size >= refused[0][0] for size, _ in checks)
            return chunks[0].token, len(calls)

    assert run(False) == run(True)


def test_replayed_measured_chunk_must_fit_with_its_memory_resident():
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        refused, forwards, checks = pressure(host, patch, replay_drop=True)
        with pytest.raises(MemoryError):
            request(host)
        assert refused and len(forwards) > refused[0][1]
        assert any(size >= refused[0][0] and n > refused[0][1] for size, n in checks)


def test_persistent_full_charge_returns_retryable_http_503():
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        refused, _, checks = pressure(host, patch, persistent=True)

        async def send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "oracle-qwen",
                        "messages": [{"role": "user", "content": "Invoice."}],
                        "temperature": 0,
                        "max_tokens": 1,
                        "stream": False,
                        "enable_thinking": False,
                    },
                )

        response = asyncio.run(send())
        assert refused and refused[0][0] > 0
        assert any(size >= refused[0][0] for size, _ in checks)
        assert response.status_code == 503
        error = response.json()["error"]
        assert error["retryable"] is True and error["code"] and error["message"]
