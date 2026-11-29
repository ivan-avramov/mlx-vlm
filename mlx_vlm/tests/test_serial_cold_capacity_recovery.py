"""Serial cold-capacity recovery on a tiny real CPU worker."""

import asyncio
import importlib
from threading import Event

import httpx
import mlx.core as mx
import pytest

import mlx_vlm.apc as apc
from mlx_vlm.generate import PromptCacheState
from mlx_vlm.server.generation import GenerationArguments
from mlx_vlm.tests.test_native_retention_capacity import (
    app,
    tiny_model,
    tokenizer,
    worker,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    with mx.stream(mx.cpu):
        yield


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


def test_unwind_preserves_allocator_backed_capacity_for_original_charge():
    def run(recover):
        tk = tokenizer()
        with worker(tk, tiny_model, True, False, 512) as (host, patch):
            manager = host.apc_manager
            charges = []
            refused = []
            cache = [0]
            prepare = manager.prepare_serial_cold
            headroom = manager.serial_headroom

            if recover:
                # The host's available bytes lag allocator release. Once the
                # failed attempt unwinds, its cached bytes fund the same charge.
                patch.setattr(manager, "_working_set_bytes", None)

                def available():
                    if not manager.memory_plan.has_serial_layout():
                        return manager.memory_reserve_bytes + (8 << 30)
                    if not refused:
                        return manager.memory_reserve_bytes
                    return manager.memory_reserve_bytes + charges[0] // 2

                def checked(required):
                    admitted = prepare(required)
                    if not admitted and not refused:
                        refused.append(required)
                        charges.append(required)
                        cache[0] = required - required // 2
                    return admitted

                def observe(required, **kw):
                    if refused:
                        charges.append(required)
                    return headroom(required, **kw)

                patch.setattr(apc, "_free_ram_bytes", available)
                patch.setattr(mx, "get_cache_memory", lambda: cache[0])
                patch.setattr(mx, "clear_cache", lambda: cache.__setitem__(0, 0))
                patch.setattr(manager, "prepare_serial_cold", checked)
                patch.setattr(manager, "serial_headroom", observe)

            chunks = request(host)
            if recover:
                assert refused and refused[0] > 0
                assert refused[0] in charges[1:]
            return chunks[0].token

    assert run(True) == run(False)


@pytest.mark.parametrize("cancel", [False, True], ids=["error", "cancel"])
def test_replay_failure_releases_allocator_without_another_attempt(cancel):
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        refused, _, _ = pressure(host, patch)
        cancelled = Event()
        replay_closed = Event()
        cleared_after_replay = Event()
        attempts = []
        clears = []
        generate = importlib.import_module("mlx_vlm.generate")
        real_stream = generate.stream_generate
        real_clear = mx.clear_cache

        def clear():
            clears.append((bool(refused), replay_closed.is_set()))
            if replay_closed.is_set():
                cleared_after_replay.set()
            real_clear()

        def stream(*a, **kw):
            attempts.append(bool(kw.get("_serial_cold_retry")))
            if not attempts[-1]:
                yield from real_stream(*a, **kw)
                return
            try:
                # Recovery is funded without purging the allocator before replay.
                assert not any(after_refusal for after_refusal, _ in clears)
                if cancel:
                    cancelled.set()
                    return
                raise RuntimeError("replay failed")
            finally:
                replay_closed.set()

        patch.setattr(mx, "clear_cache", clear)
        patch.setattr(generate, "stream_generate", stream)
        if cancel:
            assert request(host, serial_cancel=cancelled) == []
        else:
            with pytest.raises(RuntimeError, match="replay failed"):
                request(host, serial_cancel=cancelled)
        assert replay_closed.wait(2)
        assert cleared_after_replay.wait(2)
        assert refused and attempts == [False, True]
