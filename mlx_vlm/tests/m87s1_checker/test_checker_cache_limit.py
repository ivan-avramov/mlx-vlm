"""Checker (delivery 3): the pool lowers MLX's allocator-cache limit during a served serial request;
it must be restored on every exit path. Uses the implementer's tiny CPU worker (no weights).
"""

import mlx.core as mx
import pytest

from mlx_vlm import apc_serial as serial
from mlx_vlm.generate import PromptCacheState
from mlx_vlm.server import generation as gen
from mlx_vlm.server.generation import GenerationArguments
from mlx_vlm.tests.test_native_retention_capacity import tiny_model, tokenizer, worker

PROMPT = "Invoice. " + " ".join(f"word{i}" for i in range(10, 40))


@pytest.fixture(autouse=True)
def _restore_cache_limit():
    # Fork (M87 s1): these tests set MLX's process-wide allocator-cache limit; restore it after each.
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    yield
    mx.set_cache_limit(before)


@pytest.fixture(autouse=True)
def _cpu_device():
    with mx.stream(mx.cpu):
        yield


def _args():
    return GenerationArguments(
        max_tokens=3,
        temperature=0,
        tenant_id="oracle-owner",
        enable_thinking=False,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
    )


def _drain(host, prompt):
    _, result = host.generate(
        prompt, prompt_cache_state=PromptCacheState(), args=_args()
    )
    out = []
    try:
        for c in result:
            out.append(c)
    except Exception:
        pass
    return out


def _settled(expected, seconds=3.0):
    """The worker thread runs its finally after the consumer sees the error; poll, don't race."""
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if serial.cache_limit_in_force() == expected:
            return True
        time.sleep(0.05)
    return serial.cache_limit_in_force() == expected


def _setup(monkeypatch):
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)


def test_limit_restored_after_a_normal_request_and_lowered_during_it(monkeypatch):
    """INVARIANT / NEW: the cache limit is the reserve (or lower) while the request runs, and is back after."""
    _setup(monkeypatch)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        mx.set_cache_limit(10 << 30)
        before = serial.cache_limit_in_force()
        seen = {}
        pool = host.serial_pool
        real = pool.select

        def spy(*a, **kw):
            seen["during"] = serial.cache_limit_in_force()
            return real(*a, **kw)

        patch.setattr(pool, "select", spy)
        _drain(host, PROMPT)
        assert seen["during"] <= pool.reserve_bytes
        assert serial.cache_limit_in_force() == before


def test_limit_restored_when_the_stream_raises(monkeypatch):
    """INVARIANT: a generation error mid-request restores the limit."""
    _setup(monkeypatch)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        mx.set_cache_limit(10 << 30)
        before = serial.cache_limit_in_force()
        patch.setattr(
            host.serial_pool,
            "select",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        _drain(host, PROMPT)
        assert _settled(before)


def test_limit_restored_when_request_setup_raises_after_the_pool_began_the_request(
    monkeypatch,
):
    """DEFECT candidate: begin_request lowers the limit (generation.py ~2552) but the try/finally that
    restores it starts ~2771; code between them (_inline_draft_kwargs, Thread start, ...) can raise.
    """
    _setup(monkeypatch)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        mx.set_cache_limit(10 << 30)
        before = serial.cache_limit_in_force()
        patch.setattr(
            gen,
            "_inline_draft_kwargs",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("setup")),
        )
        _drain(host, PROMPT)
        try:
            assert _settled(before), "cache limit left lowered after a setup failure"
        finally:
            mx.set_cache_limit(before)


def test_a_normal_request_after_a_setup_failure_lowers_and_restores_the_limit(
    monkeypatch,
):
    """INVARIANT (delivery 4): the outer finish_request guard leaves no stale saved limit: after a
    failed setup, the next request lowers the limit again during itself and restores the original.
    """
    _setup(monkeypatch)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        mx.set_cache_limit(10 << 30)
        before = serial.cache_limit_in_force()
        pool = host.serial_pool
        with monkeypatch.context() as m:
            m.setattr(
                gen,
                "_inline_draft_kwargs",
                lambda *a, **k: (_ for _ in ()).throw(RuntimeError("setup")),
            )
            _drain(host, PROMPT)
        assert _settled(before)
        seen = {}
        real = pool.select

        def spy(*a, **kw):
            seen["during"] = serial.cache_limit_in_force()
            return real(*a, **kw)

        patch.setattr(pool, "select", spy)
        chunks = _drain(host, PROMPT)
        assert chunks and seen["during"] <= pool.reserve_bytes
        assert _settled(before)
        assert pool._saved_cache_limit is None
