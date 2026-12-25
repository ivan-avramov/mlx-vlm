"""Checker (delivery 5): fix round 4 (R1-R5). Each test fails on f98644e5 and passes on the fix unless noted."""

import time

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm
from mlx_vlm.models.cache import cache_nbytes

H = 11
FLOOR = 2048
BASE = list(range(100, 400))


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
        ((x % 53 - 26) / 16).astype(mx.float16), ((x % 31 - 15) / 32).astype(mx.float16)
    )
    mx.eval(layer.state)


def _layers(n):
    kv = lm.PreallocKVCache(FLOOR)
    _extend(kv, n)
    return [kv]


def _state(tokens):
    state = PromptCacheState(rewind_enabled=True)
    state.update(list(tokens), _layers(len(tokens)))
    state.serial_apc_hash = H
    return state


def _pool(max_hot=2, *, limit=1 << 40, reader=None, reserve=0, floor_bytes=0):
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
        slot=serial.ChatRecord(state), route="live", written=True, extra_hash=H
    )
    pool.end_request(True)
    return next(s for s in pool.slots if s.state is state)


def _held(pool):
    total = 0
    for s in pool.slots:
        if s.state.cache is not None:
            total += cache_nbytes(s.state.cache)
    # M87 s2: the pool's compact records (the manager's store is unused).
    total += sum(cache_nbytes(r.compact) for r in pool.records if not r.hot)
    return total


def _store_parked(pool, tokens, layers=None):
    """Another chat's parked record (M87 s2: a record compacted in place)."""
    state = PromptCacheState(rewind_enabled=True)
    state.update(list(tokens), layers or _layers(len(tokens)))
    state.serial_apc_hash = H
    record = serial.ChatRecord(state, extra_hash=H, last_used=pool._next_tick())
    pool.records.append(record)
    assert pool._compacted(record, release=True)
    return record


def _select(pool, tokens, **kw):
    return pool.select(
        list(tokens),
        extra_hash=H,
        maximum=len(tokens) - 1,
        capacity=FLOOR,
        chunk_size=1024,
        suffix_is_text_only=lambda n: True,
        prime_rope=lambda: True,
        report=lambda *a, **k: None,
        **kw,
    )


# ---- R3: feasibility before any eviction ---------------------------------------------------------


def test_r3_an_infeasible_charge_evicts_and_compacts_nothing():
    """R3: when even reclaiming every eligible slot and entry cannot fit the charge, ensure_room
    changes nothing (no compaction, no drop, no loss)."""
    holder = {}
    pool = _pool(reader=lambda: 10_000 + _held(holder["p"]))
    holder["p"] = pool
    _park(pool, _state(BASE[:64]))
    _park(pool, _state(BASE[:32] + [7] * 40))
    for i in range(2):
        _store_parked(pool, [6000 + i] * 40)
    pool.limit_bytes = 10_000 + _held(pool) + 1000
    slots = list(pool.slots)
    before = (
        len(pool.records),
        _held(pool),
        [id(s.state.cache) for s in slots],
    )
    assert pool.ensure_room(10 * _held(pool)) is False
    assert (
        len(pool.records),
        _held(pool),
        [id(s.state.cache) for s in slots],
    ) == before
    assert pool.log == []


def test_r3_a_capture_larger_than_the_warm_budget_evicts_nothing():
    """R3: a serial capture bigger than the whole warm budget is skipped without dropping entries.

    M87 s2: a capture is a rewind point on the leased record (scope 1); one whose charge cannot
    fit even with every other record dropped is skipped."""
    pool = _pool(limit=100_000)
    for i in range(2):
        _store_parked(pool, [5000 + i] * 40)
    n_before = len(pool.records)
    assert n_before == 2
    recurrent = lm.ArraysCache(2)
    recurrent.cache = [mx.ones((1, 60, 500), dtype=mx.float16)]  # a 60 KB point
    big = _layers(1000) + [recurrent]
    pool.begin_request(None)
    pool.lease = serial.SerialLease(
        slot=serial.ChatRecord(_state(BASE[:10])), route="cold", extra_hash=H
    )
    assert not pool.capture(1000, big, "interval")
    assert len(pool.records) == n_before
    assert pool.log == []
    pool.end_request(False)


# ---- R2: the cancel check stays through decode admission -----------------------------------------


def test_r2_a_cancel_after_routing_stops_room_making_in_decode_admission():
    """R2: a cancel set after routing must stop the compactions/drops decode admission would make."""
    holder = {}
    pool = _pool(
        max_hot=2,
        reader=lambda: 50_000
        + _held(holder["p"])
        + (
            cache_nbytes(holder["p"].lease.slot.state.cache)
            if holder["p"].lease
            and holder["p"].lease.slot
            and holder["p"].lease.slot.state.cache is not None
            else 0
        ),
    )
    holder["p"] = pool
    a = _park(pool, _state(BASE[:64]))
    flag = {"c": False}
    pool.begin_request(None)
    _select(pool, [900 + i for i in range(50)], cancelled=lambda: flag["c"])
    assert pool.lease.route == "cold"
    cache = _layers(64)
    charge = pool.manager.memory_plan.serial_bytes(cache, 64, FLOOR * 2, 1, live=True)
    pool.limit_bytes = (
        pool.resident() + charge - 1
    )  # needs room: compacting A would provide it
    flag["c"] = True
    with pytest.raises(apc.APCAdmissionError):
        pool.admit_decode(cache, 64, FLOOR * 2, 1)
    assert (
        a in pool.slots and a.state.cache is not None
    ), "decode admission compacted after a cancel"


# ---- R4: windows resume ---------------------------------------------------------------------------


def test_r4_a_compaction_resumes_the_interrupted_window_kind():
    """R4: after a compaction inside a prefill window the open window is prefill again, not admission."""
    pool = _pool()
    a = _park(pool, _state(BASE[:64]))
    windows = serial.MemoryWindows("r4")
    pool.begin_request(windows)
    windows.begin("prefill")
    assert pool._compacted(a, release=True)
    assert windows.current_kind == "prefill"
    windows.close()
    pool.finish_request()
    kinds = [w.kind for w in windows.windows]
    assert kinds == ["prefill", "compact", "prefill"]


# ---- R5: unfenced windows ---------------------------------------------------------------------------


def test_r5_a_failed_fence_gives_no_bound_and_is_not_done(monkeypatch):
    """R5: a window with a failed stream fence at an edge carries no resident_bound and is not 'done'."""
    windows = serial.MemoryWindows("r5")
    windows.begin("prefill")
    real = mx.synchronize
    monkeypatch.setattr(
        mx, "synchronize", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fence"))
    )
    windows.begin("decode")
    monkeypatch.setattr(mx, "synchronize", real)
    windows.close()
    first = windows.windows[0].as_dict()
    assert first["fence_failed"] is True
    assert first["resident_bound"] is None
    assert first["outcome"] != "done"


def test_r5_a_layer_whose_fence_failed_fails_the_conversion():
    """R5: a conversion whose per-layer fence failed is not a committed handoff."""
    layers = _layers(64) * 1
    with pytest.raises(Exception):
        serial.expand_layers(
            serial.compact_layers(list(layers), release=False), FLOOR, move=False
        ) and serial.convert_layers(
            list(serial.compact_layers(list(layers), release=False)),
            serial._clone_layer(FLOOR, False),
            release=False,
            sync=lambda: False,
        )


# ---- R1 / R4 served: the worker owns teardown; setup failure publishes the report ---------------------


def _served():
    from mlx_vlm.server import generation as gen
    from mlx_vlm.server.generation import GenerationArguments
    from mlx_vlm.tests.test_native_retention_capacity import (
        tiny_model,
        tokenizer,
        worker,
    )

    return gen, GenerationArguments, tiny_model, tokenizer, worker


def _drain(host, prompt, GenerationArguments):
    args = GenerationArguments(
        max_tokens=3,
        temperature=0,
        tenant_id="oracle-owner",
        enable_thinking=False,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
    )
    _, result = host.generate(prompt, prompt_cache_state=PromptCacheState(), args=args)
    out = []
    try:
        for c in result:
            out.append(c)
    except Exception:
        pass
    return out


PROMPT = "Invoice. " + " ".join(f"word{i}" for i in range(10, 40))


def test_r1_reset_returns_the_workers_result_with_reset_losses(monkeypatch):
    """R1: reset_serial_pool returns the worker's result and the `reset` losses it recorded (old: True)."""
    gen, Args, tiny_model, tokenizer, worker = _served()
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    with worker(tokenizer(), tiny_model, True, False, 512) as (host, patch):
        assert _drain(host, PROMPT, Args)
        result = host.reset_serial_pool()
        assert isinstance(result, dict) and result["status"] == "cleared"
        # one hot slot plus its interior checkpoint: every record carries the reason
        assert result["losses"] and {l["reason"] for l in result["losses"]} == {"reset"}
        assert host.serial_pool.slots == []


def test_r4_a_setup_failure_publishes_the_requests_memory_report(monkeypatch, capfd):
    """R4: a setup failure after begin_request still prints the request's `memory` line (old: none)."""
    gen, Args, tiny_model, tokenizer, worker = _served()
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    with worker(tokenizer(), tiny_model, True, False, 512) as (host, patch):
        capfd.readouterr()
        patch.setattr(
            gen,
            "_inline_draft_kwargs",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("setup")),
        )
        _drain(host, PROMPT, Args)
        seen = ""
        end = time.monotonic() + 3
        while time.monotonic() < end and " memory {" not in seen:
            seen += capfd.readouterr().err
            time.sleep(0.05)
        assert " memory {" in seen
        assert '"outcome":"failed"' in seen
