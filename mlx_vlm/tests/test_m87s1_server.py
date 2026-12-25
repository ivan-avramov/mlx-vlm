"""M87 stage 1 end to end on a tiny real CPU worker (no weights, no server).

The Interfaces success case in small: chat A, chat B, A turn 2, B turn 2.  With
``max_hot 2`` both turn 2s route live with no conversion window; with
``max_hot 1`` B's admission compacts A and A turn 2 expands A's parked entry
after compacting B; outputs are equal across the two shapes.
"""

import mlx.core as mx
import pytest

from mlx_vlm.generate import PromptCacheState
from mlx_vlm.server.generation import GenerationArguments
from mlx_vlm.tests.test_native_retention_capacity import tiny_model, tokenizer, worker

A = "Invoice. " + " ".join(f"word{i}" for i in range(10, 40))
B = "Report. " + " ".join(f"word{i}" for i in range(60, 90))


@pytest.fixture(autouse=True)
def _cpu_device():
    with mx.stream(mx.cpu):
        yield


def _args(**kw):
    fields = dict(
        max_tokens=3,
        temperature=0,
        tenant_id="oracle-owner",
        enable_thinking=False,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
    )
    return GenerationArguments(**{**fields, **kw})


def _ask(host, prompt):
    _, result = host.generate(
        prompt, prompt_cache_state=PromptCacheState(), args=_args()
    )
    chunks = list(result)
    terminal = [c for c in chunks if getattr(c, "finish_reason", None)]
    assert len(terminal) == 1
    report = terminal[0].apc_memory
    assert report is not None
    return [c.token for c in chunks], report


def _retained(host, tk, prefix_ids):
    for slot in host.serial_pool.slots:
        ids = list(slot.state.token_ids or ())
        if ids[: len(prefix_ids)] == prefix_ids:
            return " ".join(tk.convert_ids_to_tokens(ids))
    raise AssertionError("chat not hot")


def _kinds(report):
    return [w["kind"] for w in report["windows"]]


def _run(monkeypatch, max_hot):
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", str(max_hot))
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    tk = tokenizer()
    outputs, reports = [], []
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        pool = host.serial_pool
        assert pool is not None and pool.max_hot == max_hot
        a_ids = tk.encode(A, add_special_tokens=False)
        b_ids = tk.encode(B, add_special_tokens=False)
        for prompt in (A, B):
            tokens, report = _ask(host, prompt)
            outputs.append(tokens)
            reports.append(report)
        for prefix, ids in ((A, a_ids), (B, b_ids)):
            prompt = _retained(host, tk, ids) if max_hot > 1 else None
            if prompt is None:
                # Under max_hot 1 the chat may be parked: rebuild the turn
                # from the first turn's retained label, recorded below.
                prompt = labels[prefix]
            tokens, report = _ask(host, prompt + " note")
            outputs.append(tokens)
            reports.append(report)
            if max_hot > 1:
                labels[prefix] = prompt
        health = host.apc_manager.stats_snapshot()["serial"]
        assert health["max_hot"] == max_hot
    return outputs, reports


labels = {}


def test_two_hot_chats_route_live_and_one_slot_converts(monkeypatch, capfd):
    labels.clear()
    hot2, reports2 = _run(monkeypatch, 2)
    err = capfd.readouterr().err
    assert err.count(" memory {") == 4  # one memory line per request
    assert err.count("route=live") == 2 and err.count("route=cold") == 2
    for report in reports2:
        kinds = _kinds(report)
        assert kinds[0] == "admission" and kinds[-1] in ("retire", "admission")
        assert {"prefill", "decode", "retire"} <= set(kinds)
        for before, after in zip(report["windows"], report["windows"][1:]):
            assert after["start_active"] == before["end_active"]
        assert report["losses"] == []
    # Turn 2s: no conversion window, live at the retained boundary.
    for report in reports2[2:]:
        assert not {"compact", "restore"} & set(_kinds(report))
    assert reports2[1]["hot_count"] == 2

    hot1, reports1 = _run(monkeypatch, 1)
    err = capfd.readouterr().err
    assert "route=apc" in err
    # B's admission compacts A; A turn 2 compacts B, then expands A.
    assert "compact" in _kinds(reports1[1])
    assert {"compact", "restore"} <= set(_kinds(reports1[2]))
    assert _kinds(reports1[2]).index("compact") < _kinds(reports1[2]).index("restore")
    assert all(r["hot_count"] <= 1 for r in reports1)
    assert hot1 == hot2  # the same outputs under both shapes


def _slot_fingerprint(slot):
    return (
        list(slot.state.token_ids),
        [id(layer) for layer in slot.state.cache],
        [getattr(layer, "offset", None) for layer in slot.state.cache],
    )


def test_hot_continuation_cancelled_after_routing_keeps_the_chat(monkeypatch, capfd):
    """Scope 4 (D1) on the served path: a turn continuing a hot chat at exactly
    its retained boundary is routed live by the worker's own ``select``, then
    cancelled before its first prefill chunk.  Nothing was written, so the chat
    stays hot and intact, no loss is recorded, and its next turn routes live."""
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        pool = host.serial_pool
        a_ids = tk.encode(A, add_special_tokens=False)
        _ask(host, A)
        prompt = _retained(host, tk, a_ids)
        (slot,) = [
            s for s in pool.slots if list(s.state.token_ids)[: len(a_ids)] == a_ids
        ]
        before = _slot_fingerprint(slot)
        real_select, seen = pool.select, {}

        def select_then_cancel(*a, **kw):
            restored = real_select(*a, **kw)
            if not seen:
                lease = pool.lease
                seen.update(route=lease.route, written=lease.written, slot=lease.slot)
                kw["cancelled"].__self__.set()  # the request's own cancel event
            return restored

        patch.setattr(pool, "select", select_then_cancel)
        _, result = host.generate(
            prompt + " note", prompt_cache_state=PromptCacheState(), args=_args()
        )
        try:
            list(result)
        except Exception:
            pass  # a cancelled request may end without a terminal chunk
        assert seen == dict(route="live", written=False, slot=slot)
        assert pool.lease is None and slot in pool.slots
        assert _slot_fingerprint(slot) == before
        assert "abnormal_exit" not in [entry["reason"] for entry in pool.log]
        capfd.readouterr()
        _, report = _ask(host, prompt + " note")
        assert "route=live" in capfd.readouterr().err
        assert report["losses"] == []


@pytest.mark.parametrize("edge", ["before_first_write", "after_first_write"])
def test_a_cancel_on_either_side_of_the_first_write(monkeypatch, capfd, edge):
    """Sol 1 on the served path: the lease is written at the first forward that
    writes the cache, not before generate_step.  A cancel landing as the
    prefill window opens (generate_step not yet writing) keeps the hot chat
    intact; one landing just after the first write is an abnormal exit that
    invalidates only the leased slot."""
    from mlx_vlm import apc_serial

    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        pool = host.serial_pool
        a_ids = tk.encode(A, add_special_tokens=False)
        _ask(host, A)
        _ask(host, B)
        prompt = _retained(host, tk, a_ids)
        (slot,) = [
            s for s in pool.slots if list(s.state.token_ids)[: len(a_ids)] == a_ids
        ]
        (other,) = [s for s in pool.slots if s is not slot]
        before, other_before = _slot_fingerprint(slot), _slot_fingerprint(other)
        real_select, real_mark = pool.select, pool.mark_written
        real_begin = apc_serial.MemoryWindows.begin
        seen = {}

        def select(*a, **kw):
            seen["cancel"] = kw["cancelled"].__self__  # the request's own event
            return real_select(*a, **kw)

        def begin(self, kind, *a, **kw):
            if edge == "before_first_write" and kind == "prefill" and "cancel" in seen:
                seen["written_at_cancel"] = pool.lease.written
                seen["cancel"].set()
            return real_begin(self, kind, *a, **kw)

        def mark_written():
            real_mark()
            if edge == "after_first_write" and "cancel" in seen:
                seen["written_at_cancel"] = pool.lease.written
                seen["cancel"].set()

        patch.setattr(pool, "select", select)
        patch.setattr(pool, "mark_written", mark_written)
        patch.setattr(apc_serial.MemoryWindows, "begin", begin)
        _, result = host.generate(
            prompt + " note", prompt_cache_state=PromptCacheState(), args=_args()
        )
        try:
            list(result)
        except Exception:
            pass  # a cancelled request may end without a terminal chunk
        assert pool.lease is None
        reasons = [entry["reason"] for entry in pool.log]
        if edge == "before_first_write":
            assert seen["written_at_cancel"] is False
            assert slot in pool.slots and _slot_fingerprint(slot) == before
            assert "abnormal_exit" not in reasons
        else:
            # M87 s2, scope 1: a cancel past the first write leaves the latest
            # prompt end (here the chat's own retained state), never a part of
            # the unfinished answer; nothing is lost.
            assert seen["written_at_cancel"] is True
            assert slot in pool.slots and "abnormal_exit" not in reasons
            assert _slot_fingerprint(slot)[0] == before[0]
            assert _slot_fingerprint(slot)[2] == before[2]
        # Only the leased slot is ever touched.
        assert other in pool.slots and _slot_fingerprint(other) == other_before


@pytest.mark.parametrize("ending", ["cancelled", "failed"])
def test_every_terminal_path_publishes_the_finalized_report(monkeypatch, capfd, ending):
    """Sol 5: a cancelled or failed serial request publishes its finalized
    ``apc_memory`` report in /metrics; every window carries an actual outcome
    and the last one names how the request ended."""
    from mlx_vlm import apc_serial
    from mlx_vlm.server import generation
    from mlx_vlm.server.generation import ServerMetricsStore

    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    store = ServerMetricsStore()
    monkeypatch.setattr(generation.runtime, "metrics", store, raising=False)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        pool = host.serial_pool
        real_select, real_begin = pool.select, apc_serial.MemoryWindows.begin
        seen = {}

        def select(*a, **kw):
            seen["cancel"] = kw["cancelled"].__self__
            return real_select(*a, **kw)

        def begin(self, kind, *a, **kw):
            if kind == "decode":
                if ending == "cancelled":
                    seen["cancel"].set()
                else:
                    raise RuntimeError("injected decode failure")
            return real_begin(self, kind, *a, **kw)

        patch.setattr(pool, "select", select)
        patch.setattr(apc_serial.MemoryWindows, "begin", begin)
        _, result = host.generate(
            A, prompt_cache_state=PromptCacheState(), args=_args()
        )
        try:
            list(result)
        except Exception:
            pass
        assert pool.lease is None
    (record,) = store.snapshot()["apc_memory_terminal"]
    assert record["outcome"] == ending
    if ending == "failed":
        assert record["reason"] == "RuntimeError"
    windows = record["apc_memory"]["windows"]
    assert windows and all(w["outcome"] in apc_serial.WINDOW_OUTCOMES for w in windows)
    assert windows[-1]["outcome"] == ending
    assert " memory {" in capfd.readouterr().err


def test_a_zero_budget_reply_carries_its_finalized_report(monkeypatch, capfd):
    """Sol 5: the zero-budget terminal chunk carries ``apc_memory`` (one done
    admission window, reason zero_budget) and touches no slot."""
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    tk = tokenizer()
    with worker(tk, tiny_model, True, False, 512) as (host, patch):
        _ask(host, A)
        pool = host.serial_pool
        before = [_slot_fingerprint(s) for s in pool.slots]
        _, result = host.generate(
            B, prompt_cache_state=None, args=_args(max_tokens=0, serial_prefix=True)
        )
        chunks = list(result)
        (terminal,) = [c for c in chunks if getattr(c, "finish_reason", None)]
        report = terminal.apc_memory
        assert report is not None
        assert [(w["kind"], w["outcome"], w["reason"]) for w in report["windows"]] == [
            ("admission", "done", "zero_budget")
        ]
        assert [_slot_fingerprint(s) for s in pool.slots] == before
        assert pool.lease is None
