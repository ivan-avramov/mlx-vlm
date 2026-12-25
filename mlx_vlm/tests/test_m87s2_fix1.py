"""M87 stage 2, slice A, fix round 1 (A-F1 .. A-F6).

Pool-level tests use the synthetic records of ``test_m87s2_records``; the
end-to-end ones run the tiny real CPU worker of
``test_native_retention_capacity`` over HTTP, on the legacy session cache and
under the pool, with the same script.
"""

import asyncio
import importlib
import json
import re

import httpx
import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import _compute_anchor_before_latest_user_offset
from mlx_vlm.models.qwen3_5.language import LanguageModel
from mlx_vlm.tests.test_m87s2_records import (
    SYS,
    _advance,
    _chat,
    _losses,
    _new_cache,
    _pool,
    _select,
    _turn,
    _user,
)
from mlx_vlm.tests.test_native_retention_capacity import (
    app,
    openai,
    tiny_model,
    tokenizer,
    worker,
)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    with mx.stream(mx.cpu):
        yield
    serial.conversion_fault_hook = None
    mx.set_cache_limit(before)


def _point_size(cache):
    return sum(
        serial.cache_nbytes(leaf.state)
        for _, leaf in serial.cache_leaves(cache)
        if not serial._trimmable(leaf)
    )


# ===========================================================================
# A-F3: an optional point never costs a record (stage 1's two retired tests,
# in the new form)
# ===========================================================================


@pytest.mark.parametrize("kind", ["interval", "divergence"])
def test_a_fresh_chats_optional_capture_never_evicts_another_chats_record(kind):
    """Stage 1's ``test_a_fresh_chats_interval_capture_never_evicts_another_
    chats_prompt_end``, for records: two chats hot; a fresh chat N's optional
    capture may compact an idle chat (that costs no record) but never drops
    one -- with nothing left to compact it is skipped.  N's own prompt end
    (always kept) may then make room by least-recent use."""
    pool = _pool(max_hot=3)
    _turn(pool, SYS + _user(10, 200), chat="A")
    _turn(pool, _user(50, 400), chat="B")
    a, b = _chat(pool, "A"), _chat(pool, "B")
    assert a.hot and b.hot and a.last_used < b.last_used
    restored, n, route = _select(pool, _user(60, 600), chat="N")
    assert route == ("cold", 0)
    cache = _new_cache()
    pool.mark_written()
    _advance(cache, 20)
    charge = pool.capture_charge(_point_size(cache), cache, 20)
    pool.limit_bytes = pool.resident() + charge - 1  # a compaction makes it fit
    assert pool.capture(20, cache, kind)
    assert a in pool.records and b in pool.records and _losses(pool) == []
    for record in pool.idle_records():
        if record.hot:
            assert pool._compacted(record, release=True)
    # Nothing left to compact: the room is only a drop away.  Skipped.
    _advance(cache, 30)
    charge = pool.capture_charge(_point_size(cache), cache, 30)
    pool.limit_bytes = pool.resident() + charge - a.nbytes() // 2
    assert not pool.capture(30, cache, kind)
    assert a in pool.records and b in pool.records and _losses(pool) == []
    assert 30 not in pool.lease.slot.points
    # N's prompt end: A, the least recently used, makes the room.
    _advance(cache, 40)
    charge = pool.capture_charge(_point_size(cache), cache, 40)
    pool.limit_bytes = pool.resident() + charge - a.nbytes() // 2
    assert pool.capture(40, cache, "prompt_end")
    assert a not in pool.records and b in pool.records
    assert pool.log[-1] == {"chat_boundary": 53, "reason": "evicted", "chat_id": "A"}
    pool.end_request(False)


@pytest.mark.parametrize("kind", ["interval", "divergence"])
def test_a_threshold_bound_optional_capture_is_skipped_not_paid_for_with_a_parked_record(
    kind,
):
    """Stage 1's ``test_a_threshold_bound_interval_capture_is_skipped_not_
    paid_for_with_a_parked_entry``, for records: the capture's own threshold
    room may not drop another chat's parked record -- it is skipped; the same
    request's prompt-end capture may."""
    pool = _pool(max_hot=2)
    _turn(pool, _user(50, 400), chat="C")
    c = _chat(pool, "C")
    assert pool._compacted(c, release=True) and not c.hot
    restored, n, route = _select(pool, _user(60, 600), chat="N")
    assert route == ("cold", 0)
    cache = _new_cache()
    pool.mark_written()
    _advance(cache, 30)
    charge = pool.capture_charge(_point_size(cache), cache, 30)
    pool.limit_bytes = pool.resident() + charge - c.nbytes() // 2
    assert not pool.fits(charge) and pool.fits(charge - c.nbytes())
    assert not pool.capture(30, cache, kind)
    assert _losses(pool) == [] and c in pool.records
    assert pool.capture(30, cache, "prompt_end")
    assert _losses(pool) == [(53, "evicted")] and c not in pool.records
    assert list(pool.lease.slot.points) == [30]
    pool.end_request(False)


def test_a_point_of_an_optional_and_a_kept_kind_may_make_room():
    """A boundary scheduled as divergence AND anchor is an anchor too: the
    always-kept kind decides (scope 1)."""
    pool = _pool(max_hot=2)
    _turn(pool, _user(50, 400), chat="C")
    assert pool._compacted(_chat(pool, "C"), release=True)
    c = _chat(pool, "C")
    _select(pool, _user(60, 600), chat="N")
    cache = _new_cache()
    pool.mark_written()
    _advance(cache, 30)
    charge = pool.capture_charge(_point_size(cache), cache, 30)
    pool.limit_bytes = pool.resident() + charge - c.nbytes() // 2
    assert pool.capture(30, cache, {"divergence", "anchor"})
    assert pool.lease.slot.points[30].kinds == {"divergence", "anchor"}
    assert _losses(pool) == [(53, "evicted")]
    pool.end_request(False)


# ===========================================================================
# A-F5: one boundary, all its kinds (pool side)
# ===========================================================================


def test_a_capture_of_several_kinds_is_one_point_of_all_of_them():
    pool = _pool()
    _select(pool, SYS + _user(10, 200), chat="X")
    cache = _new_cache()
    pool.mark_written()
    _advance(cache, 40)
    assert pool.capture(40, cache, ("divergence", "anchor", "prompt_end"))
    assert pool.lease.slot.points[40].kinds == {"divergence", "anchor", "prompt_end"}
    assert pool.capture(40, cache, "interval")  # the same boundary: kinds merge
    assert pool.lease.slot.points[40].kinds == {
        "divergence",
        "anchor",
        "prompt_end",
        "interval",
    }
    with pytest.raises(ValueError):
        pool.capture(40, cache, ("anchor", "bogus"))
    pool.end_request(False)


# ===========================================================================
# A-F4: the report
# ===========================================================================


def _records(pool):
    return sorted(
        (r["chat_id"] or "", r["kind"], r["tokens"]) for r in pool.snapshot()["records"]
    )


def test_the_report_names_records_their_kinds_and_every_losss_chat_id():
    """Scope 1, "Report": ``records`` (kind chat, branch -- an old branch or
    a superseded record -- or root), ``kv_backings``, and each loss with the
    ``chat_id`` of the record it is about; reset losses too."""
    pool = _pool(max_hot=4)
    _turn(
        pool,
        SYS + _user(10, 200),
        chat="X",
        points={len(SYS): "anchor", 45: "interval"},
    )
    snap = pool.snapshot()
    assert _records(pool) == [("X", "chat", 53)]
    assert snap["kv_backings"] == snap["record_count"] == 1
    # Y from X's system prompt: a copy, X stays (the root is shared).
    _turn(pool, SYS + _user(10, 400), chat="Y")
    assert _records(pool) == [("X", "chat", 53), ("Y", "chat", 53)]
    # X edits below its prompt end: the whole old record stays as a branch.
    _turn(pool, SYS + _user(5, 200) + _user(4, 900), chat="X")
    assert ("", "branch", 53) in _records(pool)
    assert ("X", "chat", 52) in _records(pool)
    # X is served from Y's record (a longer foreign match): X's old record is
    # superseded when the new one is stored -- reported as a branch too.
    x_old = _chat(pool, "X")
    y = _chat(pool, "Y")
    _turn(pool, list(y.tokens) + [5], chat="X")
    assert x_old.superseded and x_old in pool.records
    assert ("X", "branch", 52) in _records(pool)
    snap = pool.snapshot()
    assert snap["kv_backings"] == snap["record_count"] == len(snap["records"])
    # Every loss names its record's chat.
    pool._drop(x_old, "evicted")
    assert pool.log[-1] == {"chat_boundary": 52, "reason": "evicted", "chat_id": "X"}
    # Dropping every chat leaves the shared system prompt as a root.
    for record in [r for r in pool.records if not r.root]:
        pool._drop(record, "evicted")
    assert _records(pool) == [("", "root", len(SYS))]
    # Reset losses carry the chat_id too (a root has none).
    _turn(pool, _user(30, 700), chat="Z")
    losses = pool.clear("reset")
    assert sorted((l["chat_id"] or "", l["reason"]) for l in losses) == [
        ("", "reset"),
        ("Z", "reset"),
    ]
    assert pool.snapshot()["records"] == []


def test_losses_in_the_request_windows_carry_the_chat_id():
    pool = _pool(max_hot=3)
    _turn(pool, SYS + _user(10, 200), chat="X")
    windows = serial.MemoryWindows("w")
    windows.begin("admission")
    pool.begin_request(windows)
    pool._drop(_chat(pool, "X"), "evicted")
    windows.close()
    report = pool.request_report(windows)
    assert report["losses"] == [
        {"chat_boundary": 53, "reason": "evicted", "chat_id": "X"}
    ]
    assert report["records"] == [] and report["kv_backings"] == 0


# ===========================================================================
# A-F6 (c): the restore source is protected for the whole request
# ===========================================================================


def test_the_restore_source_is_never_dropped_during_its_request():
    """Scope 4: "The requesting chat's restore source and the running request
    are never dropped" -- at the capture, at the decode admission and when
    the request ends (modelled on the checker's test)."""
    pool = _pool(max_hot=3)
    _turn(pool, SYS + _user(10, 200), chat="X", points={len(SYS): "anchor"})
    _turn(pool, _user(50, 400), chat="Y")
    for record in list(pool.records):
        assert pool._compacted(record, release=True)
    x, y = _chat(pool, "X"), _chat(pool, "Y")
    assert x.last_used < y.last_used  # X is first in (d)'s order
    restored, n, route = _select(pool, SYS + _user(8, 700), chat="Z")
    assert route == ("copy", len(SYS)) and pool.lease.source is x
    pool.mark_written()
    # The capture: only Y's drop makes the room; X stays.
    _advance(restored, 45)
    charge = pool.capture_charge(_point_size(restored), restored, 45)
    pool.limit_bytes = pool.resident() + charge - y.nbytes() // 2
    assert pool.capture(45, restored, "prompt_end")
    assert x in pool.records and y not in pool.records
    # The decode / verify working set: only X's drop would make the room; the
    # admission is refused instead (``admit_decode`` raises on this answer).
    pool.limit_bytes = pool.resident() + x.nbytes() // 2
    assert not pool.admit_working_set(x.nbytes() // 2 + 1)
    assert x in pool.records and _losses(pool) == [(53, "evicted")]
    pool.mark_unfinished()
    pool.end_request(False)
    assert x in pool.records and x.layers is not None
    assert _losses(pool) == [(53, "evicted")]


# ===========================================================================
# End to end on the tiny real worker (A-F1, A-F2, A-F4, A-F5, A-F6)
# ===========================================================================


SYSTEM = "Invoice. " + " ".join(f"word{i}" for i in range(10, 150))


def _symmetric_tokenizer():
    tk = tokenizer()
    tk.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}"
        "{% if m.content is string %}{{ m.content }}{% else %}"
        "{% for item in m.content %}{{ item.text }}{% endfor %}{% endif %}"
        "{{ '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    return tk


def _post(messages, *, headers=None, body=None):
    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/chat/completions",
                headers={"x-apc-tenant": "oracle-owner", **(headers or {})},
                json=dict(
                    model="oracle-qwen",
                    messages=messages,
                    temperature=0,
                    max_tokens=3,
                    enable_thinking=False,
                    stream=True,
                    stream_options={"include_usage": True},
                    **(body or {}),
                ),
            )

    response = asyncio.run(request())
    assert response.status_code == 200, response.text[:500]
    frames = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert frames.pop() == "[DONE]"
    data = list(map(json.loads, frames))
    assert all("error" not in item for item in data), data[-1]
    choices = [c for item in data for c in item.get("choices", [])]
    return "".join(c["delta"].get("content") or "" for c in choices)


def _metrics():
    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.get("/metrics")

    response = asyncio.run(request())
    assert response.status_code == 200, response.text[:500]
    return response.json()


class _Trace:
    """Per request: the width of every forward call, the reused prefix and
    the generated tokens (through ``mlx_vlm.generate.stream_generate``)."""

    def __init__(self, monkeypatch):
        self.requests = []
        api = importlib.import_module("mlx_vlm.generate")
        stream = api.stream_generate
        original = LanguageModel.__call__
        trace = self

        def call(model, inputs=None, inputs_embeds=None, *args, **kwargs):
            source = inputs_embeds if inputs_embeds is not None else inputs
            if trace.requests:
                trace.requests[-1]["widths"].append(int(source.shape[1]))
            return original(model, inputs, inputs_embeds, *args, **kwargs)

        def observed(*args, **kwargs):
            entry = {"widths": [], "tokens": [], "cached": None}
            trace.requests.append(entry)
            for chunk in stream(*args, **kwargs):
                if getattr(chunk, "finish_reason", None) is None:
                    entry["tokens"].append(int(chunk.token))
                entry["cached"] = int(getattr(chunk, "cached_tokens", 0) or 0)
                yield chunk

        monkeypatch.setattr(LanguageModel, "__call__", call)
        monkeypatch.setattr(api, "stream_generate", observed)


def _render(processor, host, messages):
    return openai.apply_chat_template(
        processor,
        host.model.config,
        messages,
        num_images=0,
        num_audios=0,
        tools=None,
        enable_thinking=False,
        **openai.get_cache_alignment_kwargs(),
    )


def _script(monkeypatch, serial_arm, processor, echo, *, interval=64):
    """X t1; Y t1 with X's system prompt; X t2 (short); X t3 edits t2."""
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    tk = getattr(processor, "tokenizer", processor)
    with pytest.MonkeyPatch.context() as local:
        return _run_script(local, serial_arm, processor, tk, interval, echo)


def _run_script(monkeypatch, serial_arm, processor, tk, interval, echo):
    trace = _Trace(monkeypatch)
    out = {"anchors": [], "asymmetric": [], "trace": trace}
    with worker(processor, tiny_model, serial_arm, False, 512) as (host, _):
        if serial_arm:
            # Interval targets inside the first prompt (64, 128): stage 1 cut
            # the cold prefill at them.
            host.apc_manager.checkpoint_interval_tokens = interval
        system = {"role": "system", "content": SYSTEM}
        x1 = [system, {"role": "user", "content": "Report. note"}]
        y1 = [system, {"role": "user", "content": "Invoice. edit"}]

        def ask(messages, chat):
            text = _render(processor, host, messages)
            out["anchors"].append(_compute_anchor_before_latest_user_offset(text, tk))
            out["asymmetric"].append(openai._is_template_thinking_asymmetric(text))
            return _post(messages, headers={"x-mlx-vlm-chat-id": chat})

        a1 = ask(x1, "X")
        ask(y1, "Y")
        # ``diverging``: the client echoes the answer otherwise than the
        # canonical replay predicts (as in the served trial), so X t2 starts
        # below its own anchor, which its warm prefill then passes.
        x2 = x1 + [
            {
                "role": "assistant",
                "content": ("edit " if echo == "diverging" else "") + a1,
            },
            {"role": "user", "content": "note"},
        ]
        ask(x2, "X")
        x3 = x2[:-1] + [{"role": "user", "content": "edit note"}]
        ask(x3, "X")
    return out


@pytest.mark.parametrize("echo", ["diverging", "faithful"])
@pytest.mark.parametrize("template", ["asymmetric", "symmetric"])
def test_reuse_starts_at_the_anchor_and_the_prefill_cuts_where_legacy_cuts(
    monkeypatch, template, echo
):
    """A-F1 and A-F2, the same script on the legacy session cache and under
    the pool.

    A-F1: X's third turn edits its short second turn and starts at the second
    turn's anchor (asymmetric rendering: where the legacy route cuts for it),
    never below the legacy cache; Y, a second chat with X's system prompt,
    starts at the end of that system prompt.

    A-F2: every forward call of a request (prefill chunks, the prompt step,
    decode, the canonical replay) has the same width on both routes whenever
    both start at one boundary -- cold and warm.  Interval targets (64, 128)
    lie inside the cold prompts and add no cut.
    """
    processor = tokenizer() if template == "asymmetric" else _symmetric_tokenizer()
    legacy = _script(monkeypatch, False, processor, echo)
    pool = _script(monkeypatch, True, processor, echo)
    lreq, preq = legacy["trace"].requests, pool["trace"].requests
    assert len(lreq) == len(preq) == 4
    assert pool["asymmetric"] == [template == "asymmetric"] * 4
    lc = [r["cached"] for r in lreq]
    pc = [r["cached"] for r in preq]
    print(
        "m87s2_fix1_trace",
        json.dumps(
            dict(
                template=template,
                echo=echo,
                anchors=pool["anchors"],
                legacy=[(r["cached"], r["widths"]) for r in lreq],
                pool=[(r["cached"], r["widths"]) for r in preq],
            )
        ),
    )
    # Reuse never below the legacy cache.
    assert all(p >= l for p, l in zip(pc, lc)), (pc, lc)
    x1_anchor, x2_anchor = pool["anchors"][0], pool["anchors"][2]
    assert x1_anchor > 128  # the system prompt spans two interval targets
    if template == "asymmetric":
        # Y starts at the end of the shared system prompt (X t1's anchor);
        # the legacy cache keeps one session per chat id.
        assert pc[1] == x1_anchor and lc[1] == 0
        if echo == "diverging":
            # X t2's anchor lies inside its warm prefill.
            assert pc[2] == lc[2] < x2_anchor
        # X t3 starts at X t2's anchor, as the legacy route does.
        assert pc[3] == x2_anchor == lc[3]
    else:
        # Symmetric rendering: the legacy route makes no cut at the anchor (it
        # keeps the turns' ends), so neither does the pool -- its anchor is
        # taken at the last stop at or before it (here the cold prompt is one
        # chunk, so Y starts cold, as on the legacy cache).
        assert 0 <= pc[1] <= x1_anchor and lc[1] == 0
        assert lc[3] <= pc[3] <= x2_anchor
    compared = 0
    for i, (l, p) in enumerate(zip(lreq, preq)):
        if l["cached"] == p["cached"]:
            assert p["widths"] == l["widths"], (i, l["widths"], p["widths"])
            assert p["tokens"] == l["tokens"], i
            compared += 1
    assert lc[0] == pc[0] == 0  # the cold request is compared
    if template == "asymmetric" or echo == "faithful":
        assert compared >= 3, (lc, pc)  # cold, warm and the edit
    else:
        # The legacy cache cannot rewind a symmetric chat below its end (no
        # snapshot there): it restarts cold where the pool reuses, so only the
        # cold requests start at one boundary.
        assert lc[2:] == [0, 0] and compared == 2, (lc, pc)
    # No cold chunk ends on an interval target the legacy route does not cut at.
    cold = preq[0]["widths"]
    stops = [sum(cold[: k + 1]) for k in range(len(cold))]
    assert 64 not in stops and 128 not in stops, cold


def test_one_boundary_scheduled_as_several_kinds_gets_them_all(monkeypatch):
    """A-F5 through dispatch: a divergence on the anchor, and a divergence on
    the prompt end, each make one point of both kinds."""
    seen = []
    capture = serial.SerialSlotPool.capture

    def spy(self, boundary, cache, kind):
        seen.append(
            (int(boundary), frozenset([kind] if isinstance(kind, str) else kind))
        )
        return capture(self, boundary, cache, kind)

    monkeypatch.setattr(serial.SerialSlotPool, "capture", spy)
    target = {}

    def divergence(self, tokens, extra_hash):
        return target["at"](len(tokens))

    monkeypatch.setattr(serial.SerialSlotPool, "divergence", divergence)
    processor = tokenizer()
    tk = processor
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    with worker(processor, tiny_model, True, False, 512) as (host, _):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Report. note"},
        ]
        anchor = _compute_anchor_before_latest_user_offset(
            _render(processor, host, msgs), tk
        )
        target["at"] = lambda n: anchor
        _post(msgs, headers={"x-mlx-vlm-chat-id": "X"})
        assert (anchor, frozenset({"anchor", "divergence"})) in seen, seen
        (x,) = [r for r in host.serial_pool.records if r.chat_id == "X"]
        assert x.points[anchor].kinds >= {"anchor", "divergence"}
        seen.clear()
        msgs[1]["content"] = "Report. edit"
        target["at"] = lambda n: n - 1  # the guarded prompt end
        _post(msgs, headers={"x-mlx-vlm-chat-id": "W"})
        ends = [kinds for b, kinds in seen if "prompt_end" in kinds]
        assert frozenset({"prompt_end", "divergence"}) in ends, seen


def test_the_memory_line_and_metrics_report_records_and_losses(monkeypatch, capfd):
    """A-F4 end to end: the request's memory line and /metrics carry
    ``records`` (with ``chat_id``, ``kind`` and ``tokens``) and
    ``kv_backings``."""
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    processor = tokenizer()
    with worker(processor, tiny_model, True, False, 512) as (host, _):
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Report. note"},
        ]
        _post(msgs, headers={"x-mlx-vlm-chat-id": "X"})
        msgs[1]["content"] = "Invoice. edit"
        _post(msgs, headers={"x-mlx-vlm-chat-id": "Y"})
        lines = [
            json.loads(m.group(1))
            for m in re.finditer(
                r"SABLE_APC request=\S+ memory (\{.*\})", capfd.readouterr().err
            )
        ]
        assert len(lines) == 2
        last = lines[-1]
        assert sorted((r["chat_id"], r["kind"]) for r in last["records"]) == [
            ("X", "chat"),
            ("Y", "chat"),
        ]
        assert last["kv_backings"] == last["record_count"] == 2
        assert all(r["tokens"] > 0 for r in last["records"])
        metrics = _metrics()
        reports = [
            item["apc_memory"]
            for item in metrics.get("recent", [])
            if isinstance(item, dict) and item.get("apc_memory")
        ]
        assert reports and reports[-1]["records"] == last["records"]
        assert reports[-1]["kv_backings"] == 2


# ===========================================================================
# A-F6 (a): the chat id from the HTTP request reaches select(chat_id=)
# ===========================================================================


def test_the_chat_id_of_the_http_request_reaches_the_pool(monkeypatch):
    seen = []
    select = serial.SerialSlotPool.select

    def spy(self, tokens, **kwargs):
        seen.append(kwargs.get("chat_id"))
        return select(self, tokens, **kwargs)

    monkeypatch.setattr(serial.SerialSlotPool, "select", spy)
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    with worker(tokenizer(), tiny_model, True, False, 512):
        msgs = [{"role": "user", "content": "Invoice. note"}]
        _post(msgs, headers={"x-mlx-vlm-chat-id": "from-header"})
        _post(msgs, body={"chat_id": "from-body"})
        _post(msgs, body={"metadata": {"chat_id": "from-metadata"}})
        _post(msgs)
    assert seen == ["from-header", "from-body", "from-metadata", None]


# ===========================================================================
# A-F6 (b): the dispatch side of a refused replay
# ===========================================================================


@pytest.mark.parametrize("refused", [True, False])
def test_a_refused_replay_retires_the_turn_at_its_prompt_end(monkeypatch, refused):
    """Scope 8 / scope 1 through dispatch: a canonical replay the pool refuses
    is not run; the record ends at the turn's prompt end (the retention
    boundary) and the client's next turn starts there."""
    calls = []
    admit = serial.SerialSlotPool.admit_replay

    def gate(self, replay_end, write_limit, charge):
        calls.append(int(replay_end))
        return False if refused else admit(self, replay_end, write_limit, charge)

    monkeypatch.setattr(serial.SerialSlotPool, "admit_replay", gate)
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    processor = tokenizer()
    trace = _Trace(monkeypatch)
    with worker(processor, tiny_model, True, False, 512) as (host, _):
        msgs = [{"role": "user", "content": "Invoice. " + "note " * 40}]
        answer = _post(msgs, headers={"x-mlx-vlm-chat-id": "X"})
        prompt_ids = processor.encode(
            _render(processor, host, msgs), add_special_tokens=False
        )
        (x,) = [r for r in host.serial_pool.records if r.chat_id == "X"]
        assert len(calls) == 1
        widths = trace.requests[0]["widths"]
        if refused:
            # No forward after the decode steps: the replay never ran.
            assert len(x.tokens) <= len(prompt_ids)
            assert tuple(x.tokens) == tuple(prompt_ids[: len(x.tokens)])
            boundary = len(x.tokens)
            assert x.points[boundary].kinds & {"prompt_end", "retained"}
            assert sum(widths) == len(prompt_ids) + 3
        else:
            assert len(x.tokens) > len(prompt_ids)
            boundary = len(x.tokens)
            assert sum(widths) > len(prompt_ids) + 3
        echo = msgs + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "Report."},
        ]
        _post(echo, headers={"x-mlx-vlm-chat-id": "X"})
        assert trace.requests[1]["cached"] == boundary
        assert host.serial_pool.log == []
