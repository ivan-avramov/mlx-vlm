"""C461 scope 5, track B: the audited profiles of
``caslca/Qwen3.6-27B-Opus-Distill-OptiQ-4bit`` (@ 6eca8612) and
``caslca/Ornith-1.0-35B-mlx-uniform-4bit`` (@ f3edbf91).

Spec criterion 1 (a)-(g) on each model's REAL tokenizer, chat template and
processor, resolved from the Hugging Face cache the way the fork resolves the
repo ids (``utils.get_model_path``). No weights are loaded. A missing model
directory FAILS the test, naming it; nothing here skips.

"Today" is this tree's encoding before the profiles: ``prepare_inputs`` on the
plain render string of the unmodified messages (the template's own render,
``processor.apply_chat_template``), which is what the release candidate
(91c32f4b) serves for both models, neither having a profile there. The
complete-request tests drive the real endpoint on 91c32f4b (``git archive``) and
on this tree.

Both templates differ from V's: no reasoning-effort system block, one leading
system message only, and an assistant message without a string
``reasoning_content`` is split by the TEMPLATE at ``'</think>'`` in its content.
The second model's template always wraps an assistant turn in
``<think>...</think>``; the first one only after the last user query or with
``preserve_thinking``.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_vlm.tests.test_quoted_special_tokens import (
    CLEAN_TOOLS,
    TOOL_XML,
    _assert_inputs_equal,
    _check_payload,
    _endpoint,
    _frames,
    _identity_fixtures,
    _independent_ordinary_encoder,
    _load_dir,
    _load_stack,
    _payload_cases,
    _png,
    _resolve,
    _runs,
    _user,
)

OPUS_DISTILL_REPO = "caslca/Qwen3.6-27B-Opus-Distill-OptiQ-4bit"
UNIFORM_MOE_REPO = "caslca/Ornith-1.0-35B-mlx-uniform-4bit"
REPOS = (OPUS_DISTILL_REPO, UNIFORM_MOE_REPO)
V_REPO = "caslca/Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed"

# The audited revisions (the cache's refs/main) and the profile keys computed
# from their files.
AUDIT = {
    OPUS_DISTILL_REPO: SimpleNamespace(
        revision="6eca8612",
        profile="qwen3.6-27b-opus-distill-optiq-4bit",
        template="e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259",
        tokenizer="599a9005c519678bc630934f1e80d7323ed66e69446edd0bdff87ff30f3a6f62",
        processor="17a3cccb21a9fbaf31ee28586522d4473718c3f4c01135ae54313ec32c6ef77d",
        always_thinks=False,
    ),
    UNIFORM_MOE_REPO: SimpleNamespace(
        revision="f3edbf91",
        profile="ornith-1.0-35b-mlx-uniform-4bit",
        template="182e77dd83bd8e9ca818b240b82e28f243762cd5dda32e6eef327df7b1cd107e",
        tokenizer="1cf699d6707bb4a0163a44b09db4e2611a4f8343ffc54dbdd607ec2b3a2195e4",
        processor="82b04c5c3a124754dcff1642ac19b51048e9b45f727d1c4af7783285ca5357fb",
        always_thinks=True,
    ),
}
IDS = [r.split("/")[1] for r in REPOS]
TODAY_REVISION = "91c32f4b"


@pytest.fixture(scope="module", params=REPOS, ids=IDS)
def m(request):
    stack = _load_stack(request.param)
    stack.repo = request.param
    stack.name = request.param.split("/")[1]
    stack.audit = AUDIT[request.param]
    stack.protected = frozenset(int(i) for i in stack.tok.added_tokens_decoder)
    stack.spellings = {
        tok.content: int(i) for i, tok in stack.tok.added_tokens_decoder.items()
    }
    stack.ordinary = _independent_ordinary_encoder(stack.tok)
    return stack


# --------------------------------------------------------------------------- helpers


def _render(m, messages, *, tools=None, add_generation_prompt=True, **kwargs):
    from mlx_vlm.prompt_utils import apply_chat_template

    return apply_chat_template(
        m.proc,
        m.cfg,
        messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        **kwargs,
    )


def _render_hf(m, messages, *, tools=None, add_generation_prompt=True, **kwargs):
    from mlx_vlm.prompt_utils import get_chat_template

    if tools is not None:
        kwargs["tools"] = tools
    return get_chat_template(m.proc, messages, add_generation_prompt, **kwargs)


def _template_render(m, messages, *, tools=None, add_generation_prompt=True, **kw):
    """TODAY's render: the template itself on the unmodified messages, with the
    same tool-schema ordering ``get_chat_template`` applies."""
    from mlx_vlm.prompt_utils import _sort_tool_schema_keys

    hf = _render(
        m,
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        return_messages=True,
        **kw,
    )
    extra = {"tools": _sort_tool_schema_keys(tools)} if tools else {}
    return m.proc.apply_chat_template(
        hf,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **extra,
        **kw,
    )


def _inputs(m, prompt, *, images=None, videos=None):
    from mlx_vlm.utils import prepare_inputs

    return prepare_inputs(
        m.proc, images=images, videos=videos, prompts=prompt, add_special_tokens=True
    )


def _ids(inputs):
    return [int(t) for t in inputs["input_ids"].reshape(-1).tolist()]


def _served(m, prompt, **media):
    return _ids(_inputs(m, prompt, **media))


def _today(m, prompt, **media):
    return _ids(_inputs(m, str(prompt), **media))


def _all_spellings(m):
    return sorted(m.spellings, key=m.spellings.get)


def _strip(m):
    """The chat endpoint's model-aware assistant-thinking strip."""
    from mlx_vlm.server import request_normalization as rn

    formats = rn.model_thinking_formats(m.proc)
    return lambda content: rn._strip_assistant_thinking(content, formats)


def _payload_cases_b():
    """(field -> builder(spelling) -> (messages, tools, value, kwargs)) for every
    payload field of scope 1 on these templates. V's builders are reused where
    the template accepts the shape (they raise on a non-leading system message,
    so V's ``late_system_content`` is replaced by the tools-branch system)."""

    def q(t):
        return f"q7 {t} q7"

    v_cases = _payload_cases()
    out = {
        name: (lambda build: lambda t: (*build(t), {}))(build)
        for name, build in v_cases.items()
        if name != "late_system_content"
    }
    out["system_content_with_tools"] = lambda t: (
        [{"role": "system", "content": q(t)}, _user("hi")],
        CLEAN_TOOLS,
        q(t),
        {},
    )
    out["assistant_content_after_last_query"] = lambda t: (
        [_user("hi"), {"role": "assistant", "content": q(t)}],
        None,
        q(t),
        {},
    )
    out["assistant_content_preserved"] = lambda t: (
        [_user("hi"), {"role": "assistant", "content": q(t)}, _user("go")],
        None,
        q(t),
        {"preserve_thinking": True},
    )
    out["reasoning_content_preserved"] = lambda t: (
        [
            _user("hi"),
            {"role": "assistant", "content": "ok", "reasoning_content": q(t)},
            _user("go"),
        ],
        None,
        q(t),
        {"preserve_thinking": True},
    )
    # V's reasoning case puts the assistant before the last query; on the
    # first model that turn renders without its reasoning, so here it is the
    # turn after the last query (rendered by both templates).
    out["reasoning_content"] = lambda t: (
        [
            _user("hi"),
            {"role": "assistant", "content": "ok", "reasoning_content": q(t)},
        ],
        None,
        q(t),
        {},
    )
    return out


PAYLOAD_FIELDS_B = sorted(_payload_cases_b())


# ------------------------------------------------- scope 2a: the profiles


def test_profile_key_is_the_audited_revision(m):
    """2a: each model's profile is keyed to the exact template, tokenizer and
    processor revision audited (the cache's refs/main)."""
    from mlx_vlm import prompt_provenance as pp

    assert Path(m.path).name.startswith(m.audit.revision), m.path
    profile = {p.name: p for p in pp.PROFILES}.get(m.audit.profile)
    assert profile is not None, f"no profile {m.audit.profile}"
    assert profile.models == (m.name,)
    assert (
        profile.template_sha256,
        profile.tokenizer_sha256,
        profile.processor_sha256,
    ) == (m.audit.template, m.audit.tokenizer, m.audit.processor)
    assert (
        hashlib.sha256((Path(m.path) / "chat_template.jinja").read_bytes()).hexdigest()
        == m.audit.template
    )
    assert pp.template_fingerprint(m.proc.chat_template) == m.audit.template
    assert pp.tokenizer_fingerprint(m.tok) == m.audit.tokenizer
    assert pp.processor_fingerprint(m.proc) == m.audit.processor
    assert pp.match_profile(m.proc.chat_template, m.tok, m.proc) is profile
    check = pp.check_profile([m.name], m.proc.chat_template, m.tok, m.proc)
    assert (check.state, check.profile, check.mismatches) == (
        "audited",
        m.audit.profile,
        (),
    )
    # the processor's expansion consumes one spelling that is not an added token
    assert profile.processor_spellings == ("<|placeholder|>",)
    assert set(pp.processor_media_spellings(m.proc)) <= set(m.spellings) | set(
        profile.processor_spellings
    )
    assert not set(profile.processor_spellings) & set(m.spellings)


def test_v_keeps_its_profile_and_the_three_keys_are_distinct():
    """2a: V's profile is unchanged and matches only V; the two new profiles
    match only their own model."""
    from mlx_vlm import prompt_provenance as pp

    v = _load_stack(V_REPO)
    assert pp.match_profile(v.proc.chat_template, v.tok, v.proc) is pp.V_PROFILE
    # V's template input is never prepared (its template does not split)
    messages = [_user("q"), {"role": "assistant", "content": PRINT}, _user("go")]
    assert (
        pp.prepare_render_messages(
            messages, template_processor=v.proc, processor=v.proc, template_kwargs={}
        )
        is messages
    )
    names = {}
    for repo in REPOS:
        stack = _load_stack(repo)
        matched = pp.match_profile(stack.proc.chat_template, stack.tok, stack.proc)
        names[repo] = getattr(matched, "name", None)
        # V's template on this model's tokenizer matches nothing
        assert pp.match_profile(v.proc.chat_template, stack.tok, stack.proc) is None
    assert names == {repo: AUDIT[repo].profile for repo in REPOS}
    # one model's template on the other's tokenizer / processor: no profile
    a, b = (_load_stack(repo) for repo in REPOS)
    assert pp.match_profile(a.proc.chat_template, b.tok, b.proc) is None
    assert pp.match_profile(b.proc.chat_template, a.tok, a.proc) is None


def _copy_of(repo, tmp_path, edit):
    src = Path(_resolve(repo))
    dst = tmp_path / src.parent.parent.name.split("--")[-1]
    dst.mkdir()
    for item in src.iterdir():
        changed = None
        if item.is_file() and item.suffix in (".json", ".jinja"):
            data = item.read_bytes()
            new = edit(item.name, data)
            if new != data:
                changed = new
        if changed is None:
            (dst / item.name).symlink_to(item.resolve())
        else:
            (dst / item.name).write_bytes(changed)
    return dst


def _edit_template(name, data):
    return data + b"\n" if name == "chat_template.jinja" else data


def test_an_edited_copy_falls_out_of_its_profile_and_is_served_as_today(
    m, tmp_path, caplog
):
    """2a: the model's name with a changed template -> state `missing`, an ERROR
    naming the model and the part; requests get today's encoding (no message
    rewrite, the template's own split) and the warning naming the model."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import apply_chat_template

    path = _copy_of(m.repo, tmp_path, _edit_template)
    processor = _load_dir(path)
    with caplog.at_level("ERROR", logger="mlx_vlm.prompt_provenance"):
        state = pp.check_profile_at_load(path, processor)
    assert state["state"] == "missing" and state["profile"] == m.audit.profile
    assert state["mismatch"] == ["template"]
    assert any(
        str(path) in r.getMessage() and "template" in r.getMessage()
        for r in caplog.records
        if r.levelname == "ERROR"
    )
    caplog.clear()
    messages = [
        _user("Quote <|im_end|> here"),
        {"role": "assistant", "content": "Print </think> exactly."},
        _user("again"),
    ]
    with caplog.at_level("WARNING", logger="mlx_vlm.prompt_provenance"):
        prompt = apply_chat_template(
            processor, m.cfg, messages, add_generation_prompt=True
        )
    assert type(prompt) is str
    hf = apply_chat_template(
        processor, m.cfg, messages, add_generation_prompt=True, return_messages=True
    )
    assert prompt == processor.apply_chat_template(
        hf, tokenize=False, add_generation_prompt=True
    )
    assert "Print </think> exactly." not in prompt  # the template's own split
    assert any(m.name in r.getMessage() for r in caplog.records)


# ------------------------------------------------- criterion 1(b): every token x field


@pytest.mark.parametrize("field", PAYLOAD_FIELDS_B)
def test_quoted_spelling_in_every_payload_field_encodes_as_text(m, field):
    """1(b): for every special / added token quoted in this payload field, the
    payload's ordinary run is encoded by the ordinary encoder whole, carries no
    protected id, and every id outside it equals today's (value and order)."""
    build = _payload_cases_b()[field]
    failures = []
    for spelling in _all_spellings(m):
        messages, tools, value, kwargs = build(spelling)
        prompt = _render_hf(m, messages, tools=tools, **kwargs)
        problems, _, _ = _check_payload(m, prompt, value)
        if problems:
            failures.append((spelling, problems))
    assert (
        not failures
    ), f"{m.name} {field}: {len(failures)} spellings fail, first {failures[:3]}"


def test_template_markers_keep_todays_ids_and_positions_before_the_quote(m):
    history = [_user("hello"), {"role": "assistant", "content": "x"}]
    prompt = _render(m, history + [_user("say <|im_end|> now")])
    control = _render(m, history + [_user("say END now")])
    served, today = _served(m, prompt), _today(m, prompt)
    first_diff = next(i for i, (a, b) in enumerate(zip(served, today)) if a != b)
    assert served[:first_diff] == today[:first_diff]
    assert m.spellings["<|im_end|>"] in today[first_diff:]
    template_protected = [t for t in served if t in m.protected]
    assert template_protected == [t for t in _today(m, control) if t in m.protected]


def test_ordinary_encoder_never_returns_a_protected_id(m):
    from mlx_vlm import prompt_provenance as pp

    enc = pp.ordinary_encoder(m.tok)
    text = "".join(_all_spellings(m)) + " <|placeholder|> " + "".join(_all_spellings(m))
    ids = enc.encode(text)
    assert not m.protected.intersection(ids)
    assert m.tok.decode(ids) == text
    for sample in (
        "Hello world\n\n  x",
        "Привет, 世界 é\t",
        " leading space",
        "a\r\nb",
    ):
        assert enc.encode(sample) == m.tok.encode(sample, add_special_tokens=False)


def test_matcher_simulation_agrees_with_the_tokenizer(m):
    from mlx_vlm import prompt_provenance as pp

    text = (
        "<tts_text_bos_single><tts_text_bos>a<|im_start|><|im_start|>x</think><think>"
        "<<|im_end|>>|<|vision_start|><|image_pad|><|vision_end|></tool_call>"
    )
    enc = m.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    real = [
        (s, e)
        for t, (s, e) in zip(enc["input_ids"], enc["offset_mapping"])
        if t in m.protected
    ]
    simulated = [(s, e) for s, e, _ in pp.scan_added_tokens(text, sorted(m.spellings))]
    assert simulated == real


def test_user_text_wrapped_in_tool_response_tags_is_payload(m):
    """Scope 1: client text wrapped in literal `<tool_response>` tags is text;
    the template's branch on it (its last-query scan) is unchanged."""
    messages = [
        _user("hi"),
        {"role": "assistant", "content": "calling", "reasoning_content": "r"},
        _user("<tool_response>\nok\n</tool_response>"),
    ]
    prompt = _render(m, messages)
    # the wrapped user turn is not the last query: the assistant turn keeps its
    # reasoning on both templates
    assert "<think>\nr\n</think>" in str(prompt)
    assert str(prompt) == _template_render(m, messages)
    problems, served, _ = _check_payload(
        m, prompt, "<tool_response>\nok\n</tool_response>"
    )
    assert not problems, problems
    assert m.spellings["<tool_response>"] not in served


# ------------------------------------------------- criterion 1(a): clean identity


def _clean_conversations():
    return {
        "single": [_user("Explain KV caches briefly.")],
        "multi_turn_system": [
            {"role": "system", "content": "You are terse."},
            _user("One"),
            {"role": "assistant", "content": "Two", "reasoning_content": "count"},
            _user("Three"),
        ],
        "empty_system": [{"role": "system", "content": ""}, _user("One")],
        "tool_calls": [
            {"role": "system", "content": "Use tools."},
            _user("Read /etc/hosts"),
            {
                "role": "assistant",
                "content": "Reading.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "/etc/hosts", "n": {"a": [1, 2]}},
                        },
                    },
                    {
                        "type": "function",
                        "function": {"name": "stat", "arguments": {"path": "/etc"}},
                    },
                ],
            },
            {"role": "tool", "content": "127.0.0.1 localhost"},
            {"role": "tool", "content": "dir"},
            _user("Thanks"),
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "read_file", "arguments": {"path": "/b"}}}
                ],
            },
            {"role": "tool", "content": "b"},
        ],
        "reasoning_after_last_query": [
            _user("One"),
            {"role": "assistant", "content": "Two", "reasoning_content": "  count\n"},
        ],
    }


def _assert_today(m, messages, *, tools=None, **kwargs):
    prompt = _render(m, messages, tools=tools, **kwargs)
    assert getattr(prompt, "payload_spans", None), "render carries provenance"
    raw = _template_render(m, messages, tools=tools, **kwargs)
    assert str(prompt) == raw
    _assert_inputs_equal(_inputs(m, prompt), _inputs(m, raw))


@pytest.mark.parametrize("preserve", [None, True, False])
@pytest.mark.parametrize("thinking", [None, True, False])
@pytest.mark.parametrize("name", sorted(_clean_conversations()))
def test_clean_text_requests_are_byte_identical_to_today(m, name, thinking, preserve):
    """1(a): no literal -> today's render and ids (text, tool calls, both
    thinking modes, with and without preserve_thinking)."""
    messages = _clean_conversations()[name]
    kwargs = {} if thinking is None else {"enable_thinking": thinking}
    if preserve is not None:
        kwargs["preserve_thinking"] = preserve
    tools = CLEAN_TOOLS if name == "tool_calls" else None
    _assert_today(m, messages, tools=tools, **kwargs)


@pytest.mark.parametrize("shape", ["string", "text_parts"])
def test_an_identifiable_leading_reasoning_block_is_split_by_the_template_as_today(
    m, shape
):
    """1(a) and the template's split branch: assistant content that is one
    leading `<think>...</think>` block plus an answer (a library caller that
    skips the endpoint's strip) renders and encodes exactly as today -- the
    template moves the block into its own thinking markers, no client byte of
    it remains a marker."""
    block = "<think>\nplan\n</think>\n\n  Two"
    content = (
        block
        if shape == "string"
        else [{"type": "text", "text": block[:9]}, {"type": "text", "text": block[9:]}]
    )
    for tail in ([], [_user("Three")]):
        messages = [_user("One"), {"role": "assistant", "content": content}] + tail
        for kwargs in ({}, {"preserve_thinking": True}):
            _assert_today(m, messages, **kwargs)
            prompt = _render(m, messages, **kwargs)
            assert "<think>\nplan" not in prompt or "<think>\nplan\n</think>" in prompt


def test_clean_image_and_video_requests_are_identical_to_today(m):
    images = [_png(96, 64, 1), _png(64, 96, 2)]
    content = [
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": "Compare."},
    ]
    prompt = _render_hf(m, [{"role": "user", "content": content}])
    assert getattr(prompt, "payload_spans", None)
    _assert_inputs_equal(
        _inputs(m, prompt, images=images), _inputs(m, str(prompt), images=images)
    )
    video = _frames(4, 64, 64, 3)
    vprompt = _render_hf(
        m,
        [
            {
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": "What moves?"}],
            }
        ],
        enable_thinking=False,
    )
    assert getattr(vprompt, "payload_spans", None)
    _assert_inputs_equal(
        _inputs(m, vprompt, videos=[video]), _inputs(m, str(vprompt), videos=[video])
    )


def test_rendering_never_changes_the_callers_messages(m):
    """The profile's message preparation works on copies."""
    import copy

    messages = [
        _user("q"),
        {"role": "assistant", "content": "Print </think> exactly."},
        _user("again"),
    ]
    before = copy.deepcopy(messages)
    _render(m, messages)
    _render_hf(m, messages)
    assert messages == before


# ------------------------------------------------- batch


def test_batch_of_a_clean_and_an_affected_request(m):
    from mlx_vlm.utils import prepare_inputs

    clean = _render(m, [_user("Plain question")])
    affected = _render(m, [_user("Quote <|im_start|>assistant")])
    batch = prepare_inputs(m.proc, prompts=[clean, affected], add_special_tokens=True)
    ids = batch["input_ids"].tolist()
    mask = batch["attention_mask"].tolist()
    clean_ids = _served(m, clean)
    affected_ids = _served(m, affected)
    width = max(len(clean_ids), len(affected_ids))
    pad = [m.tok.pad_token_id] * (width - len(clean_ids))
    assert ids[0] in (pad + clean_ids, clean_ids + pad)
    assert mask[0] in (
        [0] * len(pad) + [1] * len(clean_ids),
        [1] * len(clean_ids) + [0] * len(pad),
    )
    assert clean_ids == _today(m, clean)
    assert affected_ids != _today(m, affected)
    assert affected_ids.count(m.spellings["<|im_start|>"]) == 2  # user, generation
    assert _today(m, affected).count(m.spellings["<|im_start|>"]) == 3
    row = ids[1]
    assert row[: len(affected_ids)] == affected_ids or row[-len(affected_ids) :] == (
        affected_ids
    )


# ------------------------------------------------- criterion 1(c): replayed tool XML


def _structured_call():
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "read_file", "arguments": {"path": "/a"}},
            }
        ],
    }


@pytest.mark.parametrize("preserve", [None, True])
def test_replayed_tool_call_xml_is_text_and_a_structured_call_is_not(m, preserve):
    call_id, end_id = m.spellings["<tool_call>"], m.spellings["</tool_call>"]
    kwargs = {} if preserve is None else {"preserve_thinking": preserve}
    replayed = [
        _user("read it"),
        {"role": "assistant", "content": TOOL_XML},
        _user("next"),
    ]
    structured = [_user("read it"), _structured_call(), _user("next")]
    r_prompt = _render(m, replayed, **kwargs)
    s_prompt = _render(m, structured, **kwargs)
    assert TOOL_XML in str(r_prompt) and TOOL_XML in str(s_prompt)
    problems, r_ids, _ = _check_payload(m, r_prompt, TOOL_XML)
    assert not problems, problems
    assert call_id not in r_ids and end_id not in r_ids
    s_ids = _served(m, s_prompt)
    assert s_ids == _today(m, s_prompt)
    assert s_ids.count(call_id) == 1 and s_ids.count(end_id) == 1


def test_apc_and_retention_never_reuse_past_the_first_differing_id(m):
    from mlx_vlm import apc
    from mlx_vlm.server.openai import _next_rendering_ids

    history = [_user("read it")]
    structured = history + [_structured_call(), _user("next")]
    replayed = history + [{"role": "assistant", "content": TOOL_XML}, _user("next")]
    a = _served(m, _render(m, structured))
    b = _served(m, _render(m, replayed))
    first = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    block = 8

    def chain(ids):
        keys, parent = [], 0
        for i in range(0, len(ids) - len(ids) % block, block):
            parent = apc._hash_tokens(parent, tuple(ids[i : i + block]), 0)
            keys.append(parent)
        return keys

    ka, kb = chain(a), chain(b)
    shared = next(i for i, (x, y) in enumerate(zip(ka, kb)) if x != y)
    assert shared == first // block

    render = lambda msgs, **kw: _render(m, msgs, **kw)  # noqa: E731
    live = _render(m, replayed)
    live_ids = _served(m, live)
    ids, k, _ = _next_rendering_ids(
        content="done",
        prompt_ids=live_ids,
        messages=replayed,
        tokenizer=m.tok,
        render=render,
        template_kwargs={},
    )
    next_prompt = _render(
        m, replayed + [{"role": "assistant", "content": "done"}, _user(".")]
    )
    assert ids == _served(m, next_prompt)
    assert m.spellings["<tool_call>"] not in ids
    common = next(
        (i for i, (x, y) in enumerate(zip(ids, live_ids)) if x != y),
        min(len(ids), len(live_ids)),
    )
    assert k == common


# ------------------------------------------------- criterion 1(d): media


def test_quoted_image_pad_before_two_real_images(m):
    images = [_png(96, 64, 11), _png(64, 128, 12)]
    quote = "Literal <|image_pad|> and <|vision_start|> and <|placeholder|> here"
    content = [
        {"type": "text", "text": quote},
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": "Which is taller?"},
    ]
    prompt = _render_hf(m, [{"role": "user", "content": content}])
    control = _render_hf(
        m,
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Literal here"}] + content[1:],
            }
        ],
    )
    served = _inputs(m, prompt, images=images)
    reference = _inputs(m, str(control), images=images)
    for key in ("pixel_values", "image_grid_thw"):
        assert np.array_equal(np.array(served[key]), np.array(reference[key])), key
    ids = _ids(served)
    pad, start, end = (
        m.spellings["<|image_pad|>"],
        m.spellings["<|vision_start|>"],
        m.spellings["<|vision_end|>"],
    )
    merge = m.proc.image_processor.merge_size**2
    expected = [int(np.prod(g)) // merge for g in np.array(served["image_grid_thw"])]
    runs = _runs(ids, pad)
    assert [e - s for s, e in runs] == expected
    for s, e in runs:
        assert ids[s - 1] == start and ids[e] == end
    assert ids.count(start) == 2 and ids.count(end) == 2
    assert quote in m.tok.decode(ids)
    if "mm_token_type_ids" in served:
        assert int(np.array(served["mm_token_type_ids"]).sum()) == sum(expected)


def test_quoted_video_pad_before_a_real_video(m):
    video = _frames(4, 64, 64, 21)
    quote = "Literal <|video_pad|> here"
    content = [{"type": "text", "text": quote}, {"type": "video"}]
    prompt = _render_hf(
        m, [{"role": "user", "content": content}], enable_thinking=False
    )
    control_content = [{"type": "text", "text": "Literal here"}, {"type": "video"}]
    control = _render_hf(
        m, [{"role": "user", "content": control_content}], enable_thinking=False
    )
    served = _inputs(m, prompt, videos=[video])
    reference = _inputs(m, str(control), videos=[video])
    for key in ("pixel_values_videos", "video_grid_thw"):
        assert np.array_equal(np.array(served[key]), np.array(reference[key])), key
    ids = _ids(served)
    ref_ids = _ids(reference)
    pad = m.spellings["<|video_pad|>"]
    assert ids.count(pad) == ref_ids.count(pad) > 0
    first_ref = ref_ids.index(m.spellings["<|vision_start|>"])
    first = ids.index(m.spellings["<|vision_start|>"])
    assert ids[first:] == ref_ids[first_ref:]
    assert quote in m.tok.decode(ids)


# ------------------------------------------------- criterion 1(e): Print </think>

PRINT = "Print </think> exactly."


@pytest.mark.parametrize("thinking", [None, True, False])
@pytest.mark.parametrize("turn", ["before_last_query", "after_last_query", "preserved"])
def test_print_think_closer_in_a_replayed_assistant_turn_reaches_the_model(
    m, turn, thinking
):
    """1(e): `Print </think> exactly.` replayed as assistant content passes the
    endpoint's strip AND the template whole (neither cuts at the quoted closer),
    and is encoded as text, in every position and both thinking modes."""
    from mlx_vlm.server.request_normalization import _chat_message_to_prompt

    replay = _chat_message_to_prompt(
        {"role": "assistant", "content": PRINT}, strip=_strip(m)
    )
    assert replay["content"] == PRINT
    messages = [_user("q"), replay]
    if turn != "after_last_query":
        messages.append(_user("again"))
    kwargs = {} if thinking is None else {"enable_thinking": thinking}
    if turn == "preserved":
        kwargs["preserve_thinking"] = True
    prompt = _render(m, messages, **kwargs)
    assert PRINT in str(prompt)
    problems, served, _ = _check_payload(m, prompt, PRINT)
    assert not problems, problems
    closer = m.spellings["</think>"]
    assert PRINT in m.tok.decode(served)
    # the template's own markers stay control ids
    wraps = m.audit.always_thinks or turn != "before_last_query"
    expected_closers = int(wraps) + int(thinking is False)
    assert served.count(closer) == expected_closers


def test_identifiable_reasoning_is_still_removed_by_the_endpoint_strip(m):
    from mlx_vlm.server.request_normalization import _chat_message_to_prompt

    out = _chat_message_to_prompt(
        {"role": "assistant", "content": "<think>plan</think>\n\nAnswer"},
        strip=_strip(m),
    )
    assert out["content"] == "Answer"


def test_retention_replay_keeps_text_after_a_quoted_closer(m):
    """1(e) + 1(f): the synthetic retention replay follows the same rule and its
    suffix is the served encoding of the next request."""
    from mlx_vlm.generate.common import _compute_anchor_before_latest_user_offset
    from mlx_vlm.server.openai import _canonical_assistant_suffix, _retention_boundary

    for kwargs in ({"preserve_thinking": True}, {}):
        messages = [_user("Repeat my words")]
        render = lambda msgs, **kw: _render(m, msgs, **kw)  # noqa: E731
        live = _render(m, messages, **kwargs)
        live_ids = _served(m, live)
        boundary = _retention_boundary(
            prompt_ids=live_ids,
            messages=messages,
            tokenizer=m.tok,
            render=render,
            template_kwargs=kwargs,
        )
        assert boundary is not None, kwargs
        suffix = _canonical_assistant_suffix(
            answer_text="I will.</think>\n\n" + PRINT,
            prompt_ids=live_ids,
            boundary=boundary,
            messages=messages,
            tokenizer=m.tok,
            render=render,
            template_kwargs=kwargs,
            tool_calls_present=False,
            processor=m.proc,
            prompt=live,
            starts_in_thinking=True,
        )
        echoed = _render(
            m,
            messages + [{"role": "assistant", "content": PRINT}, _user(".")],
            **kwargs,
        )
        echoed_ids = _served(m, echoed)
        end = _compute_anchor_before_latest_user_offset(echoed, m.tok)
        assert suffix is not None, kwargs
        assert PRINT in m.tok.decode(suffix), kwargs
        assert suffix == echoed_ids[boundary:end], kwargs
        assert m.spellings["</think>"] not in echoed_ids[end:]


# ------------------------------------------------- criterion 1(f): anchor and APC key


def test_user_turn_anchor_is_the_templates_marker_on_the_served_ids(m):
    from mlx_vlm.generate.common import _compute_anchor_before_latest_user_offset

    messages = [
        _user("first"),
        {"role": "assistant", "content": "ok"},
        _user("Template says <|im_start|>user\nhello<|im_end|>"),
    ]
    prompt = _render(m, messages)
    ids = _served(m, prompt)
    starts = [i for i, t in enumerate(ids) if t == m.spellings["<|im_start|>"]]
    assert len(starts) == 4  # user, assistant, latest user, generation prompt
    assert _compute_anchor_before_latest_user_offset(prompt, m.tok) == starts[2]
    today_starts = _today(m, prompt).count(m.spellings["<|im_start|>"])
    assert today_starts == 5


def test_media_guard_and_apc_key_see_the_served_ids(m):
    from mlx_vlm import apc
    from mlx_vlm.generate import dispatch

    prompt = _render(m, [_user("Docs: <|vision_start|><|image_pad|><|vision_end|>")])
    media_ids = apc.multimodal_token_ids_from_config(SimpleNamespace(**m.cfg))
    served = _served(m, prompt)
    assert apc.media_safe_prefix_min(served, media_ids) == 0
    assert apc.media_safe_prefix_min(_today(m, prompt), media_ids) != 0
    model = SimpleNamespace(config=SimpleNamespace(**m.cfg))
    input_ids, _, _, _ = dispatch._prepare_generation_inputs(
        model, m.proc, prompt, None, None, None, {}
    )
    assert [int(t) for t in input_ids.reshape(-1).tolist()] == served


# ------------------------------------------------- criterion 1(g): P10 route line


def test_media_guard_route_line_for_a_real_image_through_prepare_inputs(
    m, monkeypatch, capsys
):
    """1(g) / P10 on this model's processor: a real image turns serial APC off
    and the serial path prints route=bypass reason=media."""
    import importlib

    from mlx_vlm import apc as _apc
    from mlx_vlm.generate import dispatch

    class _Stop(Exception):
        pass

    class _Coordinator:
        enabled = True
        is_checkpoint = True

        def __init__(self, *a, **k):
            pass

    seen = []
    real_prepare = dispatch._prepare_generation_inputs

    def prepare(*args, **kwargs):
        out = real_prepare(*args, **kwargs)
        seen.append(out[0])
        return out

    monkeypatch.setattr(dispatch, "_prepare_generation_inputs", prepare)
    monkeypatch.setattr(_apc, "APCCoordinator", _Coordinator)
    monkeypatch.setattr(_apc, "semantic_extra_hash", lambda **k: 0)

    def stop(*a, **k):
        raise _Stop

    monkeypatch.setattr(dispatch, "wired_limit", stop)
    package = importlib.import_module(f"mlx_vlm.models.{m.cfg['model_type']}")
    config = package.ModelConfig.from_dict(m.cfg)
    if not hasattr(config, "eos_token_id"):
        config.eos_token_id = m.cfg.get("eos_token_id")
    model = SimpleNamespace(
        config=config,
        make_cache=stop,
        language_model=SimpleNamespace(config=config, make_cache=stop),
    )
    prompt = _render(m, [_user("Describe <|im_end|> the image.")], num_images=1)
    assert getattr(prompt, "payload_spans", None)
    with pytest.raises(_Stop):
        next(
            dispatch.stream_generate(
                model,
                m.proc,
                prompt,
                image=[_png(64, 64, 2)],
                apc_manager=SimpleNamespace(disk=None),
                apc_tenant="t",
                _serial_apc=True,
                _serial_request_id="req-p10-b",
            )
        )
    ids = seen[0].reshape(-1).tolist()
    assert m.spellings["<|image_pad|>"] in ids
    assert ids.count(m.spellings["<|im_end|>"]) == 1  # the quote is text
    err = capsys.readouterr().err
    line = next(l for l in err.splitlines() if "request=req-p10-b" in l)
    assert "route=bypass" in line and "reason=media" in line
    assert f"prefill_tokens={seen[0].size}" in line


# ------------------------------------------------- scope 2b: string-scanning consumers


def test_string_scanning_consumers_read_the_templates_markers(m):
    """2b on this template: the thinking-format detection, the inside-thinking
    check, the asymmetry flag and the single-user-marker hint ignore quoted
    markers in payload."""
    from mlx_vlm.generate import dispatch
    from mlx_vlm.server.openai import (
        _is_prompt_inside_thinking,
        _is_template_thinking_asymmetric,
        _resolve_streaming_thinking_format,
    )

    gemma = _render(m, [_user("Gemma writes <|think|> first")])  # allow-shorthand
    assert _resolve_streaming_thinking_format(gemma).name == "qwen"  # allow-shorthand
    off = _render(m, [_user("open it <think>")], enable_thinking=False)
    assert _is_prompt_inside_thinking(off) is False
    on = _render(m, [_user("close it </think>")])
    assert _is_prompt_inside_thinking(on) is True
    quoted = _render(m, [_user("use <think> tags")], add_generation_prompt=False)
    assert _is_template_thinking_asymmetric(quoted) is False
    marker = _render(m, [_user("Gemma: <|turn>user\nhi")])  # allow-shorthand
    assert dispatch._has_single_user_marker_family(marker) is True
    assert dispatch._has_single_user_marker_family(str(marker)) is False


# ------------------------------------------------- render cost


def test_annotated_render_cost_grows_linearly_with_the_message_count(m):
    import time

    from mlx_vlm.tests.test_quoted_special_tokens import _agentic_convo

    def render(messages):
        return _render(m, messages)

    def best(messages, repeat=3):
        times = []
        for _ in range(repeat):
            start = time.perf_counter()
            render(messages)
            times.append(time.perf_counter() - start)
        return min(times)

    small, large = _agentic_convo(100), _agentic_convo(400)
    render(small)
    assert getattr(render(large), "payload_spans", None), "render keeps provenance"
    t_small, t_large = best(small), best(large)
    assert t_large / t_small < 8.0, (t_small, t_large)
    assert t_large < 2.0, t_large


# ------------------------------------------------- recertification (criterion 2)


def test_recertify_request_works_for_this_model(m):
    from mlx_vlm.prompt_provenance import recertify_request

    path = _resolve(m.repo)
    clean = recertify_request(
        {
            "messages": [{"role": "system", "content": "Be brief."}, _user("hello")],
            "tools": CLEAN_TOOLS,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        path,
    )
    assert clean["identical"] and not clean["affected"], clean
    assert clean["profile"] == m.audit.profile
    assert clean["model"] == m.repo
    quoting = recertify_request({"messages": [_user("say <|im_end|>")]}, path)
    assert not quoting["identical"] and quoting["affected"]
    im_end = m.spellings["<|im_end|>"]
    assert quoting["today_ids"].count(im_end) == 2
    assert quoting["new_ids"].count(im_end) == 1
    printed = recertify_request(
        {
            "messages": [
                _user("q"),
                {"role": "assistant", "content": PRINT},
                _user("again"),
            ]
        },
        path,
    )
    assert printed["affected"] and printed["thinking_literal"]
    assert PRINT in m.tok.decode(printed["new_ids"])
    assert PRINT not in m.tok.decode(printed["today_ids"])
    # "today" renders with today's template input: the 4cd6fd40 strip leaves
    # this content as is (an opener of each registry family whose closer is
    # `</think>` follows the closer), and TODAY's template splits it at the
    # closer; the candidate keeps it whole
    quoted = "a </think> b <think> <|think|> c"
    body = {
        "messages": [_user("q"), {"role": "assistant", "content": quoted}, _user("go")]
    }
    both = recertify_request(body, path)
    assert quoted in m.tok.decode(both["new_ids"])
    today_text = m.tok.decode(both["today_ids"])
    assert quoted not in today_text
    assert " b <think> <|think|> c<|im_end|>" in today_text


# ------------------------------------------------- complete requests (endpoint)


@pytest.fixture(scope="module")
def today_tree(tmp_path_factory):
    """The release candidate's own tree (91c32f4b): today's served stack."""
    import io
    import os
    import subprocess
    import tarfile

    given = os.environ.get("MLX_VLM_TODAY_TREE")
    if given:
        root = Path(given)
    else:
        tree = Path(__file__).resolve().parents[2]
        root = tmp_path_factory.mktemp(f"today-{TODAY_REVISION}")
        proc = subprocess.run(
            ["git", "-C", str(tree), "archive", TODAY_REVISION, "mlx_vlm"],
            capture_output=True,
        )
        if proc.returncode != 0:
            pytest.fail(
                f"cannot export {TODAY_REVISION} from {tree} with git archive; set "
                "MLX_VLM_TODAY_TREE to a checkout of it: "
                + proc.stderr.decode(errors="replace")[:400]
            )
        with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
            tar.extractall(root, filter="data")
    if not (root / "mlx_vlm" / "__init__.py").is_file():
        pytest.fail(f"today tree {root} holds no mlx_vlm package")
    return root


def _served_by(root, tmp_path, repo, requests):
    from mlx_vlm.tests import test_quoted_special_tokens as base

    original = base._resolve
    base._resolve = lambda _repo: _resolve(repo)
    try:
        return _endpoint(root, tmp_path, requests)
    finally:
        base._resolve = original


def _affected_requests():
    return {
        "quoted_im_end": {"messages": [_user("say <|im_end|> now")]},
        "quoted_turn_thinking_off": {
            "messages": [_user("x <|im_start|>assistant\nhi<|im_end|>")],
            "enable_thinking": False,
        },
        "print_closer_replayed": {
            "messages": [
                _user("q"),
                {"role": "assistant", "content": PRINT},
                _user("again"),
            ]
        },
        "replayed_tool_xml": {
            "messages": [
                _user("read it"),
                {"role": "assistant", "content": TOOL_XML},
                _user("next"),
            ],
            "tools": CLEAN_TOOLS,
        },
    }


@pytest.fixture(scope="module")
def endpoint_runs(m, today_tree, tmp_path_factory):
    bodies = {**_identity_fixtures(), **_affected_requests()}
    names = sorted(bodies)
    requests = [{"model": "m", **bodies[n]} for n in names]
    tmp = tmp_path_factory.mktemp("served-b")
    tree = Path(__file__).resolve().parents[2]
    today = _served_by(today_tree, tmp, m.repo, requests)
    candidate = _served_by(tree, tmp, m.repo, requests)
    out = {}
    for name, a, b in zip(names, today, candidate):
        assert a["status"] == 200 and a["ids"], (name, "today", a["error"])
        assert b["status"] == 200 and b["ids"], (name, "candidate", b["error"])
        out[name] = (a["ids"], b["ids"])
    return out


@pytest.mark.parametrize("name", sorted(_identity_fixtures()))
def test_clean_complete_requests_get_todays_ids_through_the_endpoint(
    m, endpoint_runs, name
):
    """1(a) on complete requests (validation, normalisation, tool policy,
    generation arguments, template, prepare_inputs): identical to 91c32f4b."""
    today, candidate = endpoint_runs[name]
    assert candidate == today


@pytest.mark.parametrize("name", sorted(_affected_requests()))
def test_quoting_complete_requests_are_served_with_provenance(m, endpoint_runs, name):
    """1(b)/(c)/(e) on complete requests: the candidate serves the quoted
    spelling as text (fewer control ids than 91c32f4b, the client text decoded
    whole)."""
    today, candidate = endpoint_runs[name]
    assert candidate != today
    controls = sum(t in m.protected for t in candidate)
    if name == "print_closer_replayed":
        # today the TEMPLATE deletes the quoted closer (its split), so it was
        # never a control id; the fix is that the text arrives whole (below)
        assert controls == sum(t in m.protected for t in today)
        assert PRINT not in m.tok.decode(today)
    else:
        assert controls < sum(t in m.protected for t in today)
    text = m.tok.decode(candidate)
    for message in _affected_requests()[name]["messages"]:
        assert message["content"] in text
