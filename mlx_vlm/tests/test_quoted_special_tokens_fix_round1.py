"""C461 scope 5, profile delivery fix round 1 (panel round 1 of 3).

One test (or a small group) per item of the round's brief, each on the REAL
tokenizer, chat template and processor of the model named, from the Hugging
Face cache (no weights). A missing model directory fails the test.

* Item 1: ``NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit``'s
  history truncation no longer cuts a replayed assistant turn at a quoted
  ``<think>`` / ``</think>``; identifiable reasoning is still truncated, and a
  clean request renders as today.
* Item 2: the think-split preparer of
  ``Qwen3.6-27B-Opus-Distill-OptiQ-4bit`` and ``Ornith-1.0-35B-mlx-uniform-4bit``
  reads content the way the render does, a media part being a boundary.
* Item 3: an absent processor matches only the bare-tokenizer profiles.
* Item 4: the text-model adapters mirror the template on shapes
  the template renders (no fallback to today's encoding).
* Item 5: ``_jsequence`` is Jinja's ``sequence`` test; the Nemotron  # allow-shorthand
  ``tool_calls`` gate is Jinja's ``iterable`` test, as in the template.
"""

import pytest

from mlx_vlm.tests.test_quoted_special_tokens import _load_stack as _load_vlm_stack
from mlx_vlm.tests.test_quoted_special_tokens_text_models import (
    NVIDIA_NEMOTRON_3_5_LIGHTNING_30B_A3B_4BIT,
    QWEN2_5_1_5B_INSTRUCT_4BIT,
    _call,
    _check_payload,
    _load_stack,
    _render,
    _served,
    _today,
)

OPUS_DISTILL_REPO = "caslca/Qwen3.6-27B-Opus-Distill-OptiQ-4bit"
UNIFORM_MOE_REPO = "caslca/Ornith-1.0-35B-mlx-uniform-4bit"
PRINT = "Print </think> exactly."


@pytest.fixture
def thinking_model():  # NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit
    return _load_stack(NVIDIA_NEMOTRON_3_5_LIGHTNING_30B_A3B_4BIT)


@pytest.fixture
def task_model():  # Qwen2.5-1.5B-Instruct-4bit
    return _load_stack(QWEN2_5_1_5B_INSTRUCT_4BIT)


def _template_render(m, messages, *, add_generation_prompt=True, **kwargs):
    """TODAY's render: the template itself on the messages the endpoint hands
    it, without any profile preparation."""
    hf = _render(
        m,
        messages,
        add_generation_prompt=add_generation_prompt,
        return_messages=True,
        **kwargs,
    )
    owner = m.proc if hasattr(m.proc, "apply_chat_template") else m.tok
    return owner.apply_chat_template(
        hf, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs
    )


def _user(text):
    return {"role": "user", "content": text}


# ------------------------------------------------------------------ item 1


def _control(m, ids):
    return [t for t in ids if t in m.protected]


def _neutral(value, quoted):
    if isinstance(value, str):
        return value.replace(quoted, "plain words here")
    if isinstance(value, dict):
        return {k: _neutral(v, quoted) for k, v in value.items()}
    if isinstance(value, list):
        return [_neutral(v, quoted) for v in value]
    return value


def _assert_structure_is_the_neutral_requests(m, prompt, messages, quoted):
    """The served control ids are those of the same request with the quote
    replaced by neutral words: the template's own structure (its history
    ``<think></think>`` marker included), no id from the quote."""
    neutral = _render(m, _neutral(messages, quoted))
    assert _control(m, _served(m, prompt)) == _control(m, _served(m, neutral))


def test_item1_thinking_model_no_call_history_turn_keeps_text_after_a_quoted_closer(
    thinking_model,
):
    """Item 1, the branch without tool calls: a replayed turn
    with separate reasoning and content ``Print </think> exactly.`` before the
    last user query. The template's truncation dropped ``Print </think>`` (it
    cuts at the LAST closer); now the reasoning is still dropped, the template
    still writes its ``<think></think>`` history marker, and the content
    reaches the model whole, as text."""
    m = thinking_model
    messages = [
        _user("q"),
        {"role": "assistant", "content": PRINT, "reasoning_content": "analysis"},
        _user("again"),
    ]
    today = _template_render(m, messages)
    assert "<|im_start|>assistant\n<think></think> exactly.<|im_end|>" in today
    prompt = _render(m, messages)
    assert "analysis" not in str(prompt)  # identifiable reasoning: truncated
    # every other byte is today's
    assert str(prompt) == today.replace(
        "<think></think> exactly.<|im_end|>", f"<think></think>{PRINT}<|im_end|>"
    )
    problems, _, _ = _check_payload(m, prompt, PRINT)
    assert not problems, problems
    _assert_structure_is_the_neutral_requests(m, prompt, messages, PRINT)


def test_item1_thinking_model_no_call_history_turn_quoting_both_markers(
    thinking_model,
):
    """Item 1, no tool calls, both markers quoted and no separate reasoning:
    the cut at the last closer used to keep `` tags.`` only."""
    m = thinking_model
    text = "Use <think> and </think> tags."
    messages = [_user("q"), {"role": "assistant", "content": text}, _user("again")]
    today = _template_render(m, messages)
    assert "<|im_start|>assistant\n<think></think> tags.<|im_end|>" in today
    prompt = _render(m, messages)
    assert str(prompt) == today.replace(
        "<think></think> tags.<|im_end|>", f"<think></think>{text}<|im_end|>"
    )
    problems, _, _ = _check_payload(m, prompt, text)
    assert not problems, problems
    _assert_structure_is_the_neutral_requests(m, prompt, messages, text)


@pytest.mark.parametrize(
    "content,cut",
    [
        (PRINT, " exactly."),  # cut after the closer
        ("pre <think> post", "pre "),  # cut before the opener
    ],
    ids=["closer", "opener"],
)
@pytest.mark.parametrize("reasoning", [None, "r"], ids=["no-reasoning", "reasoning"])
def test_item1_thinking_model_tool_call_history_turn_keeps_quoted_markers(
    thinking_model, content, cut, reasoning
):
    """Item 1, the branch with tool calls (separate reasoning or not): the
    template cut a history turn's content at a quoted closer (after it) or a
    quoted opener (before it); the content now reaches the model whole."""
    m = thinking_model
    call = _call(content=content)
    if reasoning is not None:
        call["reasoning_content"] = reasoning
        if cut == "pre ":  # after the template's own closer: whole today
            cut = content
    messages = [_user("q"), call, {"role": "tool", "content": "r"}, _user("again")]
    today = _template_render(m, messages)
    assert f"<|im_start|>assistant\n<think></think>{cut}\n<tool_call>" in today
    prompt = _render(m, messages)
    assert str(prompt) == today.replace(
        f"<think></think>{cut}\n<tool_call>", f"<think></think>{content}\n<tool_call>"
    )
    problems, _, _ = _check_payload(m, prompt, content)
    assert not problems, problems
    _assert_structure_is_the_neutral_requests(m, prompt, messages, content)


def test_item1_thinking_model_other_history_turns_render_as_today(thinking_model):
    """Item 1: in a request with one affected turn, every other history turn
    -- separate reasoning, a single leading thinking block, tool calls, clean
    text -- keeps the template's truncation byte for byte; only the affected
    turn's content changes (whole instead of cut)."""
    m = thinking_model
    messages = [
        {"role": "system", "content": "sys"},
        _user("a"),
        {**_call(content="first"), "reasoning_content": "r1"},
        {"role": "tool", "content": "res"},
        {"role": "assistant", "content": "<think>plan</think>\nsecond"},
        _user("b"),
        {"role": "assistant", "content": PRINT, "reasoning_content": "r2"},
        _user("c"),
        {"role": "assistant", "content": "plain"},
        _user("d"),
    ]
    today = _template_render(m, messages)
    prompt = _render(m, messages)
    for gone in ("r1", "r2", "plan"):
        assert gone not in str(prompt)
    assert str(prompt) == today.replace(
        "<think></think> exactly.<|im_end|>", f"<think></think>{PRINT}<|im_end|>"
    )
    problems, _, _ = _check_payload(m, prompt, PRINT)
    assert not problems, problems
    _assert_structure_is_the_neutral_requests(m, prompt, messages, PRINT)


def test_item1_thinking_model_identifiable_reasoning_and_clean_requests_are_unchanged(
    thinking_model,
):
    """Item 1: the preparer leaves alone (the same messages, nothing to put
    back) every request whose history truncation consumes no client text:
    clean history with separate reasoning, a single leading thinking block (the
    template's own split), a quoted closer the template keeps whole, a quoted
    closer after the last user query (not truncated), truncation turned off."""
    from mlx_vlm import prompt_provenance as pp

    m = thinking_model
    cases = [
        (
            [
                _user("q"),
                {"role": "assistant", "content": "A", "reasoning_content": "r"},
                _user("go"),
            ],
            {},
        ),
        (
            [
                _user("q"),
                {"role": "assistant", "content": "<think>plan</think>Kept"},
                _user("go"),
            ],
            {},
        ),
        ([_user("q"), {"role": "assistant", "content": PRINT}, _user("go")], {}),
        ([_user("q"), {"role": "assistant", "content": PRINT}], {}),
        (
            [_user("q"), _call(content=PRINT), {"role": "tool", "content": "r"}],
            {},
        ),
        (
            [_user("q"), _call(content=PRINT), _user("go")],
            {"truncate_history_thinking": False},
        ),
    ]
    for messages, kwargs in cases:
        got, restores = pp.prepare_render(
            messages,
            template_processor=m.proc,
            processor=m.proc,
            template_kwargs=kwargs,
        )
        assert got is messages and restores == (), messages
        assert str(_render(m, messages, **kwargs)) == _template_render(
            m, messages, **kwargs
        )


def test_item1_thinking_model_sentinels_never_leave_the_render(thinking_model):
    """Item 1: the sentinel the template sees never reaches the caller -- not
    in the messages ``prepare_render_messages`` returns, not in a tokenized
    render (which is today's), and not when the prepared render cannot be
    annotated (then the request is rendered as sent: today's render)."""
    from unittest.mock import patch

    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    m = thinking_model
    messages = [
        _user("q"),
        {"role": "assistant", "content": PRINT, "reasoning_content": "analysis"},
        _user("again"),
    ]
    prepared, restores = pp.prepare_render(
        messages, template_processor=m.proc, processor=m.proc, template_kwargs={}
    )
    assert [text for _, text in restores] == [PRINT]
    assert messages[1]["content"] == PRINT  # the caller's messages unchanged
    assert (
        pp.prepare_render_messages(
            messages, template_processor=m.proc, processor=m.proc, template_kwargs={}
        )
        is messages
    )
    today = _template_render(m, messages)
    ids = get_chat_template(m.proc, messages, True, tokenize=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    assert list(ids) == m.tok(today, add_special_tokens=False)["input_ids"]

    def differs(*args, **kwargs):
        raise pp._Unsupported("probe")

    key = pp.NVIDIA_NEMOTRON_3_5_LIGHTNING_30B_A3B_4BIT_PROFILE.adapter
    with patch.dict(pp._ADAPTERS, {key: differs}):
        prompt = get_chat_template(m.proc, messages, True)
    assert str(prompt) == today
    assert "\U000f0000" not in str(prompt)


def test_item1_thinking_model_todays_render_keeps_the_cut(thinking_model):
    """Item 1: ``todays_render`` (recertification's "today" side) is the
    template's own render, cut included."""
    from mlx_vlm import prompt_provenance as pp

    m = thinking_model
    messages = [
        _user("q"),
        {"role": "assistant", "content": PRINT, "reasoning_content": "analysis"},
        _user("again"),
    ]
    with pp.todays_render():
        assert str(_render(m, messages)) == _template_render(m, messages)


# ------------------------------------------------------------------ item 2


@pytest.mark.parametrize(
    "repo", [OPUS_DISTILL_REPO, UNIFORM_MOE_REPO], ids=lambda r: r.split("/")[1]
)
def test_item2_think_split_preparer_sees_a_media_part_as_a_boundary(repo):
    """Item 2: parts ``"<thi"``, an image, ``"nk>Example</think> rest"``
    hold no contiguous opener in the render. The preparer used to inspect the
    text parts joined without the image, see one leading thinking block and
    leave the message to the template's split (which dropped the image slot
    and ``Example`` / moved them into reasoning). It now inspects the content
    as the render writes it, so the message is prepared and renders whole."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    m = _load_vlm_stack(repo)
    parts = [
        {"type": "text", "text": "<thi"},
        {"type": "image"},
        {"type": "text", "text": "nk>Example</think> rest"},
    ]
    messages = [_user("q"), {"role": "assistant", "content": parts}, _user("go")]
    prepared = pp.prepare_render_messages(
        messages, template_processor=m.proc, processor=m.proc, template_kwargs={}
    )
    assert prepared is not messages
    assert prepared[1]["reasoning_content"] == ""
    prompt = get_chat_template(m.proc, messages, True)
    whole = "<thi<|vision_start|><|image_pad|><|vision_end|>nk>Example</think> rest"
    assert whole in str(prompt)
    assert pp.has_provenance(prompt)
    # the image block between the two text parts is media
    block = "<|vision_start|><|image_pad|><|vision_end|>"
    start = str(prompt).index(whole) + len("<thi")
    media = [tuple(s) for s in getattr(prompt, "media_spans", ())]
    assert (start, start + len(block)) in media


# ------------------------------------------------------------------ item 3


def test_item3_an_absent_processor_misses_a_profile_audited_with_one():
    """Item 3: ``_mismatches`` compares the processor fingerprint
    exactly, ``None`` included. A profile audited with a processor
    (``Qwen3.6-27B-Opus-Distill-OptiQ-4bit``) used to match its template and
    tokenizer with no processor at all, and its message rewrite applied."""
    from mlx_vlm import prompt_provenance as pp

    m = _load_vlm_stack(OPUS_DISTILL_REPO)
    template = m.proc.chat_template
    assert pp.match_profile(template, m.tok, m.proc) is pp.OPUS_DISTILL_PROFILE
    assert pp.match_profile(template, m.tok, None) is None
    assert "processor" in pp._mismatches(pp.OPUS_DISTILL_PROFILE, template, m.tok, None)
    messages = [_user("q"), {"role": "assistant", "content": PRINT}, _user("go")]
    assert (
        pp.prepare_render_messages(
            messages, template_processor=m.proc, processor=None, template_kwargs={}
        )
        is messages
    )


@pytest.mark.parametrize(
    "repo",
    [NVIDIA_NEMOTRON_3_5_LIGHTNING_30B_A3B_4BIT, QWEN2_5_1_5B_INSTRUCT_4BIT],
    ids=lambda r: r.split("/")[1],
)
def test_item3_bare_tokenizer_profiles_accept_an_absent_processor(repo):
    """Item 3: the bare-tokenizer profiles (processor key ``None``) still match
    the loaded tokenizer, given as the processor or absent."""
    from mlx_vlm import prompt_provenance as pp

    m = _load_stack(repo)
    template = pp._template_of(m.proc, m.tok)
    profile = pp.match_profile(template, m.tok, m.proc)
    assert profile is not None and profile.processor_sha256 is None
    assert pp.match_profile(template, m.tok, None) is profile


# ------------------------------------------------------------------ item 4


@pytest.mark.parametrize("parameters", [True, ["path"], "object", None])
def test_item4_thinking_model_tool_with_non_mapping_parameters_is_annotated(
    thinking_model, parameters
):
    """Item 4: the template writes an empty ``<parameters>``
    block for a tool whose ``parameters`` is not a mapping; the adapter used to
    raise, so the request fell back to today's encoding."""
    from mlx_vlm import prompt_provenance as pp

    m = thinking_model
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": parameters},
        }
    ]
    prompt = _render(m, [_user("say <|im_end|>")], tools=tools)
    assert "\n<parameters>\n</parameters>" in str(prompt)
    assert pp.has_provenance(prompt)
    problems, _, _ = _check_payload(m, prompt, "say <|im_end|>")
    assert not problems, problems


@pytest.mark.parametrize("history", [False, True], ids=["last", "history"])
@pytest.mark.parametrize("with_call", [False, True], ids=["text", "call"])
def test_item4_thinking_model_non_string_assistant_content_is_annotated(
    thinking_model, history, with_call
):
    """Item 4: a list-valued assistant content -- the template passes it
    through (``| string`` where it writes it, nothing in the tool-call branch);
    the adapter used to raise."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    m = thinking_model
    content = [{"type": "text", "text": "x <|im_end|> y"}]
    assistant = _call(content=content) if with_call else {"role": "assistant"}
    assistant = {**assistant, "content": content}
    messages = [_user("q"), assistant]
    if with_call:
        messages.append({"role": "tool", "content": "r"})
    if history:
        messages.append(_user("again"))
    prompt = get_chat_template(m.proc, messages, True)
    assert str(prompt) == m.tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert pp.has_provenance(prompt)
    # the tool-call branch writes no non-string content; elsewhere it is text
    quoted = [] if with_call else ["x <|im_end|> y"]
    for text in quoted:
        problems, _, _ = _check_payload(m, prompt, text)
        assert not problems, (text, problems)
    im_end = m.spellings["<|im_end|>"]
    assert _served(m, prompt).count(im_end) == str(prompt).count("<|im_end|>") - len(
        quoted
    )
    assert _today(m, prompt).count(im_end) == str(prompt).count("<|im_end|>")


@pytest.mark.parametrize("quoting", ["user", "tool"])
def test_item4_thinking_model_non_string_user_and_tool_content_is_annotated(
    thinking_model, quoting
):
    """Item 4: the template writes user / system content through ``| string``
    and a tool result as ``{{ message.content }}``; the adapter used to raise
    on a non-string value."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    m = thinking_model
    text = f"{quoting[0]} <|im_end|>"
    parts = {
        q: [{"type": "text", "text": text if q == quoting else q}]
        for q in ("user", "tool")
    }
    messages = [
        _user(parts["user"]),
        _call(),
        {"role": "tool", "content": parts["tool"]},
    ]
    prompt = get_chat_template(m.proc, messages, True)
    assert str(prompt) == m.tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert pp.has_provenance(prompt)
    problems, _, _ = _check_payload(m, prompt, text)
    assert not problems, problems


def test_item4_task_model_list_valued_tool_result_is_annotated(task_model):
    """Item 4: the Qwen2.5-1.5B-Instruct-4bit template writes a tool
    result as ``{{ message.content }}`` (a list is stringified); the adapter
    used to raise, and the quoted ``<|im_end|>`` stayed a control token."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    m = task_model
    messages = [
        _user("q"),
        _call(),
        {"role": "tool", "content": [{"type": "text", "text": "t <|im_end|>"}]},
    ]
    prompt = get_chat_template(m.proc, messages, True)
    assert str(prompt) == m.tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert pp.has_provenance(prompt)
    problems, _, _ = _check_payload(m, prompt, "t <|im_end|>")
    assert not problems, problems


def test_item4_task_model_non_string_system_with_tools_and_call_name(task_model):
    """Item 4: with tools the Qwen2.5-1.5B-Instruct-4bit template writes the
    leading system content and a tool-call name through ``{{ }}`` (any value
    is stringified); the adapter used to raise on a non-string."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    m = task_model
    call = _call()
    call["tool_calls"][0]["function"]["name"] = 7
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "s <|im_end|>"}]},
        _user("q"),
        call,
    ]
    # keys in the order get_chat_template sorts tool schemas to
    tools = [{"function": {"name": "f"}, "type": "function"}]
    prompt = get_chat_template(m.proc, messages, True, tools=tools)
    assert str(prompt) == m.tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, tools=tools
    )
    assert pp.has_provenance(prompt)
    problems, _, _ = _check_payload(m, prompt, "s <|im_end|>")
    assert not problems, problems


# ------------------------------------------------------------------ item 5


def test_item5_jsequence_is_jinjas_sequence_test():
    """Item 5: ``_jsequence`` agrees with Jinja's own ``sequence`` test
    on every shape. NOTE: Jinja's ``sequence`` is TRUE for a mapping (jinja2
    3.1.6, ``tests.test_sequence``: ``len`` and ``__getitem__``), so the
    finding's premise does not hold and the helper is unchanged; its callers
    test ``mapping`` first, exactly as the template does."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    from mlx_vlm import prompt_provenance as pp

    probe = _compile_jinja_template("{{ x is sequence }}")
    for value in ({}, {"a": 1}, [], [1], (1,), "", "ab", 0, 1.5, None, True):
        jinja = probe.render(x=value) == "True"
        assert pp._jsequence(value) is jinja, value


@pytest.mark.parametrize("calls", [{"a": 1}, "xy"], ids=["mapping", "string"])
def test_item5_thinking_model_tool_calls_gate_is_jinjas_iterable_test(
    thinking_model, calls
):
    """Item 5: the template gates the tool-call
    branch on ``tool_calls is iterable`` and iterates it (a mapping's keys, a
    string's characters); the adapter used ``_jsequence`` and raised for both,
    falling back to today's encoding."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    m = thinking_model
    messages = [
        _user("q"),
        {"role": "assistant", "content": "c", "tool_calls": calls},
        _user("say <|im_end|>"),
    ]
    prompt = get_chat_template(m.proc, messages, True)
    assert str(prompt) == m.tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert pp.has_provenance(prompt)
    problems, _, _ = _check_payload(m, prompt, "say <|im_end|>")
    assert not problems, problems
