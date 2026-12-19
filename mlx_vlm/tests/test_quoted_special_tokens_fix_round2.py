"""C461 scope 5, profile delivery fix round 2 (one item): the history
truncation of ``NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`` (fix round 1,
item 1) decides by which ORIGINAL content bytes survive the template's cut.

Fix round 1 judged a turn "kept whole" by searching the content in the text the
template keeps, which starts with the template's own ``<think></think>``: a
content starting with a quoted closer (``</think> tail``, ``</think>``) was
judged kept and stayed cut, its closer a control token. A leading inline block
was exempted even beside a separately supplied reasoning (then it is quoted
text, not the turn's reasoning), and an empty one supplies no reasoning at all.
Real tokenizer and template from the Hugging Face cache; no weights.
"""

import pytest

from mlx_vlm.tests.test_quoted_special_tokens_fix_round1 import (
    _assert_structure_is_the_neutral_requests,
    _template_render,
    _user,
)
from mlx_vlm.tests.test_quoted_special_tokens_text_models import (
    NVIDIA_NEMOTRON_3_5_LIGHTNING_30B_A3B_4BIT,
    _call,
    _check_payload,
    _expected_with_payloads,
    _load_stack,
    _render,
    _served,
)

CONTENTS = {
    "closer_at_start": "</think> tail",
    "closer_only": "</think>",
    "closer_at_start_padded": "  </think> tail\n",
    "empty_leading_block": "<think></think> tail",
    "inline_block": "<think>literal</think> rest",
}
# Without tool calls or separate reasoning the template does not cut content
# with one marker kind: it writes it whole (and, as for any content holding a
# marker, without its <think></think>; template control flow, left as today).
KEPT_BY_THE_TEMPLATE = {"closer_at_start", "closer_only", "closer_at_start_padded"}


_CLOSER = "</think>"
_HISTORY_TURN_OPENING = "<|im_start|>assistant\n<think></think>"


def _check_closer_payload(m, prompt):
    """Criterion 1(b) for a content that is exactly ``</think>``: the
    occurrence-based ``_check_payload`` would also take the template's own
    closers for payload, so the one client closer is placed exactly -- right
    after the template's ``<think></think>`` that opens the (first) history
    turn."""
    text = str(prompt)
    opening = text.find(_HISTORY_TURN_OPENING)
    assert opening >= 0, text[-300:]
    start = opening + len(_HISTORY_TURN_OPENING)
    assert text.startswith(_CLOSER, start), text[start - 40 : start + 40]
    expected, runs = _expected_with_payloads(m, text, [(start, start + len(_CLOSER))])
    served = _served(m, prompt)
    problems = []
    if served != expected:
        problems.append("ids differ from the oracle")
    if any(m.protected.intersection(served[r0:r1]) for r0, r1 in runs):
        problems.append("protected id inside the payload run")
    return problems


@pytest.fixture
def thinking_model():  # NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit
    return _load_stack(NVIDIA_NEMOTRON_3_5_LIGHTNING_30B_A3B_4BIT)


def _history(content, *, with_call, reasoning):
    turn = _call(content=content) if with_call else {"role": "assistant"}
    turn = {**turn, "content": content}
    if reasoning:
        turn["reasoning_content"] = "analysis"
    messages = [_user("q"), turn]
    if with_call:
        messages.append({"role": "tool", "content": "r"})
    return messages + [_user("again")]


def _quoting_cases():
    for name in sorted(CONTENTS):
        for with_call in (False, True):
            for reasoning in (False, True):
                if name == "inline_block" and not reasoning:
                    continue  # the turn's reasoning: the control test below
                yield pytest.param(
                    name,
                    with_call,
                    reasoning,
                    id=f"{name}-{'call' if with_call else 'text'}-"
                    f"{'reasoning' if reasoning else 'no-reasoning'}",
                )


@pytest.mark.parametrize("name,with_call,reasoning", list(_quoting_cases()))
def test_fix2_history_turn_keeps_every_original_byte(
    thinking_model, name, with_call, reasoning
):
    """Fix round 2: a quoted marker at the very start of a history turn's
    content, a leading block beside separate reasoning, or an empty leading
    block no longer leaves the turn cut: the content reaches the model whole,
    as text, with the template's own structure; separate reasoning is still
    truncated."""
    m = thinking_model
    content = CONTENTS[name]
    messages = _history(content, with_call=with_call, reasoning=reasoning)
    prompt = _render(m, messages)
    core = content.strip()
    assert core in str(prompt), str(prompt)[-300:]
    assert "analysis" not in str(prompt)
    if core == _CLOSER and (with_call or reasoning):
        problems = _check_closer_payload(m, prompt)
    else:
        problems, _, _ = _check_payload(m, prompt, core)
    assert not problems, problems
    if name in KEPT_BY_THE_TEMPLATE and not with_call and not reasoning:
        assert str(prompt) == _template_render(m, messages)
    else:
        _assert_structure_is_the_neutral_requests(m, prompt, messages, core)


@pytest.mark.parametrize("with_call", [False, True], ids=["text", "call"])
def test_fix2_a_leading_block_that_is_the_reasoning_is_still_truncated(
    thinking_model, with_call
):
    """Fix round 2 control: with no separate reasoning, a single non-empty
    leading ``<think>...</think>`` block is the turn's reasoning; the template
    truncates it exactly as today and the preparer leaves the request alone."""
    from mlx_vlm import prompt_provenance as pp

    m = thinking_model
    messages = _history(CONTENTS["inline_block"], with_call=with_call, reasoning=False)
    got, restores = pp.prepare_render(
        messages, template_processor=m.proc, processor=m.proc, template_kwargs={}
    )
    assert got is messages and restores == ()
    prompt = _render(m, messages)
    assert str(prompt) == _template_render(m, messages)
    assert "literal" not in str(prompt)


def test_fix2_a_closer_the_template_keeps_is_left_alone(thinking_model):
    """Fix round 2 control: without tool calls and without separate reasoning
    the template does not cut ``</think> tail`` (one marker kind): the request
    is not prepared and renders as today."""
    from mlx_vlm import prompt_provenance as pp

    m = thinking_model
    messages = _history("</think> tail", with_call=False, reasoning=False)
    got, restores = pp.prepare_render(
        messages, template_processor=m.proc, processor=m.proc, template_kwargs={}
    )
    assert got is messages and restores == ()
    assert str(_render(m, messages)) == _template_render(m, messages)
