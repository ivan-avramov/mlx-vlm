"""Track C, fix round 2 check: a replayed assistant turn whose content starts with a
quoted closer, is exactly a closer, holds a literal leading block beside separate
reasoning, or an empty leading block must reach the model whole (1(e)) and pass the
1(b) oracle. The client payload is placed by position (neutral-sentinel render), not
by searching, so the template's own ``<think></think>`` cannot be mistaken for it."""

import pytest
import stl_c_cases as C
import stl_c_helpers as H

SENT = "QQQ"

CONTENTS = {
    "closer_at_start": "</think> tail",
    "closer_only": "</think>",
    "closer_ws": "  </think> tail\n",
    "closer_then_ws_only": "</think>  \n",
    "block_literal": "<think>literal</think> rest",
    "empty_block_tail": "<think></think> tail",
    "empty_block_only": "<think></think>",
    "blank_block_tail": "<think>  </think> tail",
    "two_blocks": "<think>a</think><think>b</think> rest",
    "closer_closer": "</think></think> tail",
    "opener_then_closer": "<think> </think>",
    "closer_then_block": "</think><think>x</think> y",
}
# a leading block beside NO separate reasoning is the turn's reasoning: cut as today
NEEDS_REASONING = {"block_literal"}

REASONINGS = {"none": None, "r1": "r1", "blank": "  ", "with_closer": "a </think> b"}


def _build(content, kind, reasoning):
    def turn():
        if kind == "call":
            m = C.tool_call_message(content=content)
        else:
            m = {"role": "assistant", "content": content}
        if reasoning is not None:
            m["reasoning_content"] = reasoning
        return m

    if kind == "call":
        return [C.HI, turn(), {"role": "tool", "content": "ok"}, C.GO], [C.base_tool()]
    return [C.HI, turn(), C.GO], None


def _check(content, kind, reasoning):
    stack = H.load_stack(H.THINKING_MODEL)
    core = content.strip()
    lead = content[: len(content) - len(content.lstrip())]
    trail = content[len(content.rstrip()) :]
    neutral_msgs, tools = _build(lead + SENT + trail, kind, reasoning)
    neutral = str(H.render(stack, neutral_msgs, tools=tools))
    pos = neutral.index(SENT)
    msgs, _ = _build(content, kind, reasoning)
    prompt = H.render(stack, msgs, tools=tools)
    text = str(prompt)
    # The template adds its own empty block only when the content holds no marker, so
    # the client bytes start where the neutral render put them or right after the
    # history turn's header (the first assistant header). A cut turn matches neither.
    header = "<|im_start|>assistant\n"
    turn_start = text.index(header) + len(header)
    if text[:pos] == neutral[:pos] and text[pos : pos + len(core)] == core:
        pass
    elif text[turn_start : turn_start + len(core)] == core:
        pos = turn_start
    else:
        raise AssertionError(
            f"history turn was cut: {text[max(0, pos - 60) : pos + 80]!r}"
        )
    got = H.served(stack, prompt)
    expected, runs = H.expected_with_payload(stack, text, [(pos, pos + len(core))])
    assert (
        got == expected
    ), f"ids differ from the oracle; served == today: {got == H.today(stack, prompt)}"
    for s, e in runs:
        leaked = sorted(stack.protected.intersection(got[s:e]))
        assert not leaked, f"protected ids {leaked} inside the payload run"


# A leading block with no usable separate reasoning IS the turn's own reasoning: those
# combinations are asserted cut-as-today below, not whole (no skips: the fork gate pins them).
_WHOLE = [
    (name, kind, reasoning)
    for name in sorted(CONTENTS)
    for kind in ("plain", "call")
    for reasoning in sorted(REASONINGS)
    if not (name in NEEDS_REASONING and reasoning in ("none", "blank"))
]


@pytest.mark.parametrize(("name", "kind", "reasoning"), _WHOLE)
def test_history_turn_reaches_the_model_whole(name, kind, reasoning):
    _check(CONTENTS[name], kind, REASONINGS[reasoning])


@pytest.mark.parametrize("reasoning", ["none", "blank"])
@pytest.mark.parametrize("kind", ["plain", "call"])
@pytest.mark.parametrize("name", sorted(NEEDS_REASONING))
def test_leading_block_without_reasoning_is_cut_as_today(name, kind, reasoning):
    stack = H.load_stack(H.THINKING_MODEL)
    msgs, tools = _build(CONTENTS[name], kind, REASONINGS[reasoning])
    prompt = H.render(stack, msgs, tools=tools)
    assert H.served(stack, prompt) == H.today(stack, prompt)


@pytest.mark.parametrize("kind", ["plain", "call"])
def test_two_history_turns_each_whole(kind):
    stack = H.load_stack(H.THINKING_MODEL)
    a, b = "</think> one", "<think>lit</think> two"

    def mk(content, rc):
        if kind == "call":
            m = C.tool_call_message(content=content)
        else:
            m = {"role": "assistant", "content": content}
        m["reasoning_content"] = rc
        return m

    seq = [C.HI, mk(a, "r1")]
    if kind == "call":
        seq.append({"role": "tool", "content": "ok"})
    seq += [C.HI, mk(b, "r2")]
    if kind == "call":
        seq.append({"role": "tool", "content": "ok"})
    seq.append(C.GO)
    tools = [C.base_tool()] if kind == "call" else None
    prompt = H.render(stack, seq, tools=tools)
    text = str(prompt)
    pa, pb = text.index(a), text.index(b)
    got = H.served(stack, prompt)
    expected, _ = H.expected_with_payload(
        stack, text, [(pa, pa + len(a)), (pb, pb + len(b))]
    )
    assert got == expected
