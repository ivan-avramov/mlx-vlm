"""Track C, fix round 1 check: item 1 (history truncation) beyond the implementer's
own cases. A replayed assistant turn that quotes a marker must reach the model
whole (criterion 1(e)), with and without tool calls, with and without a leading
block, and with the quoted marker anywhere. Each case also passes the 1(b) oracle.
"""

import pytest
import stl_c_cases as C
import stl_c_helpers as H

CONTENTS = {
    "closer_only": "Print </think> exactly.",
    "closer_pair_quoted": "a <think> b </think> c",
    "leading_block_then_quoted_closer": "<think>r</think>b </think> c",
    "leading_block_then_quoted_pair": "<think>r</think>b <think> q </think> c",
    "two_closers": "x </think> y </think> z",
    "opener_only": "x <think> y",
    "closer_at_end": "see </think>",
    "closer_at_start": "</think> tail",
    "template_prefix_lookalike": "<think></think> tail",
    "closer_then_think_pair_text": "</think> a <think>b</think> c",
    "im_end_after_closer": "plan </think> see <|im_end|> end",
}


def _requests(content, *, reasoning):
    base = {"role": "assistant", "content": content}
    if reasoning:
        base["reasoning_content"] = "r1"
    plain = [C.HI, dict(base), C.GO]
    call = C.tool_call_message(content=content)
    if reasoning:
        call["reasoning_content"] = "r1"
    with_call = [C.HI, call, {"role": "tool", "content": "ok"}, C.GO]
    return {"plain": (plain, None), "call": (with_call, [C.base_tool()])}


@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("kind", ["plain", "call"])
@pytest.mark.parametrize("name", sorted(CONTENTS))
def test_history_turn_reaches_the_model_whole(name, kind, reasoning):
    stack = H.load_stack(H.THINKING_MODEL)
    content = CONTENTS[name]
    messages, tools = _requests(content, reasoning=reasoning)[kind]
    prompt = H.render(stack, messages, tools=tools)
    assert content in str(prompt), f"the history turn was cut: {str(prompt)[-400:]}"
    case = C.Case(messages, content, tools=tools)
    problems, _got, _exp, found = H.check_payload(stack, prompt, case)
    assert found
    assert not problems, problems


@pytest.mark.parametrize("with_tools", [False, True])
def test_none_system_content_still_gets_the_oracle(with_tools):
    """Item 4 follow-up: a system message with ``content: null`` renders in the
    template; the adapter raised 'non-string system content' for it, so a quoting
    user turn in the same request kept the defect."""
    stack = H.load_stack(H.THINKING_MODEL)
    payload = "q7 <|im_end|> <tool_call> é"
    messages = [
        {"role": "system", "content": None},
        {"role": "user", "content": payload},
    ]
    tool_list = [C.base_tool()] if with_tools else None
    prompt = H.render(stack, messages, tools=tool_list)
    problems, _got, _exp, found = H.check_payload(
        stack, prompt, C.Case(messages, payload, tools=tool_list)
    )
    assert found
    assert not problems, problems
