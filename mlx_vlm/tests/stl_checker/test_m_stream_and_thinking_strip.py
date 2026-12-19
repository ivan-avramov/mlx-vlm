"""Delivery 2: streaming requests, and the exact scope of the thinking strip.

CLASS: candidate-defect hunt / interface-free restatements of spec scope 1 and 3.
"""

import pytest
import stl_cases as C
import stl_cases_endpoints as E
import stl_helpers as H

from .test_b_quoted_payloads import REP, SENT


@pytest.mark.parametrize("endpoint", ["chat", "anthropic", "responses"])
def test_streaming_requests_keep_quoted_tokens_text(v, endpoint):
    """Spec scope 3: every route, streaming included."""
    failures = []
    for slot in ("user", "tool_result", "assistant_content", "tool_call_key"):
        if slot not in E.ENDPOINT_SLOTS[endpoint]:
            continue
        for tok in REP[:5]:
            payload = f"a {tok} b"
            body = E.CONVERSATION[endpoint](C.slot_values(slot, payload))
            twin_body = E.CONVERSATION[endpoint](C.slot_values(slot, f"a {SENT} b"))
            body["stream"] = twin_body["stream"] = True
            try:
                real, twin, want = H.served_and_oracle(
                    v, endpoint, body, twin_body, [(SENT, tok)]
                )
            except H.PreprocessError as exc:
                failures.append(f"{slot}/{tok}: {exc}")
                continue
            if real.ids != want:
                failures.append(f"{slot}/{tok}: {H.describe_leak(v, real.ids, want)}")
    assert not failures, "\n".join(failures[:6])


@pytest.mark.parametrize(
    "content, expect",
    [
        ("Print </think> exactly.", "Print </think> exactly."),
        ("</think>", "</think>"),
        ("a</think>b", "a</think>b"),
        ("<think>plan</think>\n\nAnswer", "Answer"),
        ("  \n<think>plan</think>Answer", "Answer"),
        ("<think>plan</think>\n\n\nAnswer </think> more", "Answer </think> more"),
        ("<think>a</think>X</think>Y", "X</think>Y"),
        ("Answer <think>x</think> more", "Answer <think>x</think> more"),
        ("<think>unterminated", "<think>unterminated"),
        ("Use the <think> tag", "Use the <think> tag"),
    ],
)
def test_strip_assistant_thinking_scope(content, expect):
    """Spec scope 1: only a leading thinking block the server can identify goes; text after a
    quoted closer, or a block elsewhere, is the client's visible text."""
    from mlx_vlm.server.request_normalization import _strip_assistant_thinking

    assert _strip_assistant_thinking(content) == expect


def test_strip_assistant_thinking_other_families_follow_the_same_rule():
    """Spec scope 1 for the other registered thinking families (THINKING_FORMATS)."""
    from mlx_vlm.prompt_utils import THINKING_FORMATS
    from mlx_vlm.server.request_normalization import _strip_assistant_thinking

    bad = []
    for fmt in THINKING_FORMATS:
        op, cl = fmt.openers[0], fmt.closers[0]
        if _strip_assistant_thinking(f"{op}plan{cl}\nAnswer") != "Answer":
            bad.append(f"{op!r}: a leading block is not removed")
        if _strip_assistant_thinking(f"Say {cl} now") != f"Say {cl} now":
            bad.append(f"{cl!r}: a quoted closer without opener was cut")
    assert not bad, bad
