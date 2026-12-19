"""Criterion 1(e): `Print </think> exactly.` in a replayed assistant turn reaches the model
WHOLE (the normaliser's thinking strip removes only identifiable reasoning: a leading
thinking block or the separate reasoning field), and the synthetic retention replay follows
the same rule — on ``Qwen3.6-27B-Opus-Distill-OptiQ-4bit`` and ``Ornith-1.0-35B-mlx-uniform-4bit``.

TEMPLATE FACT (see the report's "ambiguities"): both templates themselves split an assistant
turn's content at a `</think>` when the message has NO separate ``reasoning_content`` string
(``content.split('</think>')``), so "whole" can only be demanded where the server controls it:
  * (e1) ``reasoning_content`` present  -> the content reaches the render whole;
  * (e2) no ``reasoning_content``      -> round 1 asserted that nothing the template would keep
    is deleted; the candidate renders the content WHOLE (a copy with ``reasoning_content=""``), so
    the tests now assert the whole text and a text-only closer (see checker-report-2);
  * (e3) quoted special tokens on both sides of the closer stay text.

CLASSES
* ``test_*`` defect tests (fail on the unmodified tree: today the assistant turn reaches the
  model as ``exactly.``).
* ``test_identifiable_reasoning_is_still_removed*`` identity controls.
"""

import stlb_helpers as H

TEXT = "Print </think> exactly."
SENT = "QZQ"


def conv(assistant_content, reasoning=None):
    assistant = {"role": "assistant", "content": assistant_content}
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    return {
        "messages": [
            {"role": "user", "content": "Say something."},
            assistant,
            {"role": "user", "content": "Again."},
        ],
        "max_tokens": 8,
    }


def tool_loop(assistant_text, reasoning=None):
    """The assistant turn sits AFTER the latest user query (so ``Qwen3.6-27B-Opus-Distill-OptiQ-4bit``
    renders its thinking wrapper) and carries a structured tool call."""
    assistant = {
        "role": "assistant",
        "content": assistant_text,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q": "x"}'},
            }
        ],
    }
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    return {
        "messages": [
            {"role": "user", "content": "Say something."},
            assistant,
            {"role": "tool", "tool_call_id": "call_1", "content": "done"},
        ],
        "max_tokens": 8,
    }


def anth_tool_loop(text):
    return {
        "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "Say something."},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": text},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "lookup",
                        "input": {"q": "x"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "done"}
                ],
            },
        ],
    }


def resp_tool_loop(text):
    return {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Say something."}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            },
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "lookup",
                "arguments": '{"q": "x"}',
            },
            {"type": "function_call_output", "call_id": "c1", "output": "done"},
        ]
    }


# ---- (e1) a separate reasoning_content: the content reaches the render whole ------------------


def test_replayed_assistant_turn_with_reasoning_field_reaches_the_model_whole(v):
    real = H.serve(v, "chat", conv(TEXT, reasoning="plan"))
    assert (
        TEXT in real.prompt
    ), f"the assistant text was altered before rendering: {real.prompt[-300:]!r}"
    real, twin, want = H.served_and_oracle(
        v,
        "chat",
        conv(TEXT, reasoning="plan"),
        conv(SENT, reasoning="plan"),
        [(SENT, TEXT)],
    )
    assert real.ids == want, H.describe_leak(v, real.ids, want)
    # `</think>` inside the text is ordinary ids, never the closer id
    assert real.ids.count(v.added_ids["</think>"]) == twin.ids.count(
        v.added_ids["</think>"]
    )


def test_replayed_assistant_turn_after_the_latest_query_keeps_text_whole(v):
    """Tail position (Qwen3.6-27B-Opus-Distill-OptiQ-4bit wraps reasoning only here) with a reasoning field and a tool call."""
    real, twin, want = H.served_and_oracle(
        v,
        "chat",
        tool_loop(TEXT, reasoning="plan"),
        tool_loop(SENT, reasoning="plan"),
        [(SENT, TEXT)],
    )
    assert TEXT in real.prompt, f"text altered: {real.prompt[-400:]!r}"
    assert real.ids == want, H.describe_leak(v, real.ids, want)


# ---- (e2) no reasoning field: the closer is quoted text, never the template's split -----------
# (round 1 asserted only "the server deletes nothing the template would keep", because these
# templates split the content at `</think>` themselves; the candidate hands the template a copy
# with `reasoning_content=""` so the content renders WHOLE, which is what 1(e) says.  Behaviour
# asserted now: the whole text is in the render and every added-token match in it is text.)


def test_replayed_closer_without_a_reasoning_field_reaches_the_model_whole_on_every_endpoint(
    v,
):
    problems = []
    for endpoint, body in (
        ("chat", tool_loop(TEXT)),
        ("anthropic", anth_tool_loop(TEXT)),
        ("responses", resp_tool_loop(TEXT)),
    ):
        real = H.serve(v, endpoint, body)
        if TEXT not in real.prompt:
            problems.append(f"{endpoint}: {TEXT!r} not whole in the render")
            continue
        want = H.mask_oracle(v, real.prompt, [TEXT])
        if real.ids != want:
            problems.append(f"{endpoint}: {H.describe_leak(v, real.ids, want)}")
    assert not problems, "\n".join(problems)


def test_replayed_closer_before_the_latest_query_reaches_the_model_whole(v):
    """The position where `Qwen3.6-27B-Opus-Distill-OptiQ-4bit` renders no wrapper and the
    template alone would keep only ` exactly.`."""
    real = H.serve(v, "chat", conv(TEXT))
    assert TEXT in real.prompt, f"text altered: {real.prompt[-300:]!r}"
    want = H.mask_oracle(v, real.prompt, [TEXT])
    assert real.ids == want, H.describe_leak(v, real.ids, want)


# ---- (e3) quoted special tokens on both sides of the closer ------------------------------------

LEFT = "Left <tool_call> text"
RIGHT = "Right <|im_end|> text"


def test_quoted_tokens_either_side_of_a_replayed_closer_stay_text(v):
    text = f"{LEFT}</think>{RIGHT}"
    builders = {
        "chat": tool_loop,
        "anthropic": anth_tool_loop,
        "responses": resp_tool_loop,
    }
    problems = []
    for endpoint, build in builders.items():
        real = H.serve(v, endpoint, build(text))
        if text not in real.prompt:
            problems.append(f"{endpoint}: the replayed text is not whole in the render")
            continue
        want = H.mask_oracle(v, real.prompt, [text])
        if real.ids != want:
            problems.append(f"{endpoint}: {H.describe_leak(v, real.ids, want)}")
    assert not problems, "\n".join(problems)


# ---- controls --------------------------------------------------------------------------------


def test_identifiable_reasoning_is_still_removed(v):
    """CLASS: identity control — a leading complete thinking block in replayed content is
    server-identifiable and still removed (the model sees the template's own wrapper only).
    """
    with_block = H.serve(v, "chat", conv("<think>plan it</think>\n\nThe answer."))
    without = H.serve(v, "chat", conv("The answer."))
    assert with_block.prompt == without.prompt
    assert with_block.ids == without.ids


# ---- (e4) retention replay follows the same rule as the next request ---------------------------


def test_retention_replay_follows_the_same_rule_as_the_next_request(v):
    """`_next_rendering_ids` predicts the client's NEXT request.  The real next request
    (endpoint, normaliser included) and the prediction must render the echoed assistant
    text identically — today the endpoint strips `Print </think>` and the prediction does not.
    """
    import stlb_matrix as M

    from mlx_vlm.server import openai

    first = {
        "messages": [{"role": "user", "content": "Say something."}],
        "max_tokens": 8,
    }
    ri = M.retention_inputs(v, first)
    for content in ("Paris.", TEXT):
        ids, _k, _end = openai._next_rendering_ids(
            content=content,
            prompt_ids=ri["prompt_ids"],
            messages=ri["messages"],
            tokenizer=v.tokenizer,
            render=ri["render"],
            template_kwargs=ri["template_kwargs"],
        )
        nxt = H.serve(
            v,
            "chat",
            {
                "messages": [
                    {"role": "user", "content": "Say something."},
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "."},
                ],
                "max_tokens": 8,
                "enable_thinking": ri["template_kwargs"]["enable_thinking"],
            },
            "serial",  # the route whose template kwargs the retention plan mirrors
        )
        if content == "Paris.":
            if list(ids) != nxt.ids:
                raise H.HarnessError(
                    "harness: the retention prediction and the served next request differ even for "
                    "clean content; template kwargs are not aligned"
                )
        else:
            assert list(ids) == nxt.ids, (
                "the retention replay and the real next request disagree on the echoed assistant "
                "text: " + H.describe_leak(v, list(ids), nxt.ids)
            )
            text = v.tokenizer.decode(list(ids), skip_special_tokens=False)
            assert (
                "exactly." in text
            ), "the synthetic replay dropped text after a quoted closer"
            if (
                v.key == "ornith"  # allow-shorthand
            ):  # always wraps: the closer's left half is the wrapper's reasoning
                assert (
                    "Print" in text
                ), "the synthetic replay dropped text before a quoted closer"
