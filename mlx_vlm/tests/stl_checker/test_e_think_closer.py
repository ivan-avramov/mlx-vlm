"""Criterion 1(e): `Print </think> exactly.` in a replayed assistant turn reaches the model
WHOLE (the normaliser's thinking strip removes only identifiable reasoning: a leading
thinking block or the separate reasoning field), and the synthetic retention replay
follows the same rule.

CLASSES
* ``test_*_whole*`` / ``test_retention_replay_*``  defect tests (fail on the unmodified tree:
  today the assistant turn reaches the model as ``exactly.``).
* ``test_identifiable_reasoning_is_still_removed*``  identity controls.
"""

import pytest
import stl_helpers as H

TEXT = "Print </think> exactly."
SENT = "QZQ"


def conv(assistant_content):
    return {
        "messages": [
            {"role": "user", "content": "Say something."},
            {"role": "assistant", "content": assistant_content},
            {"role": "user", "content": "Again."},
        ],
        "max_tokens": 8,
    }


def test_strip_assistant_thinking_keeps_text_after_a_quoted_closer():
    from mlx_vlm.server.request_normalization import _strip_assistant_thinking

    for text in (TEXT, "Use </think> to close, then <think> to open.", "a</think>b"):
        assert (
            _strip_assistant_thinking(text) == text
        ), f"the normaliser rewrote visible assistant text {text!r}"


def test_identifiable_reasoning_is_still_removed():
    """CLASS: identity control — a leading complete thinking block is server-identifiable."""
    from mlx_vlm.server.request_normalization import _strip_assistant_thinking

    assert (
        _strip_assistant_thinking("<think>plan it</think>\n\nThe answer.")
        == "The answer."
    )
    assert _strip_assistant_thinking("<think>plan</think>The answer.") == "The answer."


@pytest.mark.parametrize("endpoint", ["chat"])
def test_replayed_assistant_turn_reaches_the_model_whole(v, endpoint):
    real, twin, want = H.served_and_oracle(
        v, "chat", conv(TEXT), conv(SENT), [(SENT, TEXT)]
    )
    assert (
        TEXT in real.prompt
    ), f"the assistant text was altered before rendering: {real.prompt[-260:]!r}"
    assert real.ids == want, H.describe_leak(v, real.ids, want)
    # `</think>` inside the text is ordinary ids, never the closer id
    assert real.ids.count(v.added_ids["</think>"]) == twin.ids.count(
        v.added_ids["</think>"]
    )


def test_replayed_assistant_turn_whole_on_anthropic_and_responses(v):
    def anth(text):
        return {
            "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "Say something."},
                {"role": "assistant", "content": [{"type": "text", "text": text}]},
                {"role": "user", "content": "Again."},
            ],
        }

    def resp(text):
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
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Again."}],
                },
            ]
        }

    failures = []
    for ep, mk in (("anthropic", anth), ("responses", resp)):
        real, twin, want = H.served_and_oracle(
            v, ep, mk(TEXT), mk(SENT), [(SENT, TEXT)]
        )
        if TEXT not in real.prompt or real.ids != want:
            failures.append(
                f"{ep}: {H.describe_leak(v, real.ids, want)}; text present={TEXT in real.prompt}"
            )
    assert not failures, "\n".join(failures)


def test_retention_replay_follows_the_same_rule_as_the_next_request(v):
    """`_next_rendering_ids` predicts the client's NEXT request.  The real next request
    (endpoint, normaliser included) and the prediction must render the echoed assistant
    text identically — today the endpoint strips `</think>` and the prediction does not.
    """
    import stl_matrix as M

    from mlx_vlm.server import openai

    first = {
        "messages": [{"role": "user", "content": "Say something."}],
        "max_tokens": 8,
    }
    ri = M.retention_inputs(v, first)
    for content, expect_equal in (("Paris.", True), (TEXT, True)):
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
                # the retention inputs above plan with enable_thinking=True (the helper's default)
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
            want = v.tokenizer.decode(list(ids), skip_special_tokens=False)
            assert (
                TEXT in want
            ), "the synthetic replay dropped text after a quoted closer"
