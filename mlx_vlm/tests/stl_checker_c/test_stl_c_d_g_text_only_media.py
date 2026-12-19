"""Track C, criteria 1(d) and 1(g) for two TEXT-ONLY models.

Criterion 1(d) (a quoted ``<|image_pad|>`` before two real images; the video
equivalent) and 1(g) (the media guard's ``route=bypass reason=media`` line) need a
model with a media processor and media token ids. Neither model has them (see
``test_stl_c_0_pins_and_oracle.py::test_text_only_preconditions...``), so those
two criteria cannot be exercised on them and are not tested here.

What remains testable, and is tested: a quoted media spelling is plain text for
these models (the task model's tokenizer has ``<|image_pad|>``, ``<|video_pad|>``
and the vision markers as added tokens although its model cannot use them), the
serving path does not take the media branch for it, and the media guard's input
is the served ids.

Expected on the unmodified tree: the task model's quoting test fails (those
spellings are control ids); the other passes (not tokens there).
"""

import stl_c_cases as C
import stl_c_helpers as H

MEDIA_QUOTE = (
    "Docs say <|vision_start|><|image_pad|><|vision_end|> then <|video_pad|> "
    "and <|vision_pad|> <|object_ref_start|> <|box_start|> <|quad_end|>."
)


def test_quoted_media_spellings_are_text_for_a_text_only_model(stack):
    messages = [{"role": "user", "content": MEDIA_QUOTE}]
    prompt = H.render(stack, messages)
    problems, got, _, found = H.check_payload(
        stack, prompt, C.Case(messages, MEDIA_QUOTE)
    )
    assert found and not problems, problems
    assert stack.tok.decode(got).count("<|image_pad|>") == 1


def test_a_text_prompt_takes_the_text_branch_whatever_it_quotes(stack):
    """The processor's media expansion is not reachable for these models: a prompt
    quoting a media spelling yields the same keys as a clean one (ids and mask
    only), and the media guard's token set from the model config is empty, so the
    guard has nothing to act on and no route line to print."""
    from types import SimpleNamespace

    from mlx_vlm import apc

    quoting = H.prepare(
        stack, H.render(stack, [{"role": "user", "content": MEDIA_QUOTE}])
    )
    clean = H.prepare(stack, H.render(stack, [{"role": "user", "content": "hello"}]))
    assert sorted(quoting) == sorted(clean) == ["attention_mask", "input_ids"]
    media_ids = apc.multimodal_token_ids_from_config(SimpleNamespace(**stack.cfg))
    assert media_ids == set()
    assert apc.media_safe_prefix_min(H.ids_of(quoting), media_ids) == 0
