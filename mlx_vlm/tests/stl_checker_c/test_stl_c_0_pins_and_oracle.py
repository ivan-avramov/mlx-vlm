"""Track C, checker tests 0: the pins and the oracle's own sanity (controls).

These pass on the unmodified tree and on any candidate: they hold the revision,
the template and the added-token list of each model fixed, show the independent
ordinary encoder of the other tests never returns a protected id, and state the
text-only preconditions under which criterion 1(d) and the media parts of 1(a)
do not apply to these two models.
"""

import json
from types import SimpleNamespace

import stl_c_helpers as H


def _frozen():
    return json.loads((H.FIXTURES / "today_ids.json").read_text())["models"]


def test_pinned_revision_template_and_tokenizer(stack):
    """The tests are only valid for the audited revision: the cache's refs/main,
    the template text and tokenizer.json equal what the fixtures were frozen on."""
    meta = _frozen()[stack.model]["meta"]
    assert stack.path.name.startswith(stack.info["revision"]), stack.model
    assert stack.path.name == meta["revision"], stack.model
    assert (
        H.template_sha(stack) == meta["template_sha256"]
    ), f"{stack.model}: the chat template differs from the audited one"
    assert (
        H.tokenizer_json_sha(stack) == meta["tokenizer_json_sha256"]
    ), f"{stack.model}: tokenizer.json differs from the audited one"


def test_added_tokens_equal_the_materials_list(stack):
    """Every special and added token of the model, with its flag, is the list the
    specification's material gives (22 for the task model, 1000 for the other)."""
    rows = H.parse_added_tokens_file(stack.info["added_tokens_file"])
    assert {i: (c, s) for i, s, c in rows} == stack.added
    assert len(rows) == (1000 if stack.info["thinking"] else 22)


def test_ordinary_oracle_never_returns_a_protected_id(stack):
    """The checker's oracle encoder: no protected id for any spelling, quoted
    alone or all at once; it is the tokenizer's own encoding on ordinary text."""
    spellings = H.spelling_list(stack)
    for spelling in spellings:
        ids = stack.ordinary(spelling)
        assert not stack.protected.intersection(ids), spelling
        assert stack.tok.decode(ids) == spelling, spelling
    joined = " ".join(spellings)
    assert not stack.protected.intersection(stack.ordinary(joined))
    for sample in (
        "Hello world\n\n  x",
        "Привет, 世界 é\t",
        " leading space",
        "a\r\nb",
    ):
        assert stack.ordinary(sample) == H.direct_today(stack, sample)


def test_served_encoding_adds_no_special_token_outside_the_template(stack):
    """The server's call (``should_add_special_tokens``) adds nothing for these
    models, so the oracle (``add_special_tokens=False`` offsets) lines up with the
    served ids of a plain string."""
    assert H.add_special_tokens_for(stack) is True
    text = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    assert H.served(stack, text) == H.direct_today(stack, text)


def test_text_only_preconditions_media_criteria_do_not_apply(stack):
    """Criterion 1(d) (quoted media before real images / video) and the media
    parts of 1(a), and 1(g) (the media guard's route line), do not apply: these
    models have no image or video processor and no media token id, so there is no
    processor expansion and the media guard never has a token to act on."""
    from mlx_vlm import apc

    assert stack.has_image_processor is False
    assert not hasattr(stack.proc, "image_processor")
    assert not hasattr(stack.proc, "video_processor")
    media_keys = [k for k in stack.cfg if "image" in k or "video" in k or "vision" in k]
    assert media_keys == [], media_keys
    assert not apc.multimodal_token_ids_from_config(SimpleNamespace(**stack.cfg))


def test_thinking_modes_of_each_template(stack):
    """1(a) 'both thinking modes': the thinking model's template has them (the
    generation prompt differs), the task model's template has none (the kwarg is
    ignored), so its two modes are one request."""
    msgs = [{"role": "user", "content": "hi"}]
    on = str(H.render(stack, msgs, enable_thinking=True))
    off = str(H.render(stack, msgs, enable_thinking=False))
    if stack.info["thinking"]:
        assert on.endswith("<think>\n") and off.endswith("<think></think>")
    else:
        assert on == off and "think" not in on
