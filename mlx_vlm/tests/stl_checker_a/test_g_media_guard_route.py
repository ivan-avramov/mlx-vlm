"""Criterion 1(g) — P10, separately identified: when ``apc.media_safe_prefix_min`` turns APC off
for a request, the serial path prints ``route=bypass`` with ``reason=media`` (today it falls
back silently) — and (1f, APC key) the serial prefix lookup is keyed on the NEW ids.

The serial branch of ``generate.dispatch.stream_generate`` is driven with a stub model / APC
manager and the real processor (``stla_serial.run_serial``); the run stops at the prefix
selector or ``generate_step``.  The spy on ``media_safe_prefix_min`` proves the guard ran.

CLASSES
* ``test_p10_*``  defect tests (the line is missing on the unmodified tree)
* ``test_*_control``  identity controls
* ``test_quoted_media_*``  defect test (a quoted pad makes the guard fire and silently
  serves the chat uncached today; after the fix the lookup is reached with the new ids)
"""

import stla_helpers as H
import stla_matrix as M
import stla_serial as S

REQ = "req-stl-1"


def _bypass_media_line(stderr: str):
    for line in stderr.splitlines():
        if "route=bypass" in line and "reason=media" in line and REQ in line:
            return line
    return None


def test_p10_real_image_request_prints_bypass_reason_media(v):
    img = H.serve(v, "chat", M.media_bodies()["image_one"], "batched")
    seen = S.run_serial(v, img.prompt_obj, image=img.images, request_id=REQ)
    assert seen[
        "safe_min"
    ], f"harness: the media guard did not run (error={seen['error']})"
    assert (
        seen["selector_tokens"] is None
    ), "a media request must not reach the serial APC lookup"
    assert _bypass_media_line(seen["stderr"]), (
        "the media guard switched APC off silently; expected a `SABLE_APC request=... route=bypass "
        f"... reason=media` line, stderr was: {seen['stderr']!r}"
    )


def test_p10_accidental_placeholder_in_a_plain_prompt_prints_bypass_reason_media(v):
    """A direct caller's raw prompt carrying a real placeholder id and no images: the guard's
    `accidental media placeholder` case."""
    raw = "<|im_start|>user\nsee <|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
    seen = S.run_serial(v, raw, request_id=REQ)
    assert seen[
        "safe_min"
    ], f"harness: the media guard did not run (error={seen['error']})"
    assert _bypass_media_line(
        seen["stderr"]
    ), f"the media guard switched APC off silently; stderr was: {seen['stderr']!r}"


def test_serial_clean_text_request_is_keyed_on_todays_ids_and_prints_no_bypass_control(
    v,
):
    """CLASS: identity control."""
    import json

    want = json.loads(M.FROZEN.read_text())["records"][
        "served|chat|serial|system_user|default"
    ]["ids"]
    r = H.serve(
        v,
        "chat",
        __import__("stla_cases").clean_body("system_user", "default"),
        "serial",
    )
    seen = S.run_serial(v, r.prompt_obj, request_id=REQ)
    assert seen["selector_tokens"] == want
    assert "route=bypass" not in seen["stderr"]


def test_quoted_media_spellings_no_longer_switch_apc_off_and_key_on_the_new_ids(v):
    failures = []
    for quote in (
        "<|image_pad|>",
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<|video_pad|>",
    ):
        body = {
            "messages": [{"role": "user", "content": f"the source has {quote} in it"}],
            "max_tokens": 8,
        }
        twin_body = {
            "messages": [{"role": "user", "content": "the source has QZQ in it"}],
            "max_tokens": 8,
        }
        try:
            real, twin, want = H.served_and_oracle(
                v, "chat", body, twin_body, [("QZQ", quote)], "serial"
            )
        except H.PreprocessError as exc:
            failures.append(f"{quote!r}: preprocessing failed: {str(exc)[:160]}")
            continue
        seen = S.run_serial(v, real.prompt_obj, request_id=REQ)
        if seen["selector_tokens"] != want:
            reason = (
                "APC was bypassed (a quoted placeholder became a media id)"
                if seen["selector_tokens"] is None
                else H.describe_leak(v, seen["selector_tokens"], want)
            )
            failures.append(
                f"{quote!r}: {reason}; safe_min={seen['safe_min']} error={seen['error']}"
            )
        elif "route=bypass" in seen["stderr"]:
            failures.append(f"{quote!r}: a bypass was reported for a text-only request")
    assert not failures, "\n".join(failures)


def test_quoted_media_in_a_text_request_never_prints_reason_media(v):
    """Whatever the lookup does, a request with NO real media placeholder must not be labelled
    `reason=media` (the label is for the guard)."""
    body = {
        "messages": [{"role": "user", "content": "the source has <|image_pad|> in it"}],
        "max_tokens": 8,
    }
    real = H.serve(v, "chat", body, "serial")
    seen = S.run_serial(v, real.prompt_obj, request_id=REQ)
    assert not _bypass_media_line(
        seen["stderr"]
    ), "a quoted `<|image_pad|>` in text was reported as a media bypass (it is text now)"
