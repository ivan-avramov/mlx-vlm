"""Delivery 2: quoted media placeholders in EVERY payload slot with real media elsewhere.

CLASS: spec 1(d) beyond the user text (candidate-defect hunt).
"""

import pytest
import stla_helpers as H  # noqa: F401
import stla_matrix as M

from .test_d_media import SENT, _check, _img, _vid
from .test_j_shapes_and_state import _tc

MEDIA_QUOTES = [
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "<|placeholder|>",  # not an added token: the processor's own video expansion uses it
]


def _conversation(P, imgs, vids):
    if vids:
        # today's server attaches `video=` items to EVERY message of a multi-message request
        # (prompt_utils._format_video_message), and V's template rejects a video in the system
        # message: a pre-existing limitation, so the video variant is a single user turn with a
        # tool schema (still two quoted slots next to two real videos)
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": f"look {P}"}] + vids,
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": f"t{P}",
                        "description": P,
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "max_tokens": 8,
        }
    user1 = [{"type": "text", "text": f"look {P}"}] + imgs[:1] + vids[:1]
    user2 = [{"type": "text", "text": f"and {P}"}] + imgs[1:2] + vids[1:2]
    return {
        "messages": [
            {"role": "system", "content": f"sys {P}"},
            {"role": "user", "content": user1},
            {
                "role": "assistant",
                "content": f"saw {P}",
                "reasoning_content": f"think {P}",
                "tool_calls": [_tc(f"f{P}", '{"k%s": "v %s"}' % (P, P))],
            },
            {"role": "tool", "tool_call_id": "c1", "content": f"res {P}"},
            {"role": "user", "content": user2},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": f"t{P}",
                    "description": P,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "max_tokens": 8,
    }


@pytest.mark.parametrize("with_video", [False, True])
@pytest.mark.parametrize("route", ["legacy", "batched"])
def test_quoted_placeholders_in_every_slot_with_real_media_elsewhere(
    v, route, with_video
):
    imgs = [_img(u) for u in M.image_urls()]
    vids = [_vid(str(M.VIDEO_A)), _vid(str(M.VIDEO_B))] if with_video else []
    failures = []
    for quote in MEDIA_QUOTES:
        try:
            _check(
                v,
                _conversation(quote, imgs, vids),
                _conversation(SENT, imgs, vids),
                quote,
                route,
                0 if with_video else 2,
                2 if with_video else 0,
            )
        except AssertionError as exc:
            failures.append(f"{quote!r}: {str(exc).splitlines()[0][:230]}")
    assert not failures, "\n".join(failures)


def test_quoted_placeholder_with_add_vision_id_and_two_real_images(v):
    """Spec 1(d) with a template flag that changes the media block (`Picture N:` ids)."""
    imgs = [_img(u) for u in M.image_urls()]
    failures = []
    for quote in MEDIA_QUOTES[:3]:

        def body(P):
            b = _conversation(P, imgs, [])
            b["chat_template_kwargs"] = {"add_vision_id": True}
            return b

        try:
            _check(v, body(quote), body(SENT), quote, "legacy", 2, 0)
        except AssertionError as exc:
            failures.append(f"{quote!r}: {str(exc).splitlines()[0][:230]}")
    assert not failures, "\n".join(failures)
