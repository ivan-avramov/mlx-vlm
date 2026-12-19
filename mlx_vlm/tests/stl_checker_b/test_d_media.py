"""Criterion 1(d): quoted `<|image_pad|>` (and the video equivalent) before real media
expands ONLY the real slots, in attachment order, with feature-to-token alignment on the
final positions.

CLASSES
* ``test_quoted_*`` defect tests (fail on the unmodified tree: the quoted pad becomes an
  extra media slot that the processor expands, shifting every real slot).
* ``test_real_media_*`` identity controls (a request with real media only keeps its
  features).

Oracle: the benign twin (same real media, special-free sentinel instead of the quote)
supplies the processor's expansion counts; the quoted request must give the same media
features and the ids ``stlb_helpers.expected_ids`` derives (payload as ordinary ids).
"""

import numpy as np
import pytest
import stlb_helpers as H
import stlb_matrix as M

SENT = "QZQ"
QUOTES = [
    "<|image_pad|>",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "Picture 1: <|vision_start|><|image_pad|><|vision_end|>",
    "<|video_pad|>",
    "<|vision_start|><|video_pad|><|vision_end|>",
]


def _img(u):
    return {"type": "image_url", "image_url": {"url": u}}


def _vid(p):
    return {"type": "video_url", "video_url": {"url": p}}


def _runs(ids, tid):
    runs, cur = [], 0
    for t in ids:
        if t == tid:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def _body(parts):
    return {"messages": [{"role": "user", "content": parts}], "max_tokens": 8}


def _layouts(quote, imgs, vids):
    """name -> (real content parts, twin content parts)."""
    t = lambda s: {"type": "text", "text": s}  # noqa: E731
    out = {
        "quote_then_media": (
            [t(f"look {quote} here")] + imgs + vids + [t("compare them")],
            [t(f"look {SENT} here")] + imgs + vids + [t("compare them")],
        ),
        "media_then_quote": (
            imgs + vids + [t(f"then {quote} later")],
            imgs + vids + [t(f"then {SENT} later")],
        ),
    }
    if len(imgs) + len(vids) >= 2:
        first, rest = (imgs + vids)[:1], (imgs + vids)[1:]
        out["quote_between_media"] = (
            first + [t(f"between {quote} items")] + rest,
            first + [t(f"between {SENT} items")] + rest,
        )
    return out


def _check(
    v,
    endpoint_body_real,
    endpoint_body_twin,
    quote,
    route,
    expect_images,
    expect_videos,
):
    real, twin, want = H.served_and_oracle(
        v, "chat", endpoint_body_real, endpoint_body_twin, [(SENT, quote)], route
    )
    ids = real.ids
    img_id, vid_id = v.config["image_token_id"], v.config["video_token_id"]
    # features are exactly the real media's
    assert H.features_of(real.inputs) == H.features_of(
        twin.inputs
    ), "the quoted media spelling changed the processor's features"
    # only the real slots expand, in attachment order
    merge_i = getattr(v.processor.image_processor, "merge_size", 2) ** 2
    merge_v = getattr(v.processor.video_processor, "merge_size", 2) ** 2
    grids = H.features_of(real.inputs).get("image_grid_thw", [])
    assert len(_runs(ids, img_id)) == expect_images, (
        f"{len(_runs(ids, img_id))} image slots expanded for {expect_images} real images "
        f"(runs {_runs(ids, img_id)})"
    )
    assert _runs(ids, img_id) == [
        int(np.prod(g)) // merge_i for g in grids
    ], f"image pad runs {_runs(ids, img_id)} do not align with the real images' grids {grids}"
    vgrids = H.features_of(real.inputs).get("video_grid_thw", [])
    assert ids.count(vid_id) == sum(
        int(np.prod(g)) // merge_v for g in vgrids
    ), f"{ids.count(vid_id)} video pad ids for {len(vgrids)} real videos (grids {vgrids})"
    assert ids == want, H.describe_leak(v, ids, want)


def _media(v):
    imgs = [_img(u) for u in M.image_urls()]
    vids = [_vid(str(M.VIDEO_A)), _vid(str(M.VIDEO_B))]
    return imgs, vids


@pytest.mark.parametrize("route", ["legacy", "batched"])
def test_quoted_image_pad_before_two_real_images_expands_only_real_slots(v, route):
    imgs, _ = _media(v)
    failures = []
    for quote in QUOTES:
        for name, (real_parts, twin_parts) in _layouts(quote, imgs, []).items():
            try:
                _check(v, _body(real_parts), _body(twin_parts), quote, route, 2, 0)
            except AssertionError as exc:
                failures.append(f"{name}/{quote!r}: {str(exc).splitlines()[0][:200]}")
    assert not failures, f"{len(failures)} layout(s) failed:\n" + "\n".join(
        failures[:6]
    )


def test_quoted_media_pad_before_two_real_videos_expands_only_real_slots(v):
    _, vids = _media(v)
    failures = []
    for quote in QUOTES:
        for name, (real_parts, twin_parts) in _layouts(quote, [], vids).items():
            try:
                _check(v, _body(real_parts), _body(twin_parts), quote, "legacy", 0, 2)
            except AssertionError as exc:
                failures.append(f"{name}/{quote!r}: {str(exc).splitlines()[0][:200]}")
    assert not failures, f"{len(failures)} layout(s) failed:\n" + "\n".join(
        failures[:6]
    )


def test_quoted_media_pad_with_mixed_real_image_and_video(v):
    imgs, vids = _media(v)
    failures = []
    for quote in QUOTES:
        for name, (real_parts, twin_parts) in _layouts(
            quote, imgs[:1], vids[:1]
        ).items():
            try:
                _check(v, _body(real_parts), _body(twin_parts), quote, "legacy", 1, 1)
            except AssertionError as exc:
                failures.append(f"{name}/{quote!r}: {str(exc).splitlines()[0][:200]}")
    assert not failures, f"{len(failures)} layout(s) failed:\n" + "\n".join(
        failures[:6]
    )


def test_quoted_media_pad_in_text_only_request_creates_no_media_slot(v):
    """No real media at all: the quoted spellings must not become placeholders (and so must not
    be expanded, nor make the request look like a media request)."""
    failures = []
    for quote in QUOTES:
        try:
            real = H.serve(
                v,
                "chat",
                {
                    "messages": [
                        {"role": "user", "content": f"in the source: {quote} end"}
                    ]
                },
            )
        except H.PreprocessError as exc:
            failures.append(f"{quote!r}: {str(exc)[:200]}")
            continue
        twin = H.serve(
            v,
            "chat",
            {"messages": [{"role": "user", "content": f"in the source: {SENT} end"}]},
        )
        want = H.expected_ids(v, real.prompt, twin.prompt, [(SENT, quote)], twin.ids)
        media_ids = {v.config["image_token_id"], v.config["video_token_id"]}
        if media_ids & set(real.ids) or real.ids != want:
            failures.append(f"{quote!r}: {H.describe_leak(v, real.ids, want)}")
    assert not failures, "\n".join(failures[:6])


def test_quoted_media_pad_in_anthropic_and_responses_before_real_image(v):
    pass

    url = M.image_urls()[1]
    b64 = url.split(",", 1)[1]
    failures = []
    for quote in QUOTES[:3]:

        def anth(text):
            return {
                "max_tokens": 8,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": b64,
                                },
                            },
                        ],
                    }
                ],
            }

        def resp(text):
            return {
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": text},
                            {"type": "input_image", "image_url": url},
                        ],
                    }
                ]
            }

        for ep, mk in (("anthropic", anth), ("responses", resp)):
            try:
                real, twin, want = H.served_and_oracle(
                    v,
                    ep,
                    mk(f"look {quote} here"),
                    mk(f"look {SENT} here"),
                    [(SENT, quote)],
                )
            except H.PreprocessError as exc:
                failures.append(f"{ep}/{quote!r}: {str(exc)[:200]}")
                continue
            runs = _runs(real.ids, v.config["image_token_id"])
            if len(runs) != 1 or real.ids != want:
                failures.append(
                    f"{ep}/{quote!r}: runs={runs} {H.describe_leak(v, real.ids, want)}"
                )
    assert not failures, "\n".join(failures[:6])


# ---- controls --------------------------------------------------------------------------------


def test_real_media_only_requests_keep_their_features(v):
    """CLASS: identity control — the same facts the frozen identity matrix pins, spelled out."""
    imgs, vids = _media(v)
    t = {"type": "text", "text": "compare these"}
    two = H.serve(v, "chat", _body([t] + imgs))
    assert len(_runs(two.ids, v.config["image_token_id"])) == 2
    grids = H.features_of(two.inputs)["image_grid_thw"]
    merge = v.processor.image_processor.merge_size**2
    assert _runs(two.ids, v.config["image_token_id"]) == [
        int(np.prod(g)) // merge for g in grids
    ]
    vv = H.serve(v, "chat", _body([t] + vids))
    vgrids = H.features_of(vv.inputs)["video_grid_thw"]
    assert vv.ids.count(v.config["video_token_id"]) == sum(
        int(np.prod(g)) // v.processor.video_processor.merge_size**2 for g in vgrids
    )
