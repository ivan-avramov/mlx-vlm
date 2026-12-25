"""M87 stage 2, slice B: images, audio and video on the serial route (scope 5)
and penalties over the whole prompt (scope 10).

Pool-level tests use the synthetic records of ``test_m87s2_records`` with the
real ``media_items``; the end-to-end ones run a tiny real CPU Qwen 3.5 with a
vision tower (and Inkling for sound) through the HTTP route and compare each
warm request with a cold run of the same request: same token ids, same
positions.  Every comparison has a wrong variant it is shown to catch.
"""

import asyncio
import importlib
import json
import math
from types import SimpleNamespace

import httpx
import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate import common, dispatch
from mlx_vlm.generate.common import SessionRetention
from mlx_vlm.tests.test_m87s2_records import (
    FLOOR,
    SYS,
    H,
    _advance,
    _chat,
    _losses,
    _new_cache,
    _pool,
    _user,
)

IMG, VID, START, END = 8, 9, 6, 7  # the media tokenizer's placeholder ids
CFG = SimpleNamespace(image_token_id=IMG, video_token_id=VID)
ROW = 3 * 2 * 14 * 14  # channels x temporal patch x patch^2 (Qwen 3.5 vision)
ANSWER = (200, 201, 202)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    with mx.stream(mx.cpu):
        yield
    serial.conversion_fault_hook = None
    mx.set_cache_limit(before)


# ===========================================================================
# Media in positions: what identifies a medium (media_items)
# ===========================================================================


def _pixels(seed, rows):
    return mx.random.normal((rows, ROW), key=mx.random.key(seed)).astype(mx.float16)


def _req(*parts, extra=None):
    """Token ids and inputs of a request: ``parts`` are token lists and
    pictures ``("pic", seed, grid)``; ``extra`` adds or replaces inputs."""
    ids, pix, grids = [], [], []
    for part in parts:
        if isinstance(part, tuple):
            _, seed, grid = part
            ids += [START] + [IMG] * (math.prod(grid) // 4) + [END]
            pix.append(_pixels(seed, math.prod(grid)))
            grids.append(list(grid))
        else:
            ids += list(part)
    inputs = {"input_ids": mx.array([ids])}
    if pix:
        inputs.update(pixel_values=mx.concatenate(pix), image_grid_thw=mx.array(grids))
    inputs.update(extra or {})
    return ids, inputs


def _items(*parts, extra=None):
    ids, inputs = _req(*parts, extra=extra)
    items, reason = serial.media_items(CFG, ids, inputs)
    assert reason is None, reason
    return ids, items


def test_each_change_of_a_medium_changes_its_own_digest_only():
    """Scope 5, identity: pixels, size (grid at the same token count), mask,
    order and video timing each change exactly the item they touch; media
    the model does not read differently keep their digest."""
    a, b = ("pic", 1, (1, 4, 4)), ("pic", 2, (1, 4, 4))
    _, base = _items(_user(5, 100), a, _user(5, 110), b)
    assert [m.kind for m in base] == ["image", "image"]
    assert base[0].end <= base[1].start and base[0].digest != base[1].digest

    _, again = _items(_user(5, 100), a, _user(5, 110), b)
    assert again == base  # equal content, equal items

    _, swapped = _items(_user(5, 100), a, _user(5, 110), ("pic", 3, (1, 4, 4)))
    assert swapped[0] == base[0] and swapped[1].digest != base[1].digest

    # Same token count, same pixels, another grid: only the size changed.
    ids, inputs = _req(_user(5, 100), a, _user(5, 110), b)
    inputs["image_grid_thw"] = mx.array([[1, 4, 4], [1, 2, 8]])
    resized, _ = serial.media_items(CFG, ids, inputs)
    assert resized[0] == base[0] and resized[1].digest != base[1].digest

    # A per-picture mask: one row per picture, the second changed.
    masks = mx.ones((2, 16), dtype=mx.int32)
    _, masked = _items(
        _user(5, 100), a, _user(5, 110), b, extra={"pixel_attention_mask": masks}
    )
    _, remasked = _items(
        _user(5, 100),
        a,
        _user(5, 110),
        b,
        extra={"pixel_attention_mask": masks.at[1, 3].add(-1)},
    )
    assert remasked[0] == masked[0] and remasked[1].digest != masked[1].digest

    # Equal media in another order: neither position keeps its item.
    _, reordered = _items(_user(5, 100), b, _user(5, 110), a)
    assert reordered[0].digest == base[1].digest != base[0].digest
    first = base[0].end
    assert serial.media_below(reordered, first) != serial.media_below(base, first)

    # A clip whose timing alone changed.
    def clip(seconds):
        ids = _user(5, 100) + [START] + [VID] * 4 + [END]
        inputs = {
            "input_ids": mx.array([ids]),
            "pixel_values_videos": _pixels(9, 16),
            "video_grid_thw": mx.array([[1, 4, 4]]),
            "second_per_grid_ts": seconds,
        }
        items, reason = serial.media_items(CFG, ids, inputs)
        assert reason is None
        return items

    assert clip([1.0])[0].kind == "video"
    assert clip([1.0]) == clip([1.0]) and clip([1.0]) != clip([2.0])

    # A boundary inside a medium is not usable; one above sees what is below.
    assert serial.media_below(base, base[0].start + 1) is None
    assert serial.media_below(base, base[0].end) == (base[0],)
    assert serial.media_below(base, base[0].start) == ()


def test_an_unknown_array_or_unplaced_media_make_the_request_uncached():
    """Scope 5: an array neither known media nor known structure is never
    ignored; nor are media without a placeholder.  Placeholders without
    media are an item of nothing, which matches only the same."""
    ids, inputs = _req(_user(5, 100), ("pic", 1, (1, 4, 4)))
    unknown = {**inputs, "cross_features": mx.ones(3)}
    expected = ((), "unknown_input:cross_features")
    assert serial.media_items(CFG, ids, unknown) == expected
    unplaced = serial.media_items(CFG, _user(6, 100), inputs)[1]
    assert unplaced == "image_without_placeholder"
    bare = _user(5, 100) + [START] + [IMG] * 4 + [END]
    bare_inputs = {"input_ids": mx.array([bare])}
    (nothing,), reason = serial.media_items(CFG, bare, bare_inputs)
    assert reason is None and (nothing.start, nothing.end) == (6, 10)
    (picture,) = serial.media_items(CFG, ids, inputs)[0]
    assert (picture.start, picture.end) == (6, 10)
    assert picture.digest != nothing.digest
    assert serial.media_items(CFG, bare, bare_inputs)[0] == (nothing,)


# ===========================================================================
# Pool level: identity per boundary
# ===========================================================================


def _mselect(pool, tokens, media, *, chat=None):
    reports = []
    restored, n = pool.select(
        list(tokens),
        extra_hash=H,
        maximum=len(tokens) - 1,
        capacity=FLOOR,
        chunk_size=512,
        # As dispatch: the read part holds no placeholder of any kind.
        suffix_is_text_only=lambda n: not {IMG, VID} & set(tokens[n:]),
        prime_rope=lambda: True,
        report=lambda route, b, layers=0, reason="none", replay=0: reports.append(
            (route, b)
        ),
        chat_id=chat,
        media=media,
    )
    return restored, n, (reports[-1] if reports else (None, 0))


def _mturn(pool, prompt, media, *, chat=None, points=None, end="done"):
    """``test_m87s2_records._turn`` with media: route, prefill to the prompt
    end (capturing ``points``), answer, end (``done`` or ``cancel`` after
    the first write).  Returns the route."""
    restored, n, route = _mselect(pool, prompt, media, chat=chat)
    lease = pool.lease
    cache = restored if restored is not None else _new_cache()
    pool.mark_written()
    for b, kind in sorted((points or {}).items()):
        if b > n:
            _advance(cache, b)
            pool.capture(b, cache, kind)
    _advance(cache, len(prompt))
    pool.capture(len(prompt), cache, "prompt_end")
    full = list(prompt) + list(ANSWER)
    _advance(cache, len(full) - (1 if end == "cancel" else 0))
    if end == "done":
        lease.slot.state.update(full, cache)
        lease.slot.state.serial_apc_hash = H
        pool.end_request(True)
    else:
        pool.mark_unfinished()
        pool.end_request(False)
    return route


A, B, C = ("pic", 1, (1, 4, 4)), ("pic", 2, (1, 4, 4)), ("pic", 3, (1, 4, 4))
T1, T2, T3 = _user(10, 300), _user(10, 320), _user(6, 340)


def _two_picture_chat(pool, chat="X"):
    """SYS, A, T1, B, T2 + answer, with points at the end of SYS (the
    anchor), between the pictures and after the second."""
    prompt, media = _items(SYS, A, T1, B, T2)
    b1, b2 = media[0].end + len(T1), media[1].end + 5
    _mturn(
        pool,
        prompt,
        media,
        chat=chat,
        points={len(SYS): "anchor", b1: "interval", b2: "interval"},
    )
    return prompt, media, b1, b2


VARIANTS = ["same", "appended", "reordered", "second_swapped", "removed"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_record_matches_only_where_the_media_below_are_equal(variant):
    """Scope 5 at pool level: the next turn of a two-picture chat.  The record
    matches at a boundary only where the media wholly below it are equal, in
    order; a read part holding a placeholder sends the request to 0."""
    pool = _pool(max_hot=3)
    prompt, media, b1, b2 = _two_picture_chat(pool)
    x = _chat(pool, "X")
    assert x.media == media and set(x.points) >= {len(SYS), b1, b2}
    turn = (list(ANSWER), T3)
    parts = {
        "same": (SYS, A, T1, B, T2) + turn,
        "appended": (SYS, A, T1, B, T2) + turn + (C, T1),
        "reordered": (SYS, B, T1, A, T2) + turn,
        "second_swapped": (SYS, A, T1, C, T2) + turn,
        "removed": (SYS, A, T1, T3),
    }[variant]
    tokens, new = _items(*parts)

    def identical(b):
        return pool.identical_below(x, tokens, H, b, new)

    assert identical(len(SYS))  # nothing below the first picture
    if variant == "same":
        assert identical(len(x.tokens))
        expected = ("live", len(x.tokens))
    elif variant == "appended":
        # Equal below the record's end; the turn adds a picture to read.
        assert identical(len(x.tokens))
        expected = ("cold", 0)
    elif variant == "reordered":
        assert not identical(b1) and not identical(b2)
        expected = ("cold", 0)  # every usable boundary leaves a picture to read
    elif variant == "second_swapped":
        # Reuse up to the first picture stays an identity; the read part
        # would hold the new picture, so the request is read from the start.
        assert identical(b1) and not identical(b2)
        expected = ("cold", 0)
    else:
        assert identical(b1)
        expected = ("live", b1)  # the text after the first picture is new
    restored, n, route = _mselect(pool, tokens, new, chat="X")
    assert route == expected, route
    pool.end_request(False)


def test_a_turn_whose_picture_was_swapped_leaves_the_old_record_as_a_branch():
    """The failure trace at pool level, the old record as scope 2 says for a
    chat served cold: it stays in place until the new one is stored, then is
    superseded, still usable for the old picture."""
    pool = _pool(max_hot=3)
    prompt, media, _, _ = _two_picture_chat(pool)
    old = _chat(pool, "X")
    head, new = _items(SYS, A, T1, C, T2)
    turn = head + list(ANSWER) + T3
    assert _mturn(pool, turn, new, chat="X") == ("cold", 0)
    assert old.superseded and old in pool.records
    assert _chat(pool, "X").media == new
    again = prompt + list(ANSWER) + T3
    restored, n, route = _mselect(pool, again, media, chat="Y")
    assert route == ("copy", len(old.tokens))
    pool.end_request(False)


def test_a_text_request_with_a_placeholder_id_matches_no_picture():
    """Scope 5: placeholder ids without media are an item of nothing; a
    request with a picture there does not match above them."""
    pool = _pool(max_hot=3)
    bare = SYS + [START] + [IMG] * 4 + [END] + T1
    nothing, reason = serial.media_items(CFG, bare, {"input_ids": mx.array([bare])})
    assert reason is None
    end = len(SYS) + 6
    _mturn(pool, bare, nothing, chat="X", points={end + 2: "interval"})
    x = _chat(pool, "X")
    picture_ids, picture = _items(SYS, A, T1)
    assert picture_ids == bare
    assert pool.identical_below(x, picture_ids, H, len(SYS), picture)
    assert not pool.identical_below(x, picture_ids, H, end + 2, picture)
    assert pool.identical_below(x, bare, H, end + 2, nothing)
    restored, n, route = _mselect(pool, picture_ids + T2, picture, chat="Y")
    assert route == ("cold", 0)
    pool.end_request(False)


def test_a_media_turn_that_fails_after_its_first_write_keeps_its_prompt_end():
    """Scope 1 with media: the cancelled turn keeps its prompt end, which
    carries the turn's media and is served only for them."""
    pool = _pool(max_hot=3)
    prompt, media = _items(SYS, A, T1)
    _mturn(pool, prompt, media, chat="X", end="cancel")
    x = _chat(pool, "X")
    assert x.boundary == len(prompt) and x.media == media
    retry = prompt + T3
    restored, n, route = _mselect(pool, retry, media, chat="X")
    assert route == ("live", len(prompt))
    pool.end_request(False)
    other, swapped = _items(SYS, C, T1)
    restored, n, route = _mselect(pool, other + T3, swapped, chat="X")
    assert route == ("cold", 0)
    pool.end_request(False)


def test_a_media_chats_record_compacted_expanded_and_copied_then_continued():
    """The media of a record travel with it: compacted, expanded again for
    its own chat, copied for another id; a text chat with the same system
    prompt starts from the root the image chat left."""
    pool = _pool(max_hot=3)
    prompt, media, b1, _ = _two_picture_chat(pool)
    x = _chat(pool, "X")
    assert pool._compacted(x, release=True) and not x.hot
    x = _chat(pool, "X")
    assert x.media == media
    nxt = prompt + list(ANSWER) + T3
    assert _mturn(pool, nxt, media, chat="X") == ("apc", len(prompt) + 3)
    x = _chat(pool, "X")
    assert x.hot and x.media == media
    # Another id: a copy, whose record keeps the media below its cut.
    fork = prompt[: b1 + 2]
    route = _mturn(pool, fork + _user(4, 360), media[:1], chat="Y")
    assert route == ("copy", b1)
    y = _chat(pool, "Y")
    assert y.media == media[:1] and _chat(pool, "X").media == media
    # A text chat with the same system prompt: from the root, no media.
    assert _mturn(pool, SYS + _user(8, 380), (), chat="T") == ("copy", len(SYS))
    assert _chat(pool, "T").media == ()


def test_one_id_for_a_text_chat_and_an_image_chat():
    """Scope 6 with media: the text chat continues the image chat's record in
    place below the picture; the whole old record is first kept as a
    compact copy, and the image chat's next turn is served from that copy,
    never from state of other media."""
    pool = _pool(max_hot=3)
    prompt, media, _, _ = _two_picture_chat(pool)
    old = _chat(pool, "X")
    text = SYS + _user(8, 380)
    assert _mturn(pool, text, (), chat="X") == ("live", len(SYS))
    assert _chat(pool, "X").media == ()
    kept = [r for r in pool.records if r is not _chat(pool, "X") and not r.root]
    assert [r.media for r in kept] == [media]
    assert len(kept[0].tokens) == len(old.tokens) or not _losses(pool)
    nxt = prompt + list(ANSWER) + T3
    restored, n, route = _mselect(pool, nxt, media, chat="X")
    assert n == len(prompt) + 3 and route[0] != "cold"
    pool.end_request(False)
    # A picture of the same size never gets that state.
    head, swapped = _items(SYS, A, T1, C, T2)
    restored, n, route = _mselect(pool, head + list(ANSWER) + T3, swapped, chat="X")
    assert route == ("cold", 0)
    pool.end_request(False)


def test_a_request_served_uncached_uses_and_leaves_no_record():
    """Scope 5: a request ``media_items`` cannot identify is served cold
    with its reason, in the route report and the memory line, and leaves
    nothing behind, even where its tokens match a record."""
    pool = _pool(max_hot=3)
    prompt, media = _items(SYS, A, T1)
    _mturn(pool, prompt, media, chat="X")
    before = [(r.chat_id, tuple(r.tokens)) for r in pool.records]
    windows = serial.MemoryWindows("r")
    pool.begin_request(windows)
    reports = []
    restored, n = pool.select(
        prompt + T3,
        extra_hash=H,
        maximum=len(prompt) + 2,
        capacity=FLOOR,
        chunk_size=512,
        suffix_is_text_only=lambda n: True,
        prime_rope=lambda: True,
        report=lambda route, b, layers=0, reason="none", replay=0: reports.append(
            (route, b, reason)
        ),
        chat_id="X",
        media=(),
        uncached="unknown_input:cross_features",
    )
    assert (restored, n) == (None, 0)
    assert reports == [("cold", 0, "uncached:unknown_input:cross_features")]
    lease, cache = pool.lease, _new_cache()
    pool.mark_written()
    _advance(cache, len(prompt) + len(T3))
    assert not pool.capture(len(prompt), cache, "prompt_end")
    lease.slot.state.update(prompt + T3, cache)
    lease.slot.state.serial_apc_hash = H
    pool.end_request(True)
    assert [(r.chat_id, tuple(r.tokens)) for r in pool.records] == before
    assert pool.request_report(windows)["uncached"] == "unknown_input:cross_features"


def test_text_offset_in_positions_maps_text_ids_through_expanded_media():
    """The retention plan counts the render's text ids; the worker maps its
    boundary through the admitted ids (one placeholder became four)."""
    text = SYS + [START, IMG, END] + T1
    ids = SYS + [START] + [IMG] * 4 + [END] + T1
    media = {IMG, VID}
    to = common.text_offset_in_positions
    assert to(text, ids, len(text), media) == len(ids)
    assert to(text, ids, len(SYS), media) == len(SYS)
    assert to(text, ids, len(text) - 3, media) == len(ids) - 3
    assert to(text, ids, len(SYS) + 2, media) == len(SYS) + 5  # after the run
    assert to(text, ids[:-1] + [999], len(text), media) is None  # other text
    # Between two media the text does not say where it lands: no plan.
    two = SYS + [IMG] + T1 + [IMG] + T2
    expanded = SYS + [IMG] * 4 + T1 + [IMG] * 4 + T2
    assert to(two, expanded, len(SYS) + 3, media) is None
    assert to(two, expanded, len(two), media) == len(expanded)
    plan = SessionRetention(len(text), lambda answer, ids: [1, 2], text_ids=text)
    plan = plan.in_positions(ids, media)
    assert plan.boundary == len(ids)
    assert plan.canonical_suffix_fn("a", ids) == [1, 2]
    bad = SessionRetention(len(text), lambda answer, ids: [IMG], text_ids=text)
    bad = bad.in_positions(ids, media)
    assert bad.canonical_suffix_fn("a", ids) is None  # a replay holds no media


# ===========================================================================
# End to end: a tiny Qwen 3.5 with a vision tower over HTTP
# ===========================================================================

SYSTEM = "Report. " + " ".join(f"word{i}" for i in range(30))
#: link -> (kind, seed, grid, seconds per grid); a link named "once:" may be
#: read only once in a test.
LINKS = {
    "http://media.test/a": ("image", 1, (1, 4, 4), None),
    "http://media.test/b": ("image", 2, (1, 4, 4), None),  # the size of a
    "once:http://media.test/c": ("image", 3, (1, 4, 4), None),
    "http://media.test/v": ("video", 4, (2, 4, 4), 1.0),
    "http://media.test/v-slow": ("video", 4, (2, 4, 4), 2.0),  # timing only
    "http://media.test/s1": ("audio", 11, 6, None),  # six frames of sound
    "http://media.test/s2": ("audio", 12, 6, None),
    "http://media.test/big": ("image", 5, (1, 16, 16), None),  # 64 ids
}


SOUND = 10  # the sound tokenizer's placeholder (Inkling's vocabulary is 64)


def media_tokenizer(size=256):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from mlx_vlm.tokenizer_utils import NaiveStreamingDetokenizer
    from mlx_vlm.utils import StoppingCriteria

    special = ["<unk>", "<eos>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    special += ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    special += ["<|audio|>"]
    vocab = special + ["user", "assistant", "system", "Invoice.", "note", "Report."]
    vocab += [f"word{i}" for i in range(size - len(vocab))]
    backend = Tokenizer(
        models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<eos>",
        additional_special_tokens=special[2:],
    )
    assert tk.convert_tokens_to_ids(special[6:]) == [START, END, IMG, VID, SOUND]
    # Thinking on: the prompt ends inside an open block, history keeps none
    # (an asymmetric rendering).
    tk.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}"
        "{% if m.role == 'assistant' %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}"
        "{% if m.content is string %}{{ m.content }}{% else %}"
        "{% for item in m.content %}"
        "{% if item.type == 'image' %}{{ '<|vision_start|><|image_pad|><|vision_end|>' }}"
        "{% elif item.type == 'video' %}{{ '<|vision_start|><|video_pad|><|vision_end|>' }}"
        "{% elif item.type == 'audio' %}{{ '<|audio|>' }}"
        "{% else %}{{ item.text }}{% endif %}{% endfor %}{% endif %}"
        "{{ '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n' }}"
        "{% if not enable_thinking %}{{ '\\n</think>\\n\\n' }}{% endif %}{% endif %}"
    )
    tk.detokenizer = NaiveStreamingDetokenizer(tk)
    tk.stopping_criteria = StoppingCriteria([1], tk)
    return tk


def media_model():
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.tests.test_native_retention_capacity import tiny_model

    config = tiny_model().config
    mx.random.seed(404)
    model = Model(
        ModelConfig(
            text_config=config.text_config,
            vision_config=config.vision_config,
            model_type="qwen3_5",
            vocab_size=256,
            image_token_id=IMG,
            video_token_id=VID,
            vision_start_token_id=START,
            vision_end_token_id=END,
        )
    )
    model.set_dtype(mx.float16)
    model.eval()
    return model


class _Processor:
    """``ResponseGenerator._cpu_preprocess`` for ``LINKS``: expands each
    placeholder by its grid and counts every read of a link."""

    def __init__(self):
        self.reads = {}

    def __call__(self, host, prompt, images=None, audio=None, videos=None, **kw):
        tk = host.processor
        for link in list(images or []) + list(videos or []):
            self.reads[link] = self.reads.get(link, 0) + 1
            if link.startswith("once:") and self.reads[link] > 1:
                raise OSError(f"{link} can be read once")
        sound = getattr(host.model.config, "audio_token_id", None)
        if sound is not None:
            return self.sounds(tk, prompt, audio or [], sound)
        pictures, clips = iter(images or []), iter(videos or [])
        ids, arrays = [], {"image": [], "video": []}
        for token in tk.encode(prompt, add_special_tokens=False):
            if token not in (IMG, VID):
                ids.append(token)
                continue
            link = next(pictures if token == IMG else clips, None)
            if link is None:  # a placeholder id the text itself holds
                ids.append(token)
                continue
            kind, seed, grid, seconds = LINKS[link]
            ids += [token] * (math.prod(grid) // 4)
            arrays[kind].append((_pixels(seed, math.prod(grid)), list(grid), seconds))
        out = {"input_ids": mx.array([ids]), "attention_mask": mx.ones((1, len(ids)))}
        if arrays["image"]:
            out["pixel_values"] = mx.concatenate([p for p, _, _ in arrays["image"]])
            out["image_grid_thw"] = mx.array([g for _, g, _ in arrays["image"]])
        if arrays["video"]:
            out["pixel_values_videos"] = mx.concatenate(
                [p for p, _, _ in arrays["video"]]
            )
            out["video_grid_thw"] = mx.array([g for _, g, _ in arrays["video"]])
            out["second_per_grid_ts"] = [s for _, _, s in arrays["video"]]
        return out

    def sounds(self, tk, prompt, links, sound):
        """Inkling: each clip's frames of mel ids, one placeholder each."""
        for link in links:
            self.reads[link] = self.reads.get(link, 0) + 1
        clips, ids, frames = iter(links), [], []
        for token in tk.encode(prompt, add_special_tokens=False):
            if token != sound:
                ids.append(token)
                continue
            _, seed, count, _ = LINKS[next(clips)]
            ids += [sound] * count
            # 8 channels of 4 buckets (the tiny model's table): an id past the
            # table is no error in MLX, it reads whatever memory follows.
            frames.append(
                mx.random.randint(0, 4, (1, count, 8), key=mx.random.key(seed))
            )
        out = {"input_ids": mx.array([ids]), "attention_mask": mx.ones((1, len(ids)))}
        if frames:
            sounds = mx.concatenate(frames, axis=1).astype(mx.int32)
            out["audio_input_ids"] = sounds
            out["audio_input_ids_mask"] = mx.ones(sounds.shape[:2], mx.bool_)
        return out


class _Observed:
    """Per request: the generated tokens, the reused prefix, the positions
    of every forward pass (along the sequence) and the vision tower's
    calls."""

    def __init__(self, monkeypatch):
        from mlx_vlm.models.qwen3_5.language import Qwen3_5Model
        from mlx_vlm.models.qwen3_5.vision import VisionModel

        self.requests = []
        api = importlib.import_module("mlx_vlm.generate")
        stream = api.stream_generate
        inner, tower = Qwen3_5Model.__call__, VisionModel.__call__
        seen = self

        def forward(model, inputs, *args, position_ids=None, **kwargs):
            out = inner(model, inputs, *args, position_ids=position_ids, **kwargs)
            if seen.requests and position_ids is not None:
                at = np.array(position_ids)
                # (3, B, L) for mRoPE; a decode step passes one (B, L) row.
                at = at[:, 0] if at.ndim == 3 else np.repeat(at[:1], 3, axis=0)
                seen.requests[-1]["positions"].append(at)
                last = out[0] if isinstance(out, tuple) else out
                seen.requests[-1]["rows"].append(
                    (at.shape[-1], np.array(last[0, -1].astype(mx.float32)))
                )
            return out

        def vision(model, *args, **kwargs):
            if seen.requests:
                seen.requests[-1]["pictures"] += 1
            return tower(model, *args, **kwargs)

        def observed(*args, **kwargs):
            entry = {
                "tokens": [],
                "cached": None,
                "positions": [],
                "rows": [],
                "pictures": 0,
            }
            seen.requests.append(entry)
            for chunk in stream(*args, **kwargs):
                if getattr(chunk, "finish_reason", None) is None:
                    entry["tokens"].append(int(chunk.token))
                entry["cached"] = int(getattr(chunk, "cached_tokens", 0) or 0)
                yield chunk

        from mlx_vlm.models.inkling.language import LanguageModel as Inkling

        sound = Inkling.__call__

        def heard(model, inputs=None, cache=None, *args, **kwargs):
            out = sound(model, inputs, cache, *args, **kwargs)
            source = kwargs.get("inputs_embeds")
            if source is None:
                source = kwargs.get("input_embeddings")
            if source is None:
                source = inputs
            if seen.requests and cache is not None and source is not None:
                width = int(source.shape[1])
                end = next(
                    int(leaf.offset)
                    for _, leaf in serial.cache_leaves(cache)
                    if hasattr(leaf, "offset")
                )
                at = np.repeat(np.arange(end - width, end)[None], 3, axis=0)
                logits = getattr(out, "logits", out)
                seen.requests[-1]["positions"].append(at)
                seen.requests[-1]["rows"].append(
                    (width, np.array(logits[0, -1].astype(mx.float32)))
                )
            return out

        monkeypatch.setattr(Inkling, "__call__", heard)
        monkeypatch.setattr(Qwen3_5Model, "__call__", forward)
        monkeypatch.setattr(VisionModel, "__call__", vision)
        monkeypatch.setattr(api, "stream_generate", observed)


def _positions(entry):
    return np.concatenate(entry["positions"], axis=-1)


def _content(text, *links):
    items = [{"type": "text", "text": text}]
    for link in links:
        if LINKS[link][0] == "image":
            items.append({"type": "image_url", "image_url": {"url": link}})
        elif LINKS[link][0] == "audio":
            audio = {"data": link, "format": "wav"}
            items.append({"type": "input_audio", "input_audio": audio})
        else:
            items.append({"type": "video_url", "video_url": {"url": link}})
    return items


def _ask(messages, chat, *, thinking=True, max_tokens=3, **body):
    from mlx_vlm.tests.test_native_retention_capacity import app

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/chat/completions",
                headers={"x-apc-tenant": "oracle-owner", "x-mlx-vlm-chat-id": chat},
                json=dict(
                    model="oracle-qwen",
                    messages=messages,
                    temperature=0,
                    max_tokens=max_tokens,
                    enable_thinking=thinking,
                    stream=True,
                    **body,
                ),
            )

    response = asyncio.run(request())
    if response.status_code != 200:
        return response.status_code, response.text
    frames = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    if frames and frames[-1] == "[DONE]":
        frames.pop()
    data = list(map(json.loads, frames))
    errors = [item["error"] for item in data if "error" in item]
    if errors:
        return 500, errors[0]
    choices = [c for item in data for c in item.get("choices", [])]
    return 200, "".join(c["delta"].get("content") or "" for c in choices)


def _serve(monkeypatch, script, *, serial_on=True, model=None, tokenizer=None):
    """Run ``script(host)`` on a fresh tiny worker; returns the observations,
    the link reads and what ``script`` returned."""
    from mlx_vlm.server import generation
    from mlx_vlm.tests.test_native_retention_capacity import worker

    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    reads = _Processor()
    with pytest.MonkeyPatch.context() as local:
        local.setattr(
            generation.ResponseGenerator,
            "_cpu_preprocess",
            lambda host, *a, **kw: reads(host, *a, **kw),
        )
        # The fake processor takes clips natively (no frame fallback).
        video = importlib.import_module("mlx_vlm.generate.video")
        local.setattr(video, "processor_handles_video", lambda processor: True)
        seen = _Observed(local)
        processor = tokenizer() if tokenizer else media_tokenizer()
        factory = model or media_model
        with worker(processor, factory, serial_on, False, 512) as (host, _):
            out = script(host)
    return seen, reads.reads, out


def _first(*links, text="note word40 word41"):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": _content(text, *links)},
    ]


def _next(messages, answer, text):
    return messages + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": text},
    ]


def _cold(monkeypatch, messages, **kw):
    seen, _, (status, _) = _serve(
        monkeypatch, lambda host: _ask(messages, "cold"), **kw
    )
    assert status == 200
    (entry,) = seen.requests
    assert entry["cached"] == 0
    return entry


def _same_run(warm, cold, atol=3e-2):
    """``warm`` is ``cold`` from its reused prefix on: the same tokens, the
    same positions for every token it read (prompt, decode, replay), and
    the same hidden states at every decode step (``atol``: float16 rows
    computed in other chunks)."""
    at = warm["cached"]
    same_positions = np.array_equal(_positions(warm), _positions(cold)[:, at:])
    decode = [r for w, r in warm["rows"] if w == 1]
    cold_decode = [r for w, r in cold["rows"] if w == 1]
    same_rows = len(decode) == len(cold_decode) and all(
        np.allclose(a, b, atol=atol) for a, b in zip(decode, cold_decode)
    )
    return warm["tokens"] == cold["tokens"] and same_positions and same_rows


def _plans(monkeypatch):
    """The retention plans the worker holds, in positions."""
    plans, in_positions = [], SessionRetention.in_positions

    def spy(self, ids, media_ids):
        plans.append(in_positions(self, ids, media_ids))
        return plans[-1]

    monkeypatch.setattr(SessionRetention, "in_positions", spy)
    return plans


def _system_ids():
    tk = media_tokenizer()
    return tk.encode(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n")


@pytest.mark.parametrize("link", ["http://media.test/a", "http://media.test/v"])
def test_a_media_chat_with_thinking_goes_on_from_its_record_as_a_cold_run(
    monkeypatch, link
):
    """The success trace (scope 5), for a picture and for a clip: thinking on,
    then two text turns.  Each text turn starts from the record at its plan's
    boundary, hands no picture to the model, reads only the new tokens, and
    matches a cold run of the same request token for token and position for
    position.  The media are read once per request.  A text chat with the
    same system prompt starts from the root the chat left.  Control: with a
    stale rope delta (a restore that primes the positions without the media
    grids) the same comparison fails."""
    plans = _plans(monkeypatch)
    m1 = _first(link)

    def chat(host, *, text_chat=True):
        status, a1 = _ask(m1, "X")
        m2 = _next(m1, a1, "Invoice. word50 word51")
        status2, a2 = _ask(m2, "X")
        m3 = _next(m2, a2, "Report. word52")
        status3, _ = _ask(m3, "X")
        assert (status, status2, status3) == (200, 200, 200)
        if text_chat:
            text = [m1[0], {"role": "user", "content": "Invoice. word60"}]
            assert _ask(text, "T")[0] == 200
        return m2, m3

    seen, reads, (m2, m3) = _serve(monkeypatch, chat)
    first, second, third, text = seen.requests
    assert first["cached"] == 0 and first["pictures"] == 1
    assert plans[0] is not None and plans[1] is not None  # media chats get a plan
    assert second["cached"] == plans[0].boundary > len(_system_ids()) + 4
    assert third["cached"] == plans[1].boundary
    assert second["pictures"] == third["pictures"] == 0
    assert reads == {link: 3}
    assert text["cached"] == len(_system_ids()) and text["pictures"] == 0
    for warm, messages in ((second, m2), (third, m3)):
        assert _same_run(warm, _cold(monkeypatch, messages))

    # Control: the positions primed without the grids (a stale rope delta).
    prime = dispatch._prime_cached_prefix_rope_state

    def stale(model, ids, mask, kwargs):
        grids = {k: kwargs.pop(k, None) for k in ("image_grid_thw", "video_grid_thw")}
        try:
            return prime(model, ids, mask, kwargs)
        finally:
            kwargs.update({k: v for k, v in grids.items() if v is not None})

    monkeypatch.setattr(dispatch, "_prime_cached_prefix_rope_state", stale)
    seen, _, _ = _serve(monkeypatch, lambda host: chat(host, text_chat=False))
    assert seen.requests[1]["cached"] == second["cached"]
    monkeypatch.setattr(dispatch, "_prime_cached_prefix_rope_state", prime)
    assert not _same_run(seen.requests[1], _cold(monkeypatch, m2))


@pytest.mark.parametrize(
    "link, other",
    [
        ("http://media.test/a", "http://media.test/b"),  # a picture of its size
        ("http://media.test/v", "http://media.test/v-slow"),  # timing only
    ],
)
def test_a_turn_whose_medium_was_swapped_is_read_from_the_start(
    monkeypatch, link, other
):
    """The failure trace (scope 5): in turn 3 the medium is replaced by one of
    the same size.  Nothing at or above it matches; the request is read
    from the start, encodes the new medium, and equals a cold run.  The old
    record stays, superseded once the new one is stored, and still serves
    the old medium.  Control (pictures): a cold run with the old picture
    is told apart."""
    m1 = _first(link)

    def chat(host):
        _, a1 = _ask(m1, "X")
        m2 = _next(m1, a1, "Invoice. word50 word51")
        _, a2 = _ask(m2, "X")
        old = _next(m2, a2, "Report. word52")
        swapped = json.loads(json.dumps(old).replace(link, other))
        assert _ask(swapped, "X")[0] == 200
        records = [
            SimpleNamespace(
                chat_id=r.chat_id,
                superseded=r.superseded,
                media=r.media,
                boundary=r.boundary,
            )
            for r in host.serial_pool.records
        ]
        assert _ask(old, "Y")[0] == 200
        return old, swapped, records

    seen, reads, (old, swapped, records) = _serve(monkeypatch, chat)
    third, again = seen.requests[2], seen.requests[3]
    assert third["cached"] == 0 and third["pictures"] == 1
    assert reads[other] == 1
    current = [r for r in records if r.chat_id == "X" and not r.superseded]
    branch = [r for r in records if r.chat_id == "X" and r.superseded]
    assert len(current) == len(branch) == 1
    assert current[0].media != branch[0].media and branch[0].media
    # The old medium is served from the superseded record, not encoded again.
    assert again["cached"] == branch[0].boundary and again["pictures"] == 0
    cold = _cold(monkeypatch, swapped)
    assert _same_run(third, cold)
    if LINKS[link][0] == "image":
        assert not _same_run(third, _cold(monkeypatch, old))


def sound_model():
    from mlx_vlm.models import inkling
    from mlx_vlm.tests.test_models import build_config, model_case

    config = build_config(inkling, model_case("inkling")["config"])
    config.audio_token_id = SOUND
    mx.random.seed(405)
    model = inkling.Model(config)
    model.eval()
    return model


def test_a_sound_chat_goes_on_from_its_record_and_a_new_sound_is_read_again(
    monkeypatch,
):
    """Scope 5 for a sound family (Inkling, whose ``audio_input_ids`` the
    old APC key missed): the text turn after a clip starts from the record
    and equals a cold run; a turn whose clip was replaced by another of its
    length is read from the start and equals a cold run.  Control: a cold
    run with the old clip is told apart."""
    sound = dict(model=sound_model, tokenizer=lambda: media_tokenizer(size=64))
    system = {"role": "system", "content": "Report. " + " ".join(["note"] * 20)}
    m1 = [system, {"role": "user", "content": _content("note", "http://media.test/s1")}]

    def chat(host):
        _, a1 = _ask(m1, "X", thinking=False)
        m2 = _next(m1, a1, "Invoice. note")
        assert _ask(m2, "X", thinking=False)[0] == 200
        swapped = json.loads(json.dumps(_next(m2, "", "Report.")).replace("s1", "s2"))
        assert _ask(swapped, "X", thinking=False)[0] == 200
        return m2, swapped

    seen, reads, (m2, swapped) = _serve(monkeypatch, chat, **sound)
    first, second, third = seen.requests
    assert first["cached"] == 0 and second["cached"] > len(_positions(first)[0]) - 8
    assert third["cached"] == 0
    assert reads == {"http://media.test/s1": 2, "http://media.test/s2": 1}

    def cold(messages):
        seen, _, (status, _) = _serve(
            monkeypatch, lambda host: _ask(messages, "C", thinking=False), **sound
        )
        assert status == 200
        return seen.requests[0]

    # Float32 logits: a run in other chunks differs by rounding only.
    assert _same_run(second, cold(m2), atol=1e-3)
    assert _same_run(third, cold(swapped), atol=1e-3)
    old = json.loads(json.dumps(swapped).replace("s2", "s1"))
    assert not _same_run(third, cold(old), atol=1e-3)


def test_a_link_that_can_be_read_once_serves_its_request(monkeypatch):
    """Scope 5: the serial route generates from the inputs its admission
    counted (the streamed preflight's).  Control: the legacy route
    (unchanged, C500) prepares them twice, so the same request fails there."""
    link = "once:http://media.test/c"
    seen, reads, (status, _) = _serve(monkeypatch, lambda host: _ask(_first(link), "X"))
    assert status == 200 and reads == {link: 1}
    assert seen.requests[0]["pictures"] == 1
    _, reads, (status, _) = _serve(
        monkeypatch, lambda host: _ask(_first(link), "X"), serial_on=False
    )
    assert status != 200 and reads == {link: 2}


def test_a_context_limit_just_below_the_expanded_length_refuses_as_legacy(
    monkeypatch,
):
    """The limit counts the admitted (expanded) ids, not the render's text
    ids: a request whose text fits but whose picture takes it one token past
    the limit is refused as on the legacy route, and the pool keeps
    nothing of it."""
    from mlx_vlm.tests.test_native_retention_capacity import LIMIT

    openai = importlib.import_module("mlx_vlm.server.openai")
    tk = media_tokenizer()

    def render(n):
        messages = _first("http://media.test/big", text=" ".join(["note"] * n))
        text = openai.apply_chat_template(
            tk,
            media_model().config,
            messages,
            num_images=1,
            num_audios=0,
            enable_thinking=True,
            **openai.get_cache_alignment_kwargs(),
        )
        return messages, len(tk.encode(text, add_special_tokens=False)) + 63

    n = LIMIT
    while render(n)[1] > LIMIT:
        n -= 1
    over, expanded = render(n + 1)
    assert expanded == LIMIT + 1 and expanded - 63 < LIMIT
    outcomes = []

    def script(host):
        status, body = _ask(over, "X")
        pool = getattr(host, "serial_pool", None)
        return status, body, list(pool.records) if pool is not None else []

    for serial_on in (True, False):
        seen, reads, (status, body, records) = _serve(
            monkeypatch, script, serial_on=serial_on
        )
        outcomes.append((status, "context" in str(body).lower()))
        assert records == [] and seen.requests == []
    assert outcomes[0] == outcomes[1] and outcomes[0][0] == 400, outcomes


# ===========================================================================
# Scope 10: penalties see the whole prompt
# ===========================================================================

PENALTIES = [
    dict(repetition_penalty=1.8),
    dict(presence_penalty=1.5),
    dict(frequency_penalty=1.5),
]


@pytest.mark.parametrize("mtp", [False, True], ids=["plain", "mtp"])
@pytest.mark.parametrize("penalty", PENALTIES, ids=lambda p: next(iter(p)))
def test_a_penalty_after_a_reused_prefix_reads_the_whole_prompt(penalty, mtp):
    """Scope 10 in generate_step: a 3-token new turn on a long reused prefix
    gets the logits of a cold run of the whole prompt, each penalty alone,
    with an MTP drafter configured too (a penalty makes it decode plainly).
    Control: without the prompt's history the same comparison fails."""
    from mlx_vlm.generate import ar
    from mlx_vlm.models import cache as cache_mod
    from mlx_vlm.tests.test_native_retention_capacity import tiny_model

    model = tiny_model()
    prompt = [(7 * i) % 240 + 10 for i in range(300)]
    drafter = dict(draft_model=object(), draft_kind="mtp") if mtp else {}

    def run(ids, cache=None, **kw):
        steps = ar.generate_step(
            mx.array([ids]),
            model,
            None,
            None,
            max_tokens=4,
            temperature=0.0,
            prompt_cache=cache,
            **penalty,
            **drafter,
            **kw,
        )
        out = [(int(t), np.array(lp.astype(mx.float32)).ravel()) for t, lp in steps]
        return [t for t, _ in out], [lp for _, lp in out]

    def warm(**kw):
        cache = cache_mod.make_prompt_cache(model.language_model)
        model.language_model(mx.array([prompt[:-3]]), cache=cache)
        mx.eval([c.state for c in cache])
        # As dispatch does before a warm prefill: positions of the whole prompt.
        dispatch._prime_cached_prefix_rope_state(model, mx.array([prompt]), None, kw)
        return run(prompt[-3:], cache, **kw)

    cold_tokens, cold_logprobs = run(prompt)
    tokens, logprobs = warm(_penalty_history=prompt)
    assert tokens == cold_tokens
    assert all(np.allclose(a, b, atol=5e-2) for a, b in zip(logprobs, cold_logprobs))
    _, blind = warm()
    assert np.abs(blind[0] - cold_logprobs[0]).max() > 0.1


def test_the_serial_route_hands_a_penalty_the_whole_prompt(monkeypatch):
    """Scope 10 through dispatch: a warm turn's generate_step gets the whole
    prompt as its history, and its tokens equal a cold run's."""
    from mlx_vlm.tests.test_native_retention_capacity import (
        tiny_model,
        tokenizer,
        worker,
    )

    histories, step = [], dispatch.generate_step

    def spy(input_ids, *args, **kwargs):
        history = kwargs.get("_penalty_history")
        histories.append((int(input_ids.size), history and len(history)))
        return step(input_ids, *args, **kwargs)

    monkeypatch.setattr(dispatch, "generate_step", spy)
    system = {"role": "system", "content": " ".join(["note edit Report."] * 60)}
    m1 = [system, {"role": "user", "content": "Invoice. note"}]

    def warm(host):
        _, a1 = _ask(m1, "X", thinking=False, repetition_penalty=1.8)
        m2 = _next(m1, a1, "edit note")
        _ask(m2, "X", thinking=False, repetition_penalty=1.8)
        return m2

    def serve(script):
        monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
        monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
        with pytest.MonkeyPatch.context() as local:
            seen = _Observed(local)
            with worker(tokenizer(), tiny_model, True, False, 512) as (host, _):
                return seen, script(host)

    seen, m2 = serve(warm)
    second = seen.requests[1]
    assert second["cached"] > 100
    # The cold turn and the canonical replays (no processor) carry none.
    ((width, history),) = [(w, h) for w, h in histories if h is not None]
    assert history == width + second["cached"]
    cold, _ = serve(lambda host: _ask(m2, "C", thinking=False, repetition_penalty=1.8))
    assert cold.requests[0]["cached"] == 0
    assert second["tokens"] == cold.requests[0]["tokens"]
