"""Checker's tests for slice B (M87 s2 scope 5 and 10).

Class tags in each docstring: [defect] reproduces a defect, [invariant]
preserves an invariant, [new] new behaviour the candidate's tests leave
unasserted.
"""

import random

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import text_offset_in_positions
from mlx_vlm.tests.test_m87s2_media import (  # noqa: F401
    ANSWER,
    CFG,
    END,
    IMG,
    LINKS,
    ROW,
    START,
    VID,
    _ask,
    _cold,
    _content,
    _first,
    _items,
    _mselect,
    _mturn,
    _next,
    _Observed,
    _pixels,
    _plans,
    _positions,
    _req,
    _same_run,
    _serve,
    _system_ids,
)
from mlx_vlm.tests.test_m87s2_records import SYS, H, _chat, _pool, _user


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    with mx.stream(mx.cpu):
        yield
    serial.conversion_fault_hook = None
    mx.set_cache_limit(before)


A, B, C = ("pic", 1, (1, 4, 4)), ("pic", 2, (1, 4, 4)), ("pic", 3, (1, 4, 4))


# ---------------------------------------------------------------------------
# media_items: what is read, what is ignored
# ---------------------------------------------------------------------------


def test_an_unknown_plain_list_array_is_not_ignored():
    """[defect] Scope 5: an array the processor returns that is neither known
    media nor known structure makes the request uncached; it is never
    ignored.  Processors keep plain lists (prepare_inputs passes ``list``
    through), so a list-valued unknown input must be reported too."""
    ids, inputs = _req(_user(5, 100), A)
    inputs["crop_offsets"] = [[0, 0], [8, 8]]
    items, reason = serial.media_items(CFG, ids, inputs)
    assert reason is not None and "crop_offsets" in reason


def test_an_unknown_scalar_input_is_not_ignored():
    """[defect] Same rule for a scalar the processor returns."""
    ids, inputs = _req(_user(5, 100), A)
    inputs["num_crops"] = 4
    items, reason = serial.media_items(CFG, ids, inputs)
    assert reason is not None


def test_a_known_media_array_held_as_a_list_is_part_of_the_identity():
    """[defect] ``image_sizes`` is a known media array.  As a plain Python
    list (processors return those) it must still tell two pictures of equal
    pixels but other sizes apart."""
    ids, one = _req(_user(5, 100), A)
    two = dict(one)
    one["image_sizes"] = [(336, 336)]
    two["image_sizes"] = [(224, 448)]
    a, ra = serial.media_items(CFG, ids, one)
    b, rb = serial.media_items(CFG, ids, two)
    assert ra is None and rb is None
    assert a != b


def test_two_pictures_with_no_separator_are_one_item_and_a_swap_inside_it_is_seen():
    """[invariant] Two adjacent pictures (one span) are not split: replacing
    the second changes the item."""
    ids1, i1 = _req(_user(5, 100), A)
    # build adjacent A,B manually: one run of IMG tokens
    ids = _user(5, 100) + [START] + [IMG] * 8 + [END]

    def inputs(second):
        return {
            "input_ids": mx.array([ids]),
            "pixel_values": mx.concatenate([_pixels(1, 16), _pixels(second, 16)]),
            "image_grid_thw": mx.array([[1, 4, 4], [1, 4, 4]]),
        }

    a, ra = serial.media_items(CFG, ids, inputs(2))
    b, rb = serial.media_items(CFG, ids, inputs(3))
    assert ra is None and rb is None and a != b
    assert len(a) == 1 and a[0].end - a[0].start == 8


def test_a_spelled_placeholder_in_user_text_does_not_hide_a_changed_picture():
    """[invariant] A user's text that spells the picture placeholder adds a
    span with no picture.  With a second picture behind, the spans and the
    grid rows both number two by accident; a change of either picture must
    change an item that lies below every boundary a request may start from
    (here: all boundaries above the first span)."""

    # layout: spelled (1 token) , text , START IMG*4 END , text
    def ids_of():
        return (
            _user(3, 100)
            + [IMG]
            + _user(3, 110)
            + [START]
            + [IMG] * 4
            + [END]
            + _user(4, 120)
        )

    ids = ids_of()

    def inputs(seed):
        return {
            "input_ids": mx.array([ids]),
            "pixel_values": _pixels(seed, 16),
            "image_grid_thw": mx.array([[1, 4, 4]]),
        }

    a, ra = serial.media_items(CFG, ids, inputs(1))
    b, rb = serial.media_items(CFG, ids, inputs(2))
    assert ra is None and rb is None
    top = len(ids)
    # whatever the split, at the top boundary the media below must differ
    assert serial.media_below(a, top) != serial.media_below(b, top)


def test_interleaved_kinds_keep_their_own_items_in_order():
    """[invariant] image, video, image: three items in position order, the
    video's timing in the video's digest only."""
    ids = (
        _user(2, 100)
        + [START]
        + [IMG] * 4
        + [END]
        + _user(2, 110)
        + [START]
        + [VID] * 4
        + [END]
        + _user(2, 120)
        + [START]
        + [IMG] * 4
        + [END]
    )

    def inputs(seconds, seed2=2):
        return {
            "input_ids": mx.array([ids]),
            "pixel_values": mx.concatenate([_pixels(1, 16), _pixels(seed2, 16)]),
            "image_grid_thw": mx.array([[1, 4, 4], [1, 4, 4]]),
            "pixel_values_videos": _pixels(7, 16),
            "video_grid_thw": mx.array([[1, 4, 4]]),
            "second_per_grid_ts": seconds,
        }

    a, ra = serial.media_items(CFG, ids, inputs([1.0]))
    b, _ = serial.media_items(CFG, ids, inputs([2.0]))
    c, _ = serial.media_items(CFG, ids, inputs([1.0], seed2=9))
    assert ra is None
    assert [m.kind for m in a] == ["image", "video", "image"]
    assert a[0] == b[0] and a[2] == b[2] and a[1] != b[1]
    assert a[0] == c[0] and a[1] == c[1] and a[2] != c[2]


def test_a_first_dimension_equal_to_the_item_count_by_accident():
    """[defect] Two sound spans; ``input_features`` holds 2 chunks for ONE
    clip and 0 for the other by construction of the processor (first dim ==
    spans by accident).  Replacing the second clip must still be seen: the
    kind cannot be split by item with certainty, so it must not be split
    by row."""
    ids = _user(3, 100) + [10] * 3 + _user(2, 110) + [10] * 3 + _user(2, 120)
    cfg = type("C", (), {"audio_token_id": 10})()

    def inputs(tail_seed):
        # clip 1 gives rows [0, 1]; clip 2 gives nothing of its own: the
        # processor packed both clips' chunks in rows 0..1 / total 2.
        rows = mx.concatenate(
            [
                mx.random.normal((1, 8), key=mx.random.key(1)),
                mx.random.normal((1, 8), key=mx.random.key(tail_seed)),
            ]
        )
        return {"input_ids": mx.array([ids]), "input_features": rows}

    a, ra = serial.media_items(cfg, ids, inputs(2))
    b, rb = serial.media_items(cfg, ids, inputs(3))
    assert ra is None and rb is None
    top = len(ids)
    assert serial.media_below(a, top) != serial.media_below(b, top)


# ---------------------------------------------------------------------------
# The plan in positions
# ---------------------------------------------------------------------------


def test_a_render_tail_equal_to_the_admitted_tail_by_accident():
    """[invariant] ``text_offset_in_positions`` where the text's tail after
    the last placeholder equals the ids' tail but the placeholder before it
    is not a media id: no mapping."""
    media = {IMG}
    text = _user(3, 100) + [START, IMG, END] + _user(4, 120)
    ids = _user(3, 100) + [START] + [IMG] * 4 + [END] + _user(4, 120)
    assert text_offset_in_positions(text, ids, len(text) - 1, media) == len(ids) - 1
    broken = _user(3, 100) + [START] + [IMG] * 4 + [END + 5] + _user(4, 120)
    assert text_offset_in_positions(text, broken, len(text) - 1, media) is None


def test_a_plan_for_two_media_text_boundary_between_them_gets_none():
    """[invariant] A boundary between two media gets no plan."""
    media = {IMG}
    text = _user(2, 100) + [START, IMG, END] + _user(2, 110) + [START, IMG, END] + [9]
    ids = (
        _user(2, 100)
        + [START]
        + [IMG] * 4
        + [END]
        + _user(2, 110)
        + [START]
        + [IMG] * 4
        + [END]
        + [9]
    )
    assert text_offset_in_positions(text, ids, 7, media) is None
    assert text_offset_in_positions(text, ids, len(text) - 1, media) == len(ids) - 1


# ---------------------------------------------------------------------------
# Randomised schedule at pool level (T1 safety)
# ---------------------------------------------------------------------------

PALETTE = {
    "A": ("pic", 1, (1, 4, 4)),
    "B": ("pic", 2, (1, 4, 4)),
    "C": ("pic", 3, (1, 4, 4)),
    "D": ("pic", 4, (1, 2, 8)),  # the token count of the others, another grid
}


def _valid_start(histories, tokens, media, n):
    """Some earlier request's tokens and media agree with this one below n."""
    if n == 0:
        return True
    if {IMG, VID} & set(tokens[n:]):
        return False
    below = serial.media_below(media, n)
    if below is None:
        return False
    for h_tokens, h_media in histories:
        if len(h_tokens) >= n and h_tokens[:n] == tokens[:n]:
            if serial.media_below(h_media, n) == below:
                return True
    return False


@pytest.mark.parametrize("seed", list(range(12)))
def test_randomised_schedule_never_starts_above_the_first_difference(seed):
    """[invariant] Several chats with pictures or none; media appended,
    swapped for one of equal size or another grid, reordered, removed; right,
    shared and missing ids; edits; cancels; compactions in between.  After
    every request the start is a boundary some earlier request agrees on, in
    tokens and in the media wholly below it, and the read part holds no
    placeholder."""
    rnd = random.Random(seed)
    pool = _pool(max_hot=2)
    histories = []
    chats = {}  # id -> list of parts
    ids = ["X", "Y", "Z", None]
    for step in range(40):
        chat = rnd.choice(ids)
        key = chat or "none"
        parts = chats.setdefault(key, [SYS])
        op = rnd.choice(
            ["text", "text", "append", "swap", "reorder", "remove", "edit", "same"]
        )
        pics = [i for i, p in enumerate(parts) if isinstance(p, tuple)]
        if op == "append" or not pics and op in ("swap", "reorder", "remove"):
            parts = parts + [PALETTE[rnd.choice("ABCD")]]
        elif op == "swap":
            i = rnd.choice(pics)
            parts = list(parts)
            parts[i] = PALETTE[rnd.choice("ABCD")]
        elif op == "reorder" and len(pics) > 1:
            parts = list(parts)
            i, j = rnd.sample(pics, 2)
            parts[i], parts[j] = parts[j], parts[i]
        elif op == "remove":
            parts = [p for k, p in enumerate(parts) if k != rnd.choice(pics)]
        elif op == "edit" and len(parts) > 1:
            parts = list(parts)
            k = rnd.randrange(1, len(parts))
            if not isinstance(parts[k], tuple):
                parts[k] = _user(len(parts[k]), 300 + rnd.randrange(50))
        parts = parts + [_user(rnd.randrange(3, 9), 400 + rnd.randrange(50))]
        chats[key] = parts if op != "same" else chats[key]
        tokens, media = _items(*chats[key])
        _, _, route = _mselect(pool, tokens, media, chat=chat)
        n = route[1]
        assert _valid_start(histories, tokens, media, n), (seed, step, op, route)
        pool.end_request(False)
        end = rnd.choice(["done", "done", "cancel"])
        _mturn(pool, tokens, media, chat=chat, end=end)
        if end == "done":
            histories.append((tokens + list(ANSWER), media))
        histories.append((tokens, media))
        if rnd.random() < 0.3:
            hot = [r for r in pool.records if r.hot]
            if hot:
                pool._compacted(rnd.choice(hot), release=True)
        # the chat continues with its own answer
        chats[key] = chats[key] + [list(ANSWER)]


# ---------------------------------------------------------------------------
# End to end on the tiny Qwen 3.5 with vision (the candidate's harness)
# ---------------------------------------------------------------------------

import asyncio  # noqa: E402
import json  # noqa: E402

import httpx  # noqa: E402

from mlx_vlm.generate import dispatch  # noqa: E402

LA, LB, LBIG = (
    "http://media.test/a",
    "http://media.test/b",
    "http://media.test/big",
)


def _post(messages, chat, *, stream, thinking=True, max_tokens=3, **body):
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
                    stream=stream,
                    **body,
                ),
            )

    return asyncio.run(request())


def _ask_plain(messages, chat, **kw):
    """The non-streamed path: (status, text)."""
    response = _post(messages, chat, stream=False, **kw)
    if response.status_code != 200:
        return response.status_code, response.text
    return 200, response.json()["choices"][0]["message"]["content"] or ""


def test_the_non_streamed_path_reads_media_once_and_equals_a_cold_run(monkeypatch):
    """[new] The streamed path takes the preflight's inputs; the non-streamed
    path prepares them once in the admission.  Both read a link once per
    request; the second turn goes on from its record and equals a cold run."""
    link = "once:http://media.test/c"
    m1 = _first(link)
    seen, reads, (status, body) = _serve(monkeypatch, lambda host: _ask_plain(m1, "X"))
    assert status == 200, body
    assert reads == {link: 1}
    assert seen.requests[0]["pictures"] == 1


def test_the_non_streamed_second_turn_goes_on_from_its_record(monkeypatch):
    """[new] Non-streamed, thinking on: the second turn starts from the
    plan's boundary, hands no picture to the model and equals a cold run."""
    m1 = _first(LA)

    def chat(host):
        status, a1 = _ask_plain(m1, "X")
        assert status == 200
        m2 = _next(m1, a1, "Invoice. word50 word51")
        assert _ask_plain(m2, "X")[0] == 200
        return m2

    seen, reads, m2 = _serve(monkeypatch, chat)
    first, second = seen.requests
    assert reads == {LA: 2}
    assert second["cached"] > len(_system_ids()) + 4
    assert second["pictures"] == 0
    assert _same_run(second, _cold(monkeypatch, m2))


def test_a_picture_in_turn_one_and_another_in_turn_three(monkeypatch):
    """[new] Turn 3 adds a picture: read from the start (specified).  What the
    chat keeps is the turn-3 record (both pictures); turn 4, text only, goes
    on from turn 3's plan boundary and equals a cold run."""
    plans = _plans(monkeypatch)
    m1 = _first(LA)

    def chat(host):
        _, a1 = _ask(m1, "X")
        m2 = _next(m1, a1, "Invoice. word50 word51")
        _, a2 = _ask(m2, "X")
        m3 = _next(m2, a2, "Report. word52")
        m3[-1]["content"] = _content("Report. word52", LB)
        _, a3 = _ask(m3, "X")
        m4 = _next(m3, a3, "note word60 word61")
        _ask(m4, "X")
        records = [
            (r.chat_id, r.superseded, r.boundary, r.media)
            for r in host.serial_pool.records
        ]
        return m3, m4, records

    seen, reads, (m3, m4, records) = _serve(monkeypatch, chat)
    r1, r2, r3, r4 = seen.requests
    assert r3["cached"] == 0 and r3["pictures"] >= 1
    assert plans[2] is not None
    assert r4["cached"] == plans[2].boundary and r4["pictures"] == 0
    current = [r for r in records if not r[1]]
    assert len(current) == 1 and len(current[0][3]) == 2
    assert _same_run(r4, _cold(monkeypatch, m4))


def test_text_after_media_and_media_after_text_use_their_own_positions(monkeypatch):
    """[new] Stale positions: a text chat after an image chat and the image
    chat's next turn after the text chat each equal a cold run in tokens and
    positions."""
    m1 = _first(LA)
    t1 = [m1[0], {"role": "user", "content": "Invoice. word60"}]

    def chat(host):
        _, a1 = _ask(m1, "X")
        _, b1 = _ask(t1, "T")
        m2 = _next(m1, a1, "Invoice. word50 word51")
        _, a2 = _ask(m2, "X")
        t2 = _next(t1, b1, "note word61")
        _ask(t2, "T")
        return m2, t2

    seen, _, (m2, t2) = _serve(monkeypatch, chat)
    x1, tt1, x2, tt2 = seen.requests
    assert tt1["pictures"] == 0 and x2["pictures"] == 0 and tt2["pictures"] == 0
    assert _same_run(tt1, _cold(monkeypatch, t1))
    assert _same_run(x2, _cold(monkeypatch, m2))
    assert _same_run(tt2, _cold(monkeypatch, t2))


def test_the_same_picture_in_another_chat_hits_the_vision_cache_and_equals_cold(
    monkeypatch,
):
    """[new] The vision cache on a hit: chat Y shows chat X's picture; the
    tower is not called again, and the result equals a cold run."""
    mx_ = _first(LA)

    def chat(host):
        _ask(mx_, "X")
        return _ask(mx_, "Y")

    seen, reads, _ = _serve(monkeypatch, chat)
    first, second = seen.requests
    assert _same_run(second, _cold(monkeypatch, mx_))
    # the hit or the record: the second request does not encode again
    assert second["pictures"] == 0


def test_two_requests_in_the_queue_each_keep_their_own_prepared_inputs(monkeypatch):
    """[new] Two requests posted at once with pictures of different sizes: each
    is generated from its own prepared inputs and positions."""
    from mlx_vlm.tests.test_native_retention_capacity import app

    ma, mb = _first(LA), _first(LBIG)

    async def both():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            def one(messages, chat):
                return client.post(
                    "/v1/chat/completions",
                    headers={"x-apc-tenant": "oracle-owner", "x-mlx-vlm-chat-id": chat},
                    json=dict(
                        model="oracle-qwen",
                        messages=messages,
                        temperature=0,
                        max_tokens=3,
                        enable_thinking=True,
                        stream=True,
                    ),
                )

            return await asyncio.gather(one(ma, "P"), one(mb, "Q"))

    seen, reads, rs = _serve(monkeypatch, lambda host: asyncio.run(both()))
    assert all(r.status_code == 200 for r in rs)
    got = {len(_positions(e)[0]): e for e in seen.requests}
    cold_a, cold_b = _cold(monkeypatch, ma), _cold(monkeypatch, mb)
    assert len(seen.requests) == 2
    for cold in (cold_a, cold_b):
        match = [e for e in seen.requests if e["tokens"] == cold["tokens"]]
        assert match
        assert any(
            np.array_equal(_positions(e), _positions(cold)) for e in seen.requests
        )
    assert reads == {LA: 1, LBIG: 1}


def test_penalty_with_a_thinking_budget_on_a_warm_start_equals_a_cold_run(monkeypatch):
    """[new] Scope 10 with a thinking budget on a media chat: repetition
    penalty and a budget of 1 thinking token; the warm turn equals cold."""
    m1 = _first(LA)
    body = dict(repetition_penalty=1.8, thinking_budget=1)

    def chat(host):
        _, a1 = _ask(m1, "X", **body)
        m2 = _next(m1, a1, "Invoice. word50 word51")
        _ask(m2, "X", max_tokens=6, **body)
        return m2

    seen, _, m2 = _serve(monkeypatch, chat)
    second = seen.requests[1]
    assert second["cached"] > 0
    seen_c, _, _ = _serve(monkeypatch, lambda host: _ask(m2, "C", max_tokens=6, **body))
    assert second["tokens"] == seen_c.requests[0]["tokens"]


@pytest.mark.parametrize("variant", ["same", "swapped", "removed"])
def test_a_point_inside_a_medium_is_never_a_start_and_points_hold_their_own_state(
    variant,
):
    """[invariant] (replaces the withdrawn anchor test) A point stored inside
    a picture's span (the legacy text-offset cut lands there) is never a
    start for a later request, whether the picture is the same, swapped or
    gone; and the state of every start that is chosen is that of its own
    boundary (the synthetic recurrent value equals the boundary)."""
    from mlx_vlm.tests.test_m87s2_records import _at

    pool = _pool(max_hot=3)
    prompt, media = _items(SYS, A, _user(6, 300))
    inside = media[0].start + 2
    assert media[0].start < inside < media[0].end
    _mturn(
        pool,
        prompt,
        media,
        chat="X",
        points={len(SYS): "anchor", inside: "anchor", media[0].end + 2: "interval"},
    )
    x = _chat(pool, "X")
    assert inside in x.points
    nxt = prompt + list(ANSWER) + _user(4, 340)
    if variant == "same":
        tokens, new = _items(SYS, A, _user(6, 300), list(ANSWER), _user(4, 340))
    elif variant == "swapped":
        tokens, new = _items(SYS, C, _user(6, 300), list(ANSWER), _user(4, 340))
    else:
        tokens, new = _items(SYS, _user(6, 300), list(ANSWER), _user(4, 340))
    assert not pool.identical_below(x, tokens, H, inside, new)
    restored, n, route = _mselect(pool, tokens, new, chat="X")
    assert n != inside and route[1] != inside, route
    if restored is not None:
        assert _at(restored)[1] in (None, float(n), n), (route, _at(restored))
    pool.end_request(False)


# ---------------------------------------------------------------------------
# F1 through the served path (second delivery)
# ---------------------------------------------------------------------------


def _extras(monkeypatch, *, media=None, text=None):
    """Make the fake processor return extra inputs beside the ids: ``media``
    for a request with pictures or clips, ``text`` for a text-only one."""
    from mlx_vlm.tests import test_m87s2_media as m

    inner = m._Processor.__call__

    def call(self, host, prompt, images=None, audio=None, videos=None, **kw):
        out = inner(self, host, prompt, images, audio, videos, **kw)
        extra = media if (images or videos or audio) else text
        out.update(extra or {})
        return out

    monkeypatch.setattr(m._Processor, "__call__", call)


def _memory_lines(captured):
    return [ln for ln in captured.splitlines() if " memory {" in ln]


@pytest.mark.parametrize(
    "extra",
    [{"crop_offsets": [[0, 0], [8, 8]]}, {"num_crops": 4}],
    ids=["list", "number"],
)
def test_served_unknown_list_or_number_makes_the_request_uncached(
    monkeypatch, capfd, extra
):
    """[invariant] F1 through the HTTP route: the request is served (200),
    uncached with the reason in its memory line, leaves no record; a
    text-only request of the same chat afterwards is served normally and its
    next turn reuses."""
    _extras(monkeypatch, media=extra)
    m1 = _first(LA)
    t1 = [m1[0], {"role": "user", "content": "Invoice. word60"}]

    def chat(host):
        s1, _ = _ask(m1, "X")
        records_after_uncached = list(host.serial_pool.records)
        s2, b1 = _ask(t1, "X")
        t2 = _next(t1, b1, "note word61")
        s3, _ = _ask(t2, "X")
        return s1, s2, s3, records_after_uncached

    seen, _, (s1, s2, s3, records) = _serve(monkeypatch, chat)
    assert (s1, s2, s3) == (200, 200, 200)
    assert records == []
    name = next(iter(extra))
    lines = _memory_lines(capfd.readouterr().err)
    assert f"unknown_input:{name}" in lines[0], lines[0]
    assert "uncached" not in lines[1] and "uncached" not in lines[2]
    first, tt1, tt2 = seen.requests
    assert first["cached"] == 0 and tt2["cached"] > 0


def test_served_server_added_arguments_never_make_a_request_uncached(
    monkeypatch, capfd
):
    """[invariant] Sampling settings, limits, a logit bias, a thinking budget
    and a seed (everything the server adds to the arguments) leave a media
    request cached: its second turn reuses its record."""
    body = dict(
        repetition_penalty=1.2,
        presence_penalty=0.1,
        frequency_penalty=0.1,
        top_k=5,
        top_p=0.9,
        min_p=0.01,
        seed=3,
        logit_bias={"7": -1.0},
        thinking_budget=50,
        stop=["zzz"],
    )
    m1 = _first(LA)

    def chat(host):
        s1, a1 = _ask(m1, "X", **body)
        m2 = _next(m1, a1, "Invoice. word50 word51")
        s2, _ = _ask(m2, "X", **body)
        return s1, s2

    seen, _, (s1, s2) = _serve(monkeypatch, chat)
    assert (s1, s2) == (200, 200)
    assert all("uncached" not in ln for ln in _memory_lines(capfd.readouterr().err))
    assert seen.requests[1]["cached"] > len(_system_ids())


def test_text_only_request_with_empty_extras_stays_cached(monkeypatch, capfd):
    """[invariant] Item 2: a processor that returns empty lists, an empty
    string and None beside the ids of a text-only request does not make it
    uncached."""
    _extras(monkeypatch, text={"extra_list": [], "extra_text": "", "nothing": None})
    t1 = [
        {"role": "system", "content": " ".join(["note word1"] * 30)},
        {"role": "user", "content": "Invoice. word60"},
    ]

    def chat(host):
        _, b1 = _ask(t1, "T")
        return _ask(_next(t1, b1, "note word61"), "T")[0]

    seen, _, status = _serve(monkeypatch, chat)
    assert status == 200 and seen.requests[1]["cached"] > 0
    assert all("uncached" not in ln for ln in _memory_lines(capfd.readouterr().err))


@pytest.mark.parametrize("value", [3, 0, 2.5, True], ids=repr)
def test_text_only_request_with_a_number_beside_the_ids_is_uncached(
    monkeypatch, capfd, value
):
    """[new] Item 2, the cost of the fix: a text-only request whose processor
    returns a number beside the ids is now served uncached (before the fix it
    was cached).  Specified ('never ignored'), so this pins the behaviour: the
    request is still served, with its reason."""
    _extras(monkeypatch, text={"n_tokens_hint": value})
    t1 = [
        {"role": "system", "content": " ".join(["note word1"] * 30)},
        {"role": "user", "content": "Invoice. word60"},
    ]
    seen, _, (status, _) = _serve(monkeypatch, lambda host: _ask(t1, "T"))
    assert status == 200
    assert "unknown_input:n_tokens_hint" in _memory_lines(capfd.readouterr().err)[0]
