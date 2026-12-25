"""M87 stage 2, scopes 1-4, 6 and 8: chat records with rewind points.

Synthetic hybrid caches (a KV layer, a recurrent ``ArraysCache`` layer, a KV
layer) drive ``SerialSlotPool``.  A recurrent leaf holds its offset as its
value, so a cut that restores the wrong state shows as a wrong number.  A
scripted reader stands in for resident bytes where a schedule needs one.
"""

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm

H = 11
FLOOR = 1024
SYS = list(range(100, 140))  # a shared system prompt: 40 tokens


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    with mx.stream(mx.cpu):
        yield
    serial.conversion_fault_hook = None
    mx.set_cache_limit(before)


# -- caches ------------------------------------------------------------------
def _advance(cache, to):
    """Write positions up to ``to``: KV rows, and the recurrent state in place
    (its list is mutated, so a point aliasing it would change too)."""
    for _, leaf in serial.cache_leaves(cache):
        if isinstance(leaf, lm.ArraysCache):
            leaf.cache[0] = mx.full((1, 4, 8), float(to), dtype=mx.float16)
            leaf.cache[1] = mx.full((1, 4, 8), -float(to))
            mx.eval(leaf.cache)
        elif to > leaf.offset:
            start, count = leaf.offset, to - leaf.offset
            x = mx.arange(start * 32, to * 32).reshape(1, 1, count, 32)
            leaf.update_and_fetch(
                ((x % 53 - 26) / 16).astype(mx.float16),
                ((x % 31 - 15) / 32).astype(mx.float16),
            )
            mx.eval(leaf.state)


def _recurrent_layer():
    layer = lm.ArraysCache(2)
    layer.cache = [mx.zeros((1, 4, 8), dtype=mx.float16), mx.zeros((1, 4, 8))]
    return layer


def _new_cache(*, hybrid=True, floor=FLOOR):
    if not hybrid:
        return [lm.PreallocKVCache(floor), lm.PreallocKVCache(floor)]
    return [lm.PreallocKVCache(floor), _recurrent_layer(), lm.PreallocKVCache(floor)]


def _at(cache):
    """``(kv offsets, recurrent value)`` of a cache."""
    offsets, value = [], None
    for _, leaf in serial.cache_leaves(cache):
        if isinstance(leaf, lm.ArraysCache):
            value = int(leaf.cache[0][0, 0, 0].item())
        else:
            offsets.append(int(leaf.offset))
    return offsets, value


# -- the pool ----------------------------------------------------------------
class _Bytes:
    """Scripted resident bytes: ``base`` + every record."""

    def __init__(self, base=0):
        self.base, self.pool = base, None

    def __call__(self):
        return self.base + sum(r.nbytes() for r in self.pool.records)


def _pool(max_hot=2, *, limit=64 << 30, base=0):
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    reader = _Bytes(base)
    pool = serial.SerialSlotPool(
        manager,
        max_hot=max_hot,
        limit_bytes=limit,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reserve_bytes=0,
        reader=reader,
    )
    reader.pool = pool
    return pool


def _select(pool, tokens, *, chat=None, extra_hash=H):
    reports = []
    restored, n = pool.select(
        list(tokens),
        extra_hash=extra_hash,
        maximum=len(tokens) - 1,
        capacity=FLOOR,
        chunk_size=512,
        suffix_is_text_only=lambda n: True,
        prime_rope=lambda: True,
        report=lambda route, b, layers=0, reason="none", replay=0: reports.append(
            (route, b)
        ),
        chat_id=chat,
    )
    return restored, n, (reports[-1] if reports else (None, 0))


def _turn(pool, prompt, answer=(7, 8, 9), *, chat=None, points=None, end="done"):
    """One request: route, prefill to the prompt end (capturing ``points``
    and the prompt end on the way), answer, end.  ``end``: ``done``,
    ``cancel`` (after the first write) or ``unwritten``.  Returns the route."""
    restored, n, route = _select(pool, prompt, chat=chat)
    lease = pool.lease
    cache = restored if restored is not None else _new_cache()
    if end == "unwritten":
        pool.end_request(False)
        return route
    pool.mark_written()
    for b, kind in sorted((points or {}).items()):
        if b > n:
            _advance(cache, b)
            pool.capture(b, cache, kind)
    _advance(cache, len(prompt))
    pool.capture(len(prompt), cache, "prompt_end")
    full = list(prompt) + list(answer)
    _advance(cache, len(full) - (1 if end == "cancel" else 0))
    if end == "done":
        lease.slot.state.update(full, cache)
        lease.slot.state.serial_apc_hash = H
        pool.end_request(True)
    else:
        pool.mark_unfinished()
        pool.end_request(False)
    return route


def _chat(pool, chat):
    """The chat's current (not superseded) record."""
    found = [r for r in pool.records if r.chat_id == chat and not r.superseded]
    assert len(found) == 1, found
    return found[0]


def _losses(pool):
    return [(e["chat_boundary"], e["reason"]) for e in pool.log]


def _fingerprint(record):
    return (
        record.tokens,
        record.hot,
        id(record.layers),
        [id(layer) for layer in record.layers],
        _at(record.layers),
        dict(record.points),
        record.superseded,
    )


def _user(n, start):
    return list(range(start, start + n))


# ---------------------------------------------------------------------------
# The two traces
# ---------------------------------------------------------------------------


def _x_and_y(pool):
    """Chat X (three tool turns after its first) and chat Y from the root."""
    p1 = SYS + _user(10, 200)
    _turn(pool, p1, chat="X", points={len(SYS): "anchor"})
    x = _chat(pool, "X")
    tool_turns = []
    for i in range(3):
        before = (id(x.layers), [id(layer) for layer in x.layers])
        route = _turn(pool, list(x.tokens) + _user(5, 300 + 10 * i), chat="X")
        tool_turns.append(route)
        assert _chat(pool, "X") is x  # its own record moves: no copy
        assert (id(x.layers), [id(layer) for layer in x.layers]) == before
        assert pool.snapshot()["kv_backings"] == pool.snapshot()["record_count"]
    x_before = _fingerprint(x)
    route = _turn(pool, SYS + _user(12, 600), chat="Y")
    return x, x_before, tool_turns, route


def test_the_success_trace():
    pool = _pool(max_hot=1)
    x, x_before, tool_turns, y_route = _x_and_y(pool)
    assert [r[0] for r in tool_turns] == ["live"] * 3
    assert len(pool.records) == 2 and pool.snapshot()["kv_backings"] == 2

    # Y starts from the root: copied; X's tokens, KV and points untouched.
    assert y_route == ("copy", len(SYS))
    y = _chat(pool, "Y")
    assert y.tokens[: len(SYS)] == tuple(SYS) and y.hot
    tokens, _, _, _, at, points, superseded = x_before
    assert (x.tokens, _at(x.layers), dict(x.points), x.superseded) == (
        tokens,
        at,
        points,
        superseded,
    )
    assert len(SYS) in x.roots and len(SYS) in y.roots
    # X is compacted for Y (one hot record): its KV stays, compact.
    assert not x.hot and x.layers is not None
    assert _losses(pool) == []

    # X returns: its own record is expanded with its points.
    points = dict(x.points)
    route = _turn(pool, list(x.tokens) + _user(6, 700), chat="X")
    assert route == ("apc", len(tokens)) and _chat(pool, "X") is x and x.hot
    assert all(x.points[b] is p for b, p in points.items() if b in x.points)
    assert len(SYS) in x.points

    # An edit two user turns back is served from a point; the old branch stays
    # as a compact record of its own.
    old = x.tokens
    edit = [b for b, p in x.points.items() if "retained" in p.kinds][-3]
    restored, n, route = _select(pool, list(old[:edit]) + _user(4, 800), chat="X")
    assert route == ("live", edit) and n == edit
    assert _at(restored) == ([edit, edit], edit)  # A1: the point, not the tail
    branch = [r for r in pool.records if r.tokens == old]
    assert len(branch) == 1 and not branch[0].hot and branch[0].chat_id is None
    pool.end_request(False)
    assert _losses(pool) == []


def test_the_failure_trace():
    pool = _pool(max_hot=1)
    x, _, _, _ = _x_and_y(pool)
    _turn(pool, list(x.tokens) + _user(6, 700), chat="X")
    _turn(pool, list(_chat(pool, "Y").tokens) + _user(3, 900), chat="Y")
    assert not x.hot  # X is compact: an edit below it is a prefix copy
    before = _fingerprint(x)
    old = x.tokens
    edit = [b for b, p in x.points.items() if "retained" in p.kinds][-3]

    def fault(kind, layer):
        if kind == "restore" and layer == 1:  # a middle layer of every copy
            raise RuntimeError("injected")

    serial.conversion_fault_hook = fault
    records = list(pool.records)
    restored, n, route = _select(pool, list(old[:edit]) + _user(4, 800), chat="X")
    # The request is still answered, cold; nothing half done is reachable.
    assert (restored, n, route) == (None, 0, ("cold", 0))
    assert pool.records == records and _fingerprint(x) == before
    serial.conversion_fault_hook = None
    pool.end_request(False)  # never written: nothing changes
    assert pool.records == records and _fingerprint(x) == before

    # X's next turn finds its old record.
    route = _turn(pool, list(old) + _user(2, 950), chat="X")
    assert route == ("apc", len(old)) and _chat(pool, "X") is x


# ---------------------------------------------------------------------------
# Traps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("end", ["unwritten", "error_before_any_point"])
def test_a_failed_request_leaves_the_chats_old_record_in_place(end):
    pool = _pool(max_hot=1)
    _turn(pool, SYS + _user(10, 200), chat="X", points={len(SYS): "anchor"})
    _turn(pool, _user(50, 600), chat="Z")  # X is compacted
    x = _chat(pool, "X")
    before = _fingerprint(x)
    restored, n, route = _select(pool, SYS + _user(3, 500), chat="X")
    assert route[0] == "copy" and not x.superseded  # not before it is stored
    if end != "unwritten":
        pool.mark_written()
        _advance(restored, len(SYS) + 1)  # below every end point of the copy
        pool.mark_unfinished()
    pool.end_request(False)
    assert _fingerprint(x) == before and _chat(pool, "X") is x


@pytest.mark.parametrize("chat", ["Z", None])
def test_a_longer_match_in_another_chats_record_is_copied_never_cut(chat):
    pool = _pool()
    p1 = SYS + _user(10, 200)
    _turn(pool, p1, chat="X", points={45: "interval"})
    x = _chat(pool, "X")
    before = _fingerprint(x)
    restored, n, route = _select(pool, SYS + _user(5, 200) + [999], chat=chat)
    assert route == ("copy", 45) and _at(restored) == ([45, 45], 45)
    assert _fingerprint(x) == before and x.hot
    pool.end_request(False)


def test_the_id_alone_never_makes_or_refuses_a_match():
    pool = _pool()
    _turn(pool, SYS + _user(10, 200), chat="X")
    x = _chat(pool, "X")
    # The same id with other tokens or another salt: no match.
    assert _select(pool, _user(60, 600), chat="X")[2] == ("cold", 0)
    pool.end_request(False)
    assert _select(pool, list(x.tokens) + [5], chat="X", extra_hash=H + 1)[2] == (
        "cold",
        0,
    )
    pool.end_request(False)
    # Another id with the same tokens: served (from a copy).
    assert _select(pool, list(x.tokens) + [5], chat="Q")[2] == ("copy", x.boundary)
    pool.end_request(False)


@pytest.mark.parametrize("route", ["live", "apc", "copy", "cold"])
def test_a_cancel_after_the_first_write_leaves_the_latest_prompt_end(route):
    pool = _pool(max_hot=1)
    first = SYS + _user(10, 200)
    if route != "cold":
        _turn(pool, first, chat="X")
    if route == "apc":
        _turn(pool, SYS + _user(10, 400), chat="Z")  # X is compacted
    prompt = first + [7, 8, 9] + _user(5, 300) if route != "cold" else first
    chat = "W" if route == "copy" else "X"
    assert _turn(pool, prompt, chat=chat, end="cancel")[0] == route
    record = _chat(pool, chat)
    assert record.tokens == tuple(prompt)  # never part of the answer
    assert _at(record.layers) == ([len(prompt)] * 2, len(prompt))
    assert "abnormal_exit" not in {reason for _, reason in _losses(pool)}


def test_slot_shortage_and_memory_shortage_at_once():
    probe = _pool()
    _turn(probe, SYS + _user(10, 200), chat="P")
    hot = _chat(probe, "P")
    floor, (_, stage, _) = hot.nbytes(), probe._compact_plan(hot)
    assert probe._compacted(hot, release=True)
    compact = hot.nbytes()

    # O (compact, oldest) and X (hot): a third chat needs a slot (max_hot 1)
    # and a floor.  Compacting X makes the slot (its staging fits beside O);
    # the floor then needs O gone too.
    limit = floor + stage + compact
    pool = _pool(max_hot=1, limit=limit)
    _turn(pool, SYS + _user(10, 400), chat="O")
    _turn(pool, SYS + _user(10, 200), chat="X")
    o, x = _chat(pool, "O"), _chat(pool, "X")
    assert not o.hot and x.hot and _losses(pool) == []
    pool.floor_bytes = limit - compact - compact // 2  # the cold floor's charge
    assert _select(pool, _user(60, 600), chat="N")[2] == ("cold", 0)
    assert not x.hot and x in pool.records  # compacted, not dropped
    assert o not in pool.records and _losses(pool) == [(o.boundary, "evicted")]
    pool.end_request(False)


def test_a_compaction_that_finds_no_room_drops_its_own_chat_only_as_scope_4d():
    pool = _pool(max_hot=2)
    _turn(pool, SYS + _user(10, 200), chat="X")  # the oldest: (d) names it
    _turn(pool, SYS + _user(10, 400), chat="N")
    x, n = _chat(pool, "X"), _chat(pool, "N")
    pool.limit_bytes = pool.resident()  # no room for any staging
    boundary = x.boundary
    pool.evict_for_count(keep=1)
    assert x not in pool.records and _losses(pool) == [(boundary, "evicted")]
    assert n.hot and n in pool.records  # newer: never dropped for X's compaction

    # With room from an OLDER record, that record goes and the chat is compacted.
    pool = _pool(max_hot=2)
    _turn(pool, SYS + _user(10, 600), chat="O")
    _turn(pool, SYS + _user(10, 200), chat="X")
    o = _chat(pool, "O")
    assert pool._compacted(o, release=True)
    _turn(pool, SYS + _user(10, 400), chat="N")
    x, n = _chat(pool, "X"), _chat(pool, "N")
    _, stage, _ = pool._compact_plan(x)
    pool.limit_bytes = pool.resident() - o.nbytes() + stage
    pool.evict_for_count(keep=1)
    assert _losses(pool) == [(o.boundary, "evicted")]
    assert not x.hot and x in pool.records and n.hot


def test_dropping_compacting_or_leaving_a_root_renews_no_recency():
    pool = _pool(max_hot=3)
    _turn(pool, SYS + _user(10, 200), chat="X", points={len(SYS): "anchor"})
    _turn(pool, SYS + _user(10, 400), chat="Y")  # copies X's root
    x, y = _chat(pool, "X"), _chat(pool, "Y")
    used = x.points[len(SYS)].used
    assert used > 0
    _turn(pool, _user(30, 600), chat="Z")
    z = _chat(pool, "Z")
    ticks = {id(r): r.last_used for r in pool.records}

    assert pool._compacted(x, release=True)  # compaction renews nothing
    assert x.last_used == ticks[id(x)]
    pool._drop(y, "evicted")  # X still holds the root: none left
    assert len(pool.records) == 2
    pool._drop(x, "evicted")  # the last holder: the root stays, at its use
    (root,) = [r for r in pool.records if r.root]
    assert root.tokens == tuple(SYS) and root.last_used == used
    assert z.last_used == ticks[id(z)] and root.last_used < z.last_used
    # The root ranks at its use: (d) takes it before the newer chat.
    assert pool._drop_order() == [root, z]


# ---------------------------------------------------------------------------
# Scope 1: records, points, cuts
# ---------------------------------------------------------------------------


def test_a_nested_cache_list_is_captured_and_cut_leaf_by_leaf():
    def nested():
        return [lm.CacheList(lm.KVCache(), _recurrent_layer())]

    layers = nested()
    _advance(layers, 10)
    point = serial.capture_point(layers, 10, "prompt_end")
    assert point.states and point.nbytes > 0  # the nested recurrent leaf
    _advance(layers, 20)
    serial.cut_layers(layers, 10, point)
    assert _at(layers) == ([10], 10)
    _advance(layers, 30)  # writes in place: the point is not aliased
    serial.cut_layers(layers, 10, point)
    assert _at(layers) == ([10], 10)

    # Negative control: without the point the nested leaf cannot be cut, and
    # the CacheList's own trim would leave its recurrent state at 30.
    other = nested()
    _advance(other, 30)
    with pytest.raises(serial.ConversionError):
        serial.cut_layers(other, 10, None)
    assert serial.cuttable(other) and serial.needs_points(other)


def test_an_edit_between_points_on_a_kv_only_layout_is_any_cut():
    pool = _pool()
    restored, _, _ = _select(pool, SYS + _user(30, 200), chat="X")
    cache = _new_cache(hybrid=False)
    pool.mark_written()
    _advance(cache, 70)
    pool.capture(70, cache, "prompt_end")
    _advance(cache, 73)
    pool.lease.slot.state.update(SYS + _user(30, 200) + [7, 8, 9], cache)
    pool.end_request(True)
    restored, n, route = _select(pool, SYS + _user(17, 200) + [999], chat="Q")
    assert route == ("copy", 57) and _at(restored)[0] == [57, 57]
    pool.end_request(False)


def test_kept_points_follow_the_legacy_boundaries_then_newest():
    def p(b, *kinds):
        return serial.RewindPoint(b, kinds=frozenset(kinds))

    points = {b: p(b, "retained") for b in (10, 20, 30, 40, 50)}
    points.update({5: p(5, "anchor"), 45: p(45, "prompt_end")})
    points.update({15: p(15, "divergence"), 25: p(25, "prompt_end")})
    points.update({b: p(b, "interval") for b in (12, 33, 47, 60)})
    kept = serial.kept_points(points, 50, roots={12})
    # Last three retained, latest anchor / prompt end / divergence, a root,
    # then newest first up to RECORD_POINTS; nothing above the boundary.
    assert sorted(kept) == [5, 12, 15, 30, 40, 45, 47, 50]
    assert len(kept) == serial.RECORD_POINTS


def test_superseded_records_are_dropped_first():
    pool = _pool(max_hot=3)
    _turn(pool, _user(50, 600), chat="A")  # the oldest
    _turn(pool, SYS + _user(10, 200), chat="X")
    _turn(pool, SYS + _user(10, 400), chat="X")  # supersedes the first X
    old = [r for r in pool.records if r.superseded]
    assert len(old) == 1 and old[0].chat_id == "X"
    assert pool.make_room(pool.limit_bytes - pool.resident() + old[0].nbytes())
    assert old[0] not in pool.records and _chat(pool, "A") in pool.records


def _three_chats_and_a_branch():
    """X is edited last, with room to keep its old version: the branch is the
    most recently used idle record but X itself."""
    pool = _pool(max_hot=4)
    for i, chat in enumerate("ABX"):
        prompt = _user(40, 200 * (i + 1)) + _user(10, 5)
        _turn(pool, prompt, chat=chat, points={30: "anchor"})
    x = _chat(pool, "X")
    _turn(pool, list(x.tokens[:30]) + _user(20, 900), chat="X", points={})
    (branch,) = [r for r in pool.records if r.branch]
    assert _losses(pool) == [] and len(pool.records) == 4
    return pool, branch


def test_a_kept_old_branch_goes_before_any_chat():
    """Scope 4 (d), v0.8: what an edit left behind never costs a chat its place."""
    pool, branch = _three_chats_and_a_branch()
    chats = [_chat(pool, c) for c in "ABX"]
    assert branch.last_used > chats[0].last_used  # newer than the oldest chat
    for r in chats:
        assert pool._compacted(r, release=True)
    need = pool.limit_bytes - pool.resident() + branch.nbytes()
    assert pool.make_room(need)
    assert branch not in pool.records and all(r in pool.records for r in chats)

    # Compaction still comes first: with enough of it the branch stays.
    pool, branch = _three_chats_and_a_branch()
    assert pool.make_room(pool.limit_bytes - pool.resident() + 1)
    assert branch in pool.records and _losses(pool) == []


def test_a_slot_is_made_from_a_newer_old_branch_before_the_chat_is_dropped():
    pool, branch = _three_chats_and_a_branch()
    a = _chat(pool, "A")
    assert a.hot and branch.last_used > a.last_used
    _, stage, _ = pool._compact_plan(a)
    pool.limit_bytes = pool.resident() + stage - 1  # the staging just does not fit
    pool.evict_for_count(keep=2)
    assert branch not in pool.records and a in pool.records and not a.hot


@pytest.mark.parametrize("fails", ["move", "copy"])
@pytest.mark.parametrize("layer", [0, 1, 2])
def test_a_failed_conversion_at_any_layer(fails, layer):
    pool = _pool(max_hot=1)
    _turn(pool, SYS + _user(10, 200), chat="X")
    _turn(pool, _user(50, 600), chat="Z")  # X is compacted
    x = _chat(pool, "X")
    before = _fingerprint(x)

    def fault(kind, i):
        if kind == "restore" and i == layer:
            raise RuntimeError("injected")

    serial.conversion_fault_hook = fault
    tokens = list(x.tokens) + [5] if fails == "move" else SYS + _user(5, 200) + [9]
    _turn(pool, tokens, chat="X" if fails == "move" else "W", points={})
    if fails == "move":  # the moved record is gone, with a reason
        assert x not in pool.records
        assert _losses(pool) == [(len(before[0]), "conversion_failed")]
    else:  # the source is intact
        assert _fingerprint(x) == before and _losses(pool) == []


def test_one_id_for_two_conversations_rewinds_when_the_branch_cannot_be_kept(
    monkeypatch,
):
    pool = _pool()
    _turn(pool, SYS + _user(10, 200), chat="X", points={len(SYS): "anchor"})
    x = _chat(pool, "X")
    room = pool.make_room

    def no_room_without_drops(charge, **options):  # no room for a kept branch
        return options.get("drops", True) and room(charge, **options)

    monkeypatch.setattr(pool, "make_room", no_room_without_drops)
    restored, n, route = _select(pool, SYS + _user(10, 400), chat="X")
    assert route == ("live", len(SYS)) and pool.lease.slot is x
    assert _losses(pool) == [(len(SYS) + 13, "rewound")]
    pool.end_request(False)


def test_the_requesting_chats_own_old_record_is_dropped_last():
    pool = _pool(max_hot=3)
    _turn(pool, SYS + _user(10, 200), chat="X")  # the oldest
    _turn(pool, _user(50, 600), chat="Y")
    x, y = _chat(pool, "X"), _chat(pool, "Y")
    _select(pool, _user(70, 900), chat="X")  # X asks for something else
    assert pool._drop_order() == [y, x]
    pool.end_request(False)


def test_a_chat_without_an_id_continues_its_own_record_by_moving_it():
    pool = _pool(max_hot=1)
    _turn(pool, SYS + _user(10, 200))
    _turn(pool, _user(50, 600), chat="Z")
    (x,) = [r for r in pool.records if r.chat_id is None]
    assert not x.hot
    assert _turn(pool, list(x.tokens) + [5, 6]) == ("apc", len(SYS) + 13)
    assert x.hot and x in pool.records and len(pool.records) == 2


# ---------------------------------------------------------------------------
# Scopes 3 and 4: roots and the drop order
# ---------------------------------------------------------------------------


def test_a_root_is_served_after_the_chats_that_shared_it_are_dropped():
    pool = _pool(max_hot=3)
    _turn(pool, SYS + _user(10, 200), chat="X", points={len(SYS): "anchor"})
    _turn(pool, SYS + _user(10, 400), chat="Y")
    pool._drop(_chat(pool, "Y"), "evicted")
    pool._drop(_chat(pool, "X"), "evicted")
    (root,) = pool.records
    assert root.root and root.tokens == tuple(SYS) and not root.hot
    restored, n, route = _select(pool, SYS + _user(8, 500), chat="W")
    assert route == ("copy", len(SYS)) and _at(restored) == ([40, 40], 40)
    pool.end_request(False)


def test_a_hot_chat_whose_compaction_saves_nothing_is_dropped_directly():
    pool = _pool(max_hot=2)
    pool.begin_request(None)
    tokens = SYS + _user(10, 200)
    cache = _new_cache(floor=256)  # the allocation step: compact is no smaller
    _advance(cache, len(tokens))
    state = PromptCacheState()
    state.update(tokens, cache)
    record = serial.ChatRecord(state, extra_hash=H, last_used=pool._next_tick())
    pool.records.append(record)
    compact, _, floor = pool._compact_plan(record)
    assert compact >= floor
    assert pool.make_room(pool.limit_bytes - pool.resident() + 1)
    assert record not in pool.records and _losses(pool) == [(50, "evicted")]


# ---------------------------------------------------------------------------
# Scope 8 and what a turn leaves
# ---------------------------------------------------------------------------


def test_a_replay_checks_its_write_limit_before_it_makes_room():
    pool = _pool(max_hot=3)
    _turn(pool, SYS + _user(10, 200), chat="X")
    _turn(pool, _user(50, 600), chat="Y")
    for record in pool.records:  # (c) has nothing left to save
        assert pool._compacted(record, release=True)
    records = list(pool.records)
    charged = []

    def charge():
        charged.append(1)
        return pool.limit_bytes - pool.resident() + 1  # needs X dropped

    assert not pool.admit_replay(900, 800, charge)  # over the limit
    assert not pool.admit_replay(10, None, charge)  # a nested layout
    assert charged == [] and pool.records == records
    assert pool.admit_replay(800, 800, charge)  # fits by the drop order
    assert _losses(pool) == [(53, "evicted")]


@pytest.mark.parametrize("ending", ["echo", "echo_fails", "no_replay", "no_point"])
def test_what_a_retired_turn_leaves_for_the_next_request(ending):
    pool = _pool()
    prompt = SYS + _user(10, 200)
    restored, _, _ = _select(pool, prompt, chat="X")
    cache = _new_cache()
    pool.mark_written()
    _advance(cache, len(prompt))
    if ending != "no_point":
        pool.capture(len(prompt), cache, "prompt_end")
    _advance(cache, len(prompt) + 20)
    echo = [7, 8, 9, 10]

    def replay(ids):
        if ending == "echo_fails":
            _advance(cache, len(prompt) + 2)
            raise RuntimeError("injected")
        _advance(cache, len(prompt) + len(ids))

    ids = prompt + list(range(500, 520))
    stored = pool.retire_turn(
        cache,
        ids,
        len(prompt),
        canonical_ids=echo if ending in ("echo", "echo_fails") else None,
        canonical_prefill=replay,
    )
    record = pool.lease.slot
    if ending == "no_point":
        assert stored is None and pool.lease.unfinished
        record.state.update(ids, cache)
        pool.end_request(True)
        assert record not in pool.records  # no prompt end below: nothing left
        return
    pool.end_request(True)
    expect = prompt + echo if ending == "echo" else prompt
    assert record.tokens == tuple(expect)
    assert _at(record.layers) == ([len(expect)] * 2, len(expect))
    assert _select(pool, expect + [1, 2], chat="X")[2] == ("live", len(expect))
    pool.end_request(False)
    if ending == "echo":  # the client's echo diverges inside the canonical part
        earlier = prompt + echo[:2] + [77, 78]
        assert _select(pool, earlier, chat="X")[2] == ("live", len(prompt))
        pool.end_request(False)


# ---------------------------------------------------------------------------
# Fix round 2: what a drop frees, roots under pressure, a failed end, a copy
# ---------------------------------------------------------------------------

BIG = 1 << 20  # one rewind point's bytes here, so points dominate a record


def _live(pool):
    """Resident bytes: the records' KV, and every rewind point anything still
    references counted once (by the garbage collector, not the records)."""
    import gc

    gc.collect()
    held = {id(o) for o in gc.get_objects() if isinstance(o, serial.RewindPoint)}
    kv = sum(
        serial.cache_nbytes(r.layers) for r in pool.records if r.layers is not None
    )
    return kv + BIG * len(held)


@pytest.fixture
def big(monkeypatch):
    """A pool whose points weigh ``BIG`` each, its resident bytes ``_live``."""
    from dataclasses import replace

    capture = serial.capture_point
    monkeypatch.setattr(
        serial,
        "capture_point",
        lambda *a, **k: replace(capture(*a, **k), nbytes=BIG),
    )
    pool = _pool(max_hot=4)
    pool.reader = lambda: _live(pool)
    return pool


def _root_cost(record, boundary):
    """``(size, conversion peak)`` of leaving ``record``'s root at ``boundary``."""
    from mlx_vlm.apc_adapters import cache_memory_components

    components = cache_memory_components(record.layers, boundary)
    size = sum(c.source_bytes for c in components)
    return size, size + max((c.source_bytes for c in components), default=0)


def test_a_dropped_records_points_are_gone_before_the_next_victim(big):
    """Item 3: room for what one chat gives drops that chat only: its points
    are free once it is dropped, before the next decision."""
    pool = big
    for i, chat in enumerate("abc"):
        prompt = SYS + _user(8, 300 + 40 * i)
        _turn(pool, prompt, chat=chat, points={45: "interval", 47: "anchor"})
    for record in list(pool.records):
        pool._compacted(record, release=True)
    a = pool.records[0]
    whole = serial.cache_nbytes(a.layers) + BIG * len(a.points)
    pool.limit_bytes = _live(pool) + BIG  # room for one point
    assert pool.make_room(whole - BIG)
    assert [r.chat_id for r in pool.records if not r.root] == ["b", "c"], _losses(pool)
    assert not a.points  # a dropped record holds no point


def test_reclaimable_promises_no_point_a_staying_record_shares(big):
    """Item 3: a point that a record which stays shares is not freed by
    dropping its other holder, so it is not promised either."""
    pool = big
    _turn(pool, SYS + _user(30, 300), chat="x", points={45: "interval", 55: "anchor"})
    x = _chat(pool, "x")
    _turn(pool, SYS + _user(18, 300) + [999], chat="y")  # copied from x at 55
    y = _chat(pool, "y")
    shared = {id(p) for p in x.points.values()} & {id(p) for p in y.points.values()}
    assert shared
    promised = pool.reclaimable(protect=(y,))
    before = _live(pool)
    pool._drop(x, "evicted")
    del x
    freed = before - _live(pool)
    assert 0 < promised <= freed, (promised, freed)


def _rooted(pool):
    """Chat x, compact, the last holder of the root at ``len(SYS)``."""
    _turn(pool, SYS + _user(8, 200), chat="x", points={len(SYS): "anchor"})
    _turn(pool, SYS + _user(8, 400), chat="y")  # shares x's root
    pool._drop(_chat(pool, "y"), "evicted")
    x = _chat(pool, "x")
    assert len(SYS) in x.roots
    pool._compacted(x, release=True)
    return x


def test_a_root_is_left_when_memory_is_short_and_it_fits_in_its_owners_place(big):
    """Item 4: room to convert the root while x is there, not for the
    request beside x; once x is gone, root and request fit: the root stays."""
    pool = big
    x = _rooted(pool)
    assert len(x.points) >= 3
    _, cost = _root_cost(x, len(SYS))
    assert cost <= BIG
    pool.limit_bytes = _live(pool) + BIG
    assert pool.make_room(2 * BIG)
    assert [(r.root, r.boundary) for r in pool.records] == [(True, len(SYS))]


def test_a_root_whose_conversion_does_not_fit_is_not_left(big):
    """Item 4: the conversion does not fit while x is there: x goes whole
    and the request fits."""
    pool = big
    x = _rooted(pool)
    _, cost = _root_cost(x, len(SYS))
    pool.limit_bytes = _live(pool) + cost - 1
    assert pool.make_room(cost)
    assert pool.records == [] and (len(x.label), "evicted") in _losses(pool)


def test_a_root_is_not_left_where_the_request_would_then_not_fit(big):
    """Item 4: the conversion fits, but root and request together do not
    once x is gone: the root goes, the request fits."""
    pool = big
    x = _rooted(pool)
    size, cost = _root_cost(x, len(SYS))
    live = _live(pool)
    pool.limit_bytes = live + cost
    after = live - serial.cache_nbytes(x.layers) - BIG * len(x.points)
    charge = pool.limit_bytes - after - (size + BIG) // 2  # fits without the root
    assert charge > cost  # so x must go
    assert pool.make_room(charge)
    assert pool.records == []


def _root_above_a_cut(pool):
    """Chat x, hot, the last holder of a root at 45, above its anchor at 40."""
    points = {len(SYS): "anchor", 45: "anchor"}
    _turn(pool, SYS + _user(10, 200), chat="x", points=points)
    x = _chat(pool, "x")
    _turn(pool, list(x.tokens[:45]) + [999, 998], chat="y")  # a root at 45
    pool._drop(_chat(pool, "y"), "evicted")
    assert 45 in x.roots
    return x


def test_a_cut_leaves_no_root_the_admitted_charge_would_not_fit_beside(big):
    """Item 4, the cut (``below``): nothing is freed, so the root stays only
    when it fits beside the charge already admitted for the request."""
    pool = big
    x = _root_above_a_cut(pool)
    size, cost = _root_cost(x, 45)
    pool.limit_bytes = _live(pool) + cost
    charge = cost - size // 2  # fits alone, not beside the root
    pool._leave_root(x, below=len(SYS), charge=charge)
    assert not [r for r in pool.records if r.root]
    pool._leave_root(x, below=len(SYS), charge=cost - size)
    assert [r.boundary for r in pool.records if r.root] == [45]


def test_an_edit_below_a_root_passes_the_admitted_charge(big):
    """Item 4: the route that cuts x in place for an edit passes the charge
    it admitted to ``_leave_root``, so the root never takes its room."""
    pool = big
    x = _root_above_a_cut(pool)
    prompt = SYS + _user(3, 200) + [777, 776, 775]  # an edit at 43: cut to 40
    total = len(prompt)
    need = pool.manager.memory_plan.serial_bytes(
        x.state.cache, len(SYS), FLOOR, min(512, total - len(SYS)), live=True
    ) + pool.prefill_workspace(total - len(SYS), total, 512)
    left, leave = [], pool._leave_root

    def spy(record, **kw):
        left.append(kw)
        return leave(record, **kw)

    pool._leave_root = spy
    restored, n, route = _select(pool, prompt, chat="x")
    assert route == ("live", len(SYS)) and restored is not None
    assert left and left[-1].get("charge") == need
    pool.end_request(False)


def test_a_failed_cut_at_the_end_of_a_turn_leaves_no_record_to_match(big, monkeypatch):
    """Item 5: cutting to the prompt end raises something other than a
    ConversionError (an MLX evaluation): the half-cut record goes, its loss
    recorded under its own boundary and chat."""
    pool = big
    _turn(pool, SYS + _user(10, 200), chat="x")
    x = _chat(pool, "x")
    origin = x.boundary
    prompt = list(x.tokens) + _user(6, 300)
    restored, n, route = _select(pool, prompt, chat="x")
    assert route[0] == "live"
    pool.mark_written()
    _advance(restored, len(prompt) - 2)
    cut = serial.cut_layers

    def failing(*a, **k):
        cut(*a, **k)
        raise RuntimeError("eval failed")

    monkeypatch.setattr(serial, "cut_layers", failing)
    pool.mark_unfinished()
    pool.end_request(False)
    monkeypatch.setattr(serial, "cut_layers", cut)
    assert x not in pool.records and x.layers is None
    assert {"chat_boundary": origin, "reason": "abnormal_exit", "chat_id": "x"} in (
        pool.log
    )


def test_a_copy_that_fails_renews_its_source(big, monkeypatch):
    """Item 6: the source of a copy is used whether or not the copy is made."""
    pool = big
    _turn(pool, SYS + _user(10, 200), chat="x", points={len(SYS): "anchor"})
    x = _chat(pool, "x")
    before = x.last_used

    def failing(*a, **k):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(serial, "prefix_layers", failing)
    _select(pool, SYS + _user(5, 900), chat="y")
    pool.end_request(False)
    assert x.last_used > before
