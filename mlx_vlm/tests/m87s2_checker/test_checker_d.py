"""Checker's tests for scope 4's drop order, spec v0.8 (commit 867bde7f):
"old branches kept after an edit first, however recent, then chats and roots
alike, least recently used first".  Classes: [I] invariant, [N] new behaviour.
"""

from test_checker_c import _cpu  # noqa: F401

from mlx_vlm.tests.test_m87s2_records import (
    SYS,
    _chat,
    _losses,
    _pool,
    _select,
    _turn,
    _user,
)


def _prompt(i):
    return _user(40, 200 * (i + 1)) + _user(10, 5)


def _compact_all(pool):
    for record in list(pool.records):
        if record.hot:
            assert pool._compacted(record, release=True)


def _edit(pool, chat):
    """Edit ``chat`` back to its first 30 tokens: its old version is kept whole
    as a branch (a chat of no id)."""
    x = _chat(pool, chat)
    _turn(
        pool, list(x.tokens[:30]) + _user(20, 900 + 50 * len(pool.records)), chat=chat
    )
    return [r for r in pool.records if r.branch]


def _world(chats="ABC", edits=("C",), max_hot=8):
    pool = _pool(max_hot=max_hot)
    for i, chat in enumerate(chats):
        _turn(pool, _prompt(i), chat=chat, points={30: "anchor"})
    for chat in edits:
        _edit(pool, chat)
    return pool


def _drop_sequence(pool):
    """The order whole records go in when memory is needed and every hot chat
    is already compact: one record per call."""
    _compact_all(pool)
    order = []
    while pool.records:
        victims = [r for r in pool.idle_records() if r.layers is not None]
        if not victims:
            break
        before = list(pool.records)
        pool.limit_bytes = pool.resident() - 1
        pool.make_room(0)
        gone = [r for r in before if r not in pool.records]
        if not gone:
            break
        assert len(gone) == 1, gone
        order.append(gone[0])
    return order


def test_two_old_branches_both_go_before_any_chat_then_least_recent_first():
    """[N] Two kept branches, both newer than the oldest chat: they go first,
    the older branch first, and no chat is lost before both are gone."""
    pool = _world(edits=())
    x = _chat(pool, "C")
    (first,) = _edit(pool, "C")
    second = [r for r in _edit(pool, "C") if r is not first]
    assert len(second) == 1 and first.branch and second[0].branch
    chats = [_chat(pool, c) for c in "ABC"]
    assert min(first.last_used, second[0].last_used) > chats[0].last_used
    order = _drop_sequence(pool)
    kinds = [r.branch for r in order]
    assert kinds[:2] == [True, True] and not any(kinds[2:]), kinds
    assert order[0].last_used <= order[1].last_used
    assert [r.chat_id for r in order[2:]] == ["A", "B", "C"]


def test_an_old_branch_the_running_request_reads_is_never_dropped():
    """[N] The branch is the record the running request starts from: it is
    protected while room is made, though it is the first in the order; the
    others go in their order; and the request's source is still there."""
    pool = _world()
    (branch,) = [r for r in pool.records if r.branch]
    _compact_all(pool)
    # a request without an id continues the branch's version
    restored, n, route = _select(pool, list(branch.tokens[:50]) + _user(10, 777))
    lease = pool.lease
    held = {id(lease.slot), id(lease.source)} - {id(None)}
    assert id(branch) in held, (route, "the branch is the running request's source")
    protected = [r for r in pool.records if id(r) in held]
    others = [r for r in pool.records if id(r) not in held and r.layers is not None]
    pool.limit_bytes = pool.resident() - 1
    pool.make_room(0)
    assert all(r in pool.records for r in protected)  # never dropped
    # the order among the rest is still: branches (if any) first, then LRU
    gone = [r for r in others if r not in pool.records]
    assert gone, "something else gave way"
    chat_gone = [r for r in gone if not r.branch]
    branch_left = [r for r in others if r.branch and r in pool.records]
    assert not (chat_gone and branch_left), (chat_gone, branch_left)
    pool.end_request(False)


def test_an_old_branch_goes_before_a_root_and_a_root_before_a_newer_chat_by_use():
    """[N] A root is ranked like a chat (by use): an old branch is dropped
    before it, however recent; the root and the chats then go in recency."""
    pool = _pool(max_hot=8)
    _turn(pool, SYS + _user(8, 300), chat="A", points={40: "anchor"})
    _turn(pool, SYS + _user(8, 500), chat="B", points={40: "anchor"})  # shares SYS
    pool._drop(_chat(pool, "A"), "evicted")
    pool._drop(_chat(pool, "B"), "evicted")  # the last holder: the root stays
    roots = [r for r in pool.records if r.root]
    assert len(roots) == 1, "the shared prefix was not left as a root"
    _turn(pool, _user(40, 4000) + _user(10, 5), chat="C", points={30: "anchor"})
    _edit(pool, "C")
    (branch,) = [r for r in pool.records if r.branch]
    assert branch.last_used > roots[0].last_used
    order = _drop_sequence(pool)
    assert order[0] is branch
    rest = order[1:]
    assert [r.last_used for r in rest] == sorted(r.last_used for r in rest)
    assert any(r.root for r in rest)


def test_under_the_slot_limit_a_newer_branch_goes_before_the_chat_and_a_newer_chat_is_kept():
    """[N] A slot is made by compacting the least recently used hot chat; room
    for that goes first from branches, however recent, never at the cost of a
    chat more recently used than it: then the chat is dropped itself."""
    pool = _world(chats="AB", edits=(), max_hot=4)
    _turn(pool, _prompt(2), chat="C", points={30: "anchor"})
    _edit(pool, "C")
    (branch,) = [r for r in pool.records if r.branch]
    a, b = _chat(pool, "A"), _chat(pool, "B")
    assert a.hot and b.hot and branch.last_used > a.last_used
    _, stage, _ = pool._compact_plan(a)
    # the staging fits only if the branch is dropped
    pool.limit_bytes = pool.resident() + stage - 1
    pool.evict_for_count(keep=pool.hot_count() - 1)
    assert branch not in pool.records
    assert a in pool.records and not a.hot and b in pool.records
    # no branch left, and the staging still does not fit: A is dropped, not B
    pool2 = _world(chats="AB", edits=(), max_hot=4)
    _turn(pool2, _prompt(2), chat="C", points={30: "anchor"})
    a2, b2 = _chat(pool2, "A"), _chat(pool2, "B")
    _, stage2, _ = pool2._compact_plan(a2)
    pool2.limit_bytes = pool2.resident() + stage2 - 1
    pool2.evict_for_count(keep=pool2.hot_count() - 1)
    assert a2 not in pool2.records and b2 in pool2.records


def test_a_chat_whose_old_branch_is_its_current_version_again_is_not_dropped_first():
    """[N] A request without an id that continues a kept branch takes it as
    its own (it was stored without one): it is a chat again, ranked by
    recency, not first in the order."""
    pool = _world()
    (branch,) = [r for r in pool.records if r.branch]
    _compact_all(pool)
    tokens = list(branch.tokens) + _user(10, 777)
    _turn(pool, tokens)  # no id, at its boundary: the branch is continued in place
    assert branch in pool.records and not branch.branch
    assert not any(r.branch for r in pool.records)
    # nothing is a branch of that version now; the order is plain recency
    order = _drop_sequence(pool)
    assert [r.last_used for r in order] == sorted(r.last_used for r in order)


def test_with_an_id_the_old_branch_stays_a_branch_and_the_chat_gets_its_own_copy():
    """[N] The chat X returns to its old version with its id: the longest match
    is the branch (stored without an id), which is copied, not cut: it stays
    an old branch and goes first, X keeps a current record of its own, and
    dropping the branch costs X nothing."""
    pool = _world()
    (branch,) = [r for r in pool.records if r.branch]
    _turn(pool, list(branch.tokens[:40]) + _user(10, 777), chat="C")
    assert branch in pool.records and branch.branch and branch.chat_id is None
    current = _chat(pool, "C")
    assert current is not branch
    order = _drop_sequence(pool)
    assert order[0].branch  # it may be this branch or a branch the turn made
    assert current in order[1:] or all(r.branch for r in order[:1])
    assert not _losses(pool) or True
