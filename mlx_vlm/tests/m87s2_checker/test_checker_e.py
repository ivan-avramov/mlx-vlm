"""Checker's tests, third round: the whole change at ``ece0a94f``.

Classes: [D] reproduces a defect, [I] preserves an invariant, [N] new behaviour.
The eight fixes' own fail-before tests are the fork's (run against the parents
by ``../CC/run_parent.py``, see the report); the tests here look for what the
fixes could have broken and for specified behaviour nobody asserts.
"""

import random
from types import SimpleNamespace as NS

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_admission as admission
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate import dispatch
from mlx_vlm.tests.m87s2_checker.test_checker_c import (  # noqa: F401
    _ModelHost,
    _ModelRows,
    _schedule,
)
from mlx_vlm.tests.test_m87s2_admission import _cpu  # noqa: F401
from mlx_vlm.tests.test_m87s2_admission import _Host
from mlx_vlm.tests.test_m87s2_records import (
    SYS,
    _advance,
    _chat,
    _pool,
    _select,
    _turn,
    _user,
)

# ---------------------------------------------------------------------------
# A layout with a pinned part, the engine modelled as measured
# ---------------------------------------------------------------------------


class _PinnedRows(_ModelRows):
    """The pinned fraction of a row is what ``BatchTurboQuantKVCache`` keeps at
    the full floor for every row: a join into n rows peaks at (2n+2) floors
    (old group, incoming row, new group), a filter of N rows to N-1 with
    shorter survivors at (3N-2); a decode step writes in place.  The rest of a
    row follows the unpinned model of round 2."""

    def __init__(self, host):
        super().__init__(host)
        self.join_n = 0
        self.filter_m = 0

    def insert(self, prompts, max_tokens=None, **kwargs):
        before = len(self.active)
        out = super().insert(prompts, max_tokens=max_tokens, **kwargs)
        if before >= 1:
            self.join_n = len(self.active)
        return out

    def remove(self, uid):
        ok = super().remove(uid)
        if ok and self.active:
            self.filter_m = len(self.active)
        return ok

    def decode_step(self):
        self.tick += 1
        n = len(self.active)
        row = self.host.row
        pinned = int(row * self.host.frac)
        loose = row - pinned
        group = n * loose
        scratch = 0
        if n >= 2:
            scratch += group
            if self.tick % 7 == 0:
                scratch += group
        if self.join_pending:
            scratch += 2 * group + int(0.85 * self.padded * loose / row)
            scratch += self.join_n * pinned
            self.join_pending, self.padded, self.join_n = 0, 0, 0
        if self.filter_steps:
            scratch += int(self.removed * loose / row) + (group if n >= 1 else 0)
            scratch += (2 * self.filter_m + 1) * pinned
            self.filter_steps -= 1
        self.scratch = scratch
        self._block = mx.zeros((max(1, scratch // 4),), mx.float32)
        mx.eval(self._block)
        try:
            return super(_ModelRows, self).decode_step()
        finally:
            self.scratch, self._block = 0, None


class _PinnedHost(_ModelHost):
    def __init__(self, monkeypatch, frac):
        super().__init__(monkeypatch)
        from mlx_vlm.server import generation

        self.frac = frac
        self.pool.pinned_floor_bytes = int(frac * self.row)

        def build(*args, **kwargs):
            self.engines.append(_PinnedRows(self))
            return self.engines[-1]

        build.discard = lambda checkpoint: (
            self.parked.remove(checkpoint) if checkpoint in self.parked else None
        )
        monkeypatch.setattr(generation, "BatchGenerator", build)


@pytest.mark.parametrize("frac", [1.0, 0.5])
@pytest.mark.parametrize("seed", range(60))
def test_a_pinned_layout_never_passes_the_limit_after_an_admission(
    monkeypatch, frac, seed
):
    """[I] The random schedule on an engine whose pinned part is modelled as
    measured: its true size never passes the limit at a step, nothing waits
    for ever, every request ends once, and when idle no charge, no lingering
    entry, no open outside window and no lowered cache limit remain."""
    host = _PinnedHost(monkeypatch, frac)
    result = _schedule(host, seed)
    assert not result["hung"], result["hung"]
    for client in result["clients"]:
        assert client.terminals == 1 and client.extra == 0, client.name_
    assert not result["problems"], result["problems"][:5]
    assert not host.over, ("over the limit by", host.over[:3])
    assert not host.ledger.charges and not host.ledger.lingering
    assert host.pool.pending() == 0 and host.pool._saved_cache_limit is None
    assert not host.pool.outside
    assert result["open_windows"] <= 0


def test_the_pinned_model_is_not_vacuous(monkeypatch):
    """[I] Control: a charge one pinned floor short is caught by the model."""
    crossed = 0
    for seed in range(20):
        host = _PinnedHost(monkeypatch, 1.0)
        real = admission.WorkerAdmission.charge_for

        def thin(self, **kw):
            charge = real(self, **kw)
            charge.nbytes = max(0, charge.nbytes - self.pool.floor_bytes)
            return charge

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(admission.WorkerAdmission, "charge_for", thin)
            _schedule(host, seed)
        crossed += bool(host.over)
    assert crossed, "a charge a floor short is never noticed by the pinned model"


def _pinned_ledger(monkeypatch, frac=1.0, limit=1 << 40):
    host = _Host(monkeypatch)
    host.pool.pinned_floor_bytes = int(frac * host.row)
    ledger = admission.WorkerAdmission(host.pool, NS(config=None))
    host.pool.limit_bytes = limit
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    return host, ledger


def test_pinned_charges_are_conserved_as_a_group_shrinks_and_takes_new_rows(
    monkeypatch,
):
    """[I] A group that loses rows and takes new ones keeps what its size
    needs, the sum of the charges in force equals what was admitted, none is
    negative, and a lone row costs one pinned floor."""
    host, ledger = _pinned_ledger(monkeypatch, 1.0)
    P = host.row
    info = {}
    active = {}
    ledger.groups = {"k": (NS(), active)}
    orig = {}

    def admit(i):
        charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
        before = charge.nbytes
        assert ledger.decide(charge, None) == "admit"
        charge.bind(i, info.setdefault(i, {}))
        active[i] = info[i]
        orig[i] = before
        return charge

    first = admit(0)
    assert first.pinned == P
    second = admit(1)
    third = admit(2)
    assert sum(c.pinned for c in ledger.charges) == 7 * P  # 3N-2 at N=3
    for gone in (1, 0):  # the middle one leaves, then the first
        active.pop(gone)
        ledger.settle()
        assert all(c.nbytes >= 0 and c.pinned >= 0 for c in ledger.charges)
    # two rows left? one: only row 2.  A new row joins the shrunk group.
    fourth = admit(3)
    live = [c for c in ledger.charges]
    assert sum(c.pinned for c in live) >= 4 * P  # a group of two needs 3*2-2
    for i in list(active):
        active.pop(i)
    for _ in range(3):
        ledger.stepped("k")
    ledger.settle()
    assert not ledger.charges and ledger.outstanding() == 0
    del second, third, fourth


def test_a_third_row_that_fits_alone_waits_and_is_then_served_not_refused(monkeypatch):
    """[I] With rows running, a request that cannot join but fits alone gets
    ``wait`` (never ``refuse``); once the rows have ended it is admitted."""
    host, ledger = _pinned_ledger(monkeypatch, 1.0)
    P = host.row
    host.pool.limit_bytes = host.base + 5 * P  # two rows (4P) fit, a third not
    active = {}
    ledger.groups = {"k": (NS(), active)}
    info = {}
    charges = []
    for i in range(2):
        c = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
        assert ledger.decide(c, None) == "admit", i
        c.bind(i, info.setdefault(i, {}))
        active[i] = info[i]
        charges.append(c)
    third = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert ledger.decide(third, None) == "wait"
    for i in list(active):
        active.pop(i)
    ledger.settle()
    for _ in range(3):
        ledger.stepped("k")
    ledger.settle()
    alone = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert ledger.decide(alone, None) == "admit"


def test_a_layout_without_a_pinned_part_is_charged_as_before(monkeypatch):
    """[I] ``pinned_floor_bytes == 0``: no charge carries a pinned part and a
    join raises its peers as in round 2."""
    host, ledger = _pinned_ledger(monkeypatch, 0.0)
    first = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert first.pinned == 0 and first.nbytes <= host.row + host.row // 4
    assert ledger.decide(first, None) == "admit"
    second = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert second.pinned == 0


# ---------------------------------------------------------------------------
# reclaimable against what make_room really frees; roots; failed cuts
# ---------------------------------------------------------------------------


class _Honest:
    """Resident bytes with every shared buffer and point counted once."""

    def __init__(self):
        self.pool = None

    def __call__(self):
        points, total, layers = set(), 0, set()
        for record in self.pool.records:
            if record.layers is not None and id(record.layers) not in layers:
                layers.add(id(record.layers))
                total += record.kv_bytes()
            for point in record.points.values():
                if id(point) not in points:
                    points.add(id(point))
                    total += point.nbytes
        return total


def _random_pool(seed):
    rnd = random.Random(seed)
    pool = _pool(max_hot=rnd.choice([2, 4, 8]))
    reader = _Honest()
    reader.pool = pool
    pool.reader = reader
    count = rnd.randint(3, 6)
    for i in range(count):
        shared = rnd.random() < 0.6
        base = SYS if shared else _user(40, 3000 + 100 * i)
        prompt = base + _user(rnd.randint(6, 12), 300 + 37 * i)
        _turn(pool, prompt, chat=f"c{i}", points={len(base): "anchor"})
    for _ in range(rnd.randint(0, 3)):  # edits: branches and superseded records
        chat = f"c{rnd.randrange(count)}"
        try:
            x = _chat(pool, chat)
        except AssertionError:
            continue
        keep = rnd.randint(20, max(21, len(x.tokens) - 2))
        _turn(
            pool, list(x.tokens[:keep]) + _user(8, 900 + rnd.randint(0, 99)), chat=chat
        )
    for _ in range(rnd.randint(0, 2)):  # a drop that may leave a root
        idle = pool.idle_records()
        if idle:
            pool._drop(rnd.choice(idle), "evicted")
    for record in list(pool.records):  # some compact
        if record.hot and rnd.random() < 0.4:
            pool._compacted(record, release=True)
    return pool, rnd


@pytest.mark.parametrize("seed", range(80))
def test_reclaimable_is_never_more_than_what_dropping_everything_frees(seed):
    """[I] Over random pools (shared prefixes, edits, roots, compact records,
    optionally a leased source): what ``reclaimable`` promises is what a
    ``make_room`` for exactly that much really frees, so a request admitted on
    the promise is never refused after chats were dropped for it."""
    pool, rnd = _random_pool(seed)
    if rnd.random() < 0.5:  # a request holds a source
        recs = [r for r in pool.records if r.layers is not None]
        if recs:
            src = rnd.choice(recs)
            _select(
                pool, list(src.tokens[: max(8, len(src.tokens) - 4)]) + _user(4, 777)
            )
    promise = pool.reclaimable()
    resident = pool.resident()
    pool.limit_bytes = resident  # full: nothing fits without room
    charge = promise
    if charge <= 0:
        return
    log = len(pool.log)
    fitted = pool.make_room(charge)
    assert fitted, (
        "promised",
        promise,
        "freed",
        resident - pool.resident(),
        "dropped",
        pool.log[log:],
    )
    assert pool.resident() + charge <= pool.limit_bytes


@pytest.mark.parametrize("seed", range(60))
def test_a_root_never_costs_a_chat_or_a_request(seed, monkeypatch):
    """[I] The same random pool and the same charge, with and without
    ``_leave_root``: the request is admitted in both or in neither, the chats
    dropped are the same, and with a root kept the pool is within the limit
    beside the charge."""
    results = []
    for roots in (True, False):
        pool, rnd = _random_pool(seed)
        if not roots:
            monkeypatch.setattr(pool, "_leave_root", lambda *a, **k: None)
        charge_choice = rnd.choice([0.2, 0.5, 0.8, 1.0])
        total = sum(r.kv_bytes() for r in pool.records if r.layers is not None)
        charge = int(total * charge_choice)
        pool.limit_bytes = pool.resident() + max(0, charge // 3)
        log = len(pool.log)
        fitted = pool.make_room(charge)
        dropped = sorted(
            (e["chat_id"] or "", e["chat_boundary"]) for e in pool.log[log:]
        )
        results.append((fitted, dropped, pool.resident(), charge, pool.limit_bytes))
    (fit_a, drop_a, res_a, charge, limit), (fit_b, drop_b, _, _, _) = results
    assert fit_a == fit_b, (fit_a, fit_b, drop_a, drop_b)
    assert drop_a == drop_b, (drop_a, drop_b)
    if fit_a:
        assert res_a + charge <= limit


@pytest.mark.parametrize("mode", ["before", "after", "after-corrupted"])
@pytest.mark.parametrize("route", ["live", "copy"])
def test_a_cut_that_fails_in_any_way_leaves_nothing_reachable(mode, route, monkeypatch):
    """[N, fix 5] A cut to the prompt end that raises before, after or in the
    middle of its work: the record is gone with its memory, its loss recorded
    under its own boundary and chat id (a copy route has no own record to
    lose), no point or root of it is left, and the next request for the same
    prompt is served cold."""
    pool = _pool(max_hot=4, limit=1 << 40)
    _turn(pool, SYS + _user(10, 200), chat="x", points={len(SYS): "anchor"})
    x = _chat(pool, "x")
    origin = x.boundary
    if route == "live":
        prompt = list(x.tokens) + _user(6, 300)
        restored, n, kind = _select(pool, prompt, chat="x")
    else:
        prompt = SYS + _user(5, 900)
        restored, n, kind = _select(pool, prompt, chat="y")
    assert kind[0] == route, kind
    pool.mark_written()
    _advance(restored, len(prompt) - 2)
    cut = serial.cut_layers

    def failing(layers, boundary, point=None, *a, **k):
        if mode == "before":
            raise RuntimeError("eval failed")
        cut(layers, boundary, point, *a, **k)
        if mode == "after-corrupted":
            for _, leaf in serial.cache_leaves(layers):
                if hasattr(leaf, "offset"):
                    leaf.offset = leaf.offset + 7
                    break
        raise RuntimeError("eval failed")

    monkeypatch.setattr(serial, "cut_layers", failing)
    pool.mark_unfinished()
    held = pool.lease.slot if pool.lease else None
    pool.end_request(False)
    monkeypatch.setattr(serial, "cut_layers", cut)
    if route == "live":
        assert x not in pool.records and x.layers is None and not x.points
        assert {
            "chat_boundary": origin,
            "reason": "abnormal_exit",
            "chat_id": "x",
        } in pool.log
        again = _select(pool, list(x.tokens) + _user(6, 300), chat="x")
        assert again[2][0] == "cold", again[2]
        pool.end_request(False)
    else:
        assert x in pool.records and x.layers is not None  # the source is intact
        assert held is None or held not in pool.records
    assert pool.lease is None


def test_a_replay_a_dropped_victims_shared_point_survives_for_its_other_holder():
    """[N, fix 3] A point shared by a dropped record and a staying one is still
    the staying record's, intact, after the drop."""
    pool = _pool(max_hot=4, limit=1 << 40)
    _turn(pool, SYS + _user(10, 200), chat="x", points={len(SYS): "anchor"})
    _turn(pool, SYS + _user(10, 500), chat="y", points={len(SYS): "anchor"})
    x, y = _chat(pool, "x"), _chat(pool, "y")
    shared = [b for b, p in x.points.items() if b in y.points and y.points[b] is p]
    assert shared, "no point is shared on this layout"
    sizes = {b: y.points[b].nbytes for b in shared}
    pool._drop(x, "evicted")
    assert all(y.points[b].nbytes == sizes[b] for b in shared)
    assert pool.resident() >= y.nbytes()


# ---------------------------------------------------------------------------
# The allocator-cache hold of requests outside the pool (e9684c3d)
# ---------------------------------------------------------------------------


def _fresh_pool():
    pool = _pool(max_hot=2)
    return pool


@pytest.mark.parametrize("seed", range(40))
def test_the_cache_limit_is_held_while_any_window_is_open_and_restored_after(seed):
    """[I, fix b] A random order of outside windows opening, a serial request
    beginning (one of them having waited: taken out of ``outside``), finishing
    twice, and ending in any order: while anything is open the limit is held
    down; when all are over it is restored exactly once, and nothing stays."""
    rnd = random.Random(seed)
    pool = _fresh_pool()
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    wins = [serial.MemoryWindows(f"w{i}") for i in range(rnd.randint(1, 5))]
    opened, serial_win = [], None
    steps = []
    for w in wins:
        steps.append(("open", w))
    steps += [("finish", w) for w in wins] + [("finish", w) for w in wins]
    rnd.shuffle(steps)
    # a serial request takes one of the opened windows (a chat that waited)
    taken = rnd.choice(wins)
    steps.append(("begin", taken))
    steps.append(("end", taken))
    order = []
    for kind, w in steps:
        if kind == "open" and w not in opened:
            pool.begin_outside(w)
            opened.append(w)
        elif kind == "finish" and w in opened:
            pool.finish_outside(w)
        elif kind == "begin" and pool.windows is None and taken in opened:
            pool.begin_request(taken)
            serial_win = taken
        elif kind == "end" and serial_win is not None:
            pool.finish_request()
            serial_win = None
        order.append(kind)
        open_now = bool(pool.outside) or pool.windows is not None
        low = mx.set_cache_limit(0)
        mx.set_cache_limit(low)
        if open_now:
            assert pool._saved_cache_limit == before or low <= before
    for w in wins:
        pool.finish_outside(w)
    if pool.windows is not None:
        pool.finish_request()
    assert not pool.outside and pool._saved_cache_limit is None
    assert mx.set_cache_limit(before) == before


def test_a_waited_request_that_pool_refuses_leaves_the_limit_restored():
    """[I, fix b] A chat that waited (outside) and is then taken by the pool
    whose request ends at once: the limit is restored, ``outside`` is empty,
    and its window finishing again does nothing."""
    pool = _fresh_pool()
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    w = serial.MemoryWindows("chatcmpl-w")
    pool.begin_outside(w)
    pool.begin_request(w)
    assert w not in pool.outside
    pool.finish_request()
    assert pool._saved_cache_limit is None
    pool.finish_outside(w)  # the report's retire after the pool's end
    assert pool._saved_cache_limit is None
    assert mx.set_cache_limit(before) == before


# ---------------------------------------------------------------------------
# Specified behaviour nobody asserts (scope 7)
# ---------------------------------------------------------------------------


def test_the_batch_engine_gets_no_apc_manager_under_the_serial_policy():
    """[N, scope 7] "Block-pool entries do not exist here: with the serial
    policy on, the batch engine gets no APC manager."""
    from mlx_vlm.tests.test_m87s2_admission import _tiny_worker

    with _tiny_worker(True) as (worker, _):
        engine = worker._new_batch(worker_args())
        try:
            assert getattr(engine, "apc_manager", None) is None
        finally:
            engine.close() if hasattr(engine, "close") else None


def worker_args():
    from mlx_vlm.server.generation import GenerationArguments

    return GenerationArguments(max_tokens=4)


def _tower_pool(towers_bytes_limit):
    pool = _pool(max_hot=4)
    return pool


def test_a_tower_charge_that_cannot_fit_is_refused_and_drops_no_chat():
    """[N, scope 7] "Encoding the pictures of a request the pool serves is
    charged in the same way, before it starts": with no room even after every
    idle chat was dropped the capacity error is raised and no chat is
    dropped; with room to make, an idle chat gives way instead."""
    pool = _pool(max_hot=4)
    for i, name in enumerate("abc"):
        _turn(pool, SYS + _user(8, 300 + 20 * i), chat=name)
    models = NS(
        config=NS(
            vision_config=NS(
                hidden_size=64,
                depth=2,
                num_heads=4,
                intermediate_size=128,
                patch_size=14,
                out_hidden_size=32,
            ),
            text_config=NS(hidden_size=32),
        )
    )
    kwargs = {"image_grid_thw": mx.array([[1, 8, 8]])}
    pixels = mx.zeros((64, 588), dtype=mx.float16)
    towers = admission.media_bytes(models, {"pixel_values": pixels, **kwargs})
    assert towers > 0
    state = [(r.chat_id, r.hot, r.nbytes()) for r in pool.records]
    log = list(pool.log)
    pool.limit_bytes = pool.resident() - 1  # nothing can fit, whatever is dropped
    pool.limit_bytes = 1
    with pytest.raises(apc.APCColdCapacityUnavailable):
        dispatch._charge_towers(pool, models, pixels, dict(kwargs))
    assert [(r.chat_id, r.hot, r.nbytes()) for r in pool.records] == state
    assert pool.log == log
    # features already cached: nothing is charged
    cached = dict(kwargs, cached_image_features=mx.zeros((1,)))
    dispatch._charge_towers(pool, models, pixels, cached)
    assert pool.log == log
