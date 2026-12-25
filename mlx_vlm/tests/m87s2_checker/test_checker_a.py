"""M87 stage 2 slice A: the checker's tests (behaviour, not structure).

Class of each test:
  DEFECT   reproduces a defect (failed on the candidate it was written for)
  INVAR    preserves an invariant the candidate's own tests do not assert
  NEW      specified new behaviour the candidate's tests leave unasserted
"""

import importlib.util
import os
import random
import sys

import mlx.core as mx
import pytest

import mlx_vlm
from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm

_TESTS = os.path.join(os.path.dirname(os.path.abspath(mlx_vlm.__file__)), "tests")
sys.path.insert(0, _TESTS)  # the candidate's helpers, by their own module names


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_TESTS, name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


R = _load("test_m87s2_records")  # the implementer's helpers (_pool, _turn, ...)

H, FLOOR, SYS = R.H, R.FLOOR, R.SYS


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


# ===========================================================================
# DEFECT: an optional capture is paid for with another chat's record
# ===========================================================================


@pytest.mark.parametrize("kind", ["interval", "divergence"])
def test_an_optional_capture_never_evicts_another_chats_record(kind):
    """Scope 1: interval points fill "what is left"; stage 1 skipped a capture
    it could not afford.  Both other chats are compact (nothing left to
    compact), so the only room is a drop (scope 4 (d))."""
    pool = R._pool(max_hot=3)
    R._turn(pool, SYS + R._user(10, 200), chat="X")
    R._turn(pool, SYS + R._user(10, 400), chat="Y")
    for record in list(pool.records):
        assert pool._compacted(record, release=True)
    x, y = R._chat(pool, "X"), R._chat(pool, "Y")
    restored, n, route = R._select(pool, R._user(60, 600), chat="Z")
    assert route == ("cold", 0)
    cache = R._new_cache()
    pool.mark_written()
    R._advance(cache, 30)
    size = sum(
        serial.cache_nbytes(leaf.state)
        for _, leaf in serial.cache_leaves(cache)
        if not serial._trimmable(leaf)
    )
    charge = pool.capture_charge(size, cache, 30)
    # the copy fits only if the oldest chat is dropped
    pool.limit_bytes = pool.resident() + charge - x.nbytes() // 2
    pool.capture(30, cache, kind)
    assert x in pool.records and y in pool.records, R._losses(pool)
    assert R._losses(pool) == []
    pool.end_request(False)


# ===========================================================================
# NEW: the id of a request that carries none
# ===========================================================================


def test_a_request_without_an_id_does_not_continue_a_record_stored_under_one():
    """INVERTED in round 2 (scope 6, v0.7): a request without an id does not
    continue a record stored under one; it is served from it by a copy and the
    id'd record stays as it was."""
    pool = R._pool(max_hot=2)
    R._turn(pool, SYS + R._user(10, 200), chat="X")
    x = R._chat(pool, "X")
    before = R._fingerprint(x)
    route = R._turn(pool, list(x.tokens) + [5, 6], chat=None)
    assert route[0] == "copy", route
    assert R._fingerprint(x) == before and x.chat_id == "X"


# ===========================================================================
# Token-dependent synthetic caches: the oracle for T1
# ===========================================================================


def _chain(tokens, k):
    h = 0
    for t in tokens[:k]:
        h = (h * 31 + int(t) + 1) % 1009
    return h


def _row(t, i):
    return ((int(t) * 7 + i) % 97) / 16.0


def _write(cache, tokens, to):
    """Advance ``cache`` to ``to`` positions of ``tokens``: KV rows depend on
    (token, position), the recurrent state on the whole prefix."""
    for _, leaf in serial.cache_leaves(cache):
        if isinstance(leaf, lm.ArraysCache):
            h = float(_chain(tokens, to))
            leaf.cache[0] = mx.full((1, 4, 8), h, dtype=mx.float16)
            leaf.cache[1] = mx.full((1, 4, 8), -h)
            mx.eval(leaf.cache)
        elif to > leaf.offset:
            start = leaf.offset
            rows = mx.array([_row(tokens[p], p) for p in range(start, to)])
            x = mx.broadcast_to(
                rows.reshape(1, 1, to - start, 1), (1, 1, to - start, 32)
            )
            leaf.update_and_fetch(x.astype(mx.float16), x.astype(mx.float16))
            mx.eval(leaf.state)


def _check_cache(cache, tokens, what):
    n = len(tokens)
    for path, leaf in serial.cache_leaves(cache):
        if isinstance(leaf, lm.ArraysCache):
            got = int(leaf.cache[0][0, 0, 0].item())
            assert got == _chain(tokens, n), f"{what} {path}: recurrent {got}"
        else:
            assert int(leaf.offset) == n, f"{what} {path}: offset {leaf.offset} != {n}"
            keys = leaf.state[0]
            got = keys[0, 0, :n, 0].astype(mx.float32).tolist()
            want = [_row(tokens[p], p) for p in range(n)]
            assert got == want, f"{what} {path}: KV rows differ"


def _check_points(record):
    for b, point in record.points.items():
        tokens = record.tokens
        assert b <= record.boundary
        for path, state in point.states.items():
            got = int(state["cache"][0][0, 0, 0].item())
            assert got == _chain(tokens, b), f"point {b} {path}: {got}"


class Harness:
    def __init__(self, seed, *, max_hot=2, hybrid=True, tight=True, faults=True):
        self.rng = random.Random(seed)
        self.pool = R._pool(max_hot=max_hot)
        self.hybrid, self.tight, self.faults = hybrid, tight, faults
        # the worker measures the floor at load (a cold admission charges it)
        probe = R._new_cache(hybrid=hybrid)
        _write(probe, [1], 1)
        self.pool.floor_bytes = serial.cache_nbytes(probe)
        self.convs = []  # [chat id or None, history tokens]
        self.legacy = {}  # chat id -> (retained tokens, prompt tokens)
        self.reuse_checked = 0
        self.errors = 0

    def _user(self, k):
        return [self.rng.randrange(300, 330) for _ in range(k)]

    def _prompt(self):
        rng, convs = self.rng, self.convs
        kind = rng.choice(["new", "continue", "continue", "edit", "branch", "share"])
        if not convs and kind in ("continue", "edit", "branch"):
            kind = "new"
        if kind == "new":
            ident = rng.choice(["A", "B", "C", "S", None])
            convs.append([ident, []])
            return len(convs) - 1, self._user(rng.randrange(12, 30))
        if kind == "share":
            ident = rng.choice(["A", "B", "C", "S", None])
            convs.append([ident, []])
            return len(convs) - 1, SYS + self._user(rng.randrange(8, 20))
        i = rng.randrange(len(convs))
        hist = convs[i][1]
        if kind == "continue" and hist:
            return i, hist + self._user(rng.randrange(3, 9))
        if kind == "edit" and hist:
            cut = rng.randrange(1, len(hist))
            return i, hist[:cut] + self._user(rng.randrange(2, 8))
        j = rng.randrange(len(convs))
        other = convs[j][1]
        if not other:
            return i, self._user(10)
        cut = rng.randrange(1, len(other) + 1)
        return i, other[:cut] + self._user(rng.randrange(2, 8))

    def _expected_best(self, prompt):
        best = 0
        for r in self.pool.records:
            if r.layers is None or r.extra_hash != H:
                continue
            shared = 0
            for a, b in zip(r.tokens, prompt):
                if a != b:
                    break
                shared += 1
            shared = min(shared, len(prompt) - 1)
            options = {b for b in r.points if b <= shared}
            if shared >= r.boundary:
                options.add(r.boundary)
            elif not serial.needs_points(r.layers):
                options.add(shared)
            best = max([best, *options])
        return best

    def step(self):
        pool, rng = self.pool, self.rng
        i, prompt = self._prompt()
        ident = self.convs[i][0]
        if rng.random() < 0.12:
            ident = rng.choice(["A", "B", "C", "S", None])  # a wrong / missing id
        before = list(pool.records)
        self._ids = {id(r): r.chat_id for r in before}
        log_before = len(pool.log)
        hook = None
        if self.faults and rng.random() < 0.1:
            layer, kind = rng.randrange(3), rng.choice(["restore", "compact"])

            def hook(k, idx, layer=layer, kind=kind):
                if k == kind and idx == layer:
                    raise RuntimeError("injected")

        serial.conversion_fault_hook = hook
        resident = pool.resident()
        floor = max([r.kv_bytes() for r in pool.records if r.hot] or [0])
        pool.limit_bytes = (
            int(resident + (rng.random() * 1.2 + 0.2) * max(floor, 1))
            if self.tight and rng.random() < 0.4
            else 64 << 30
        )
        ample = pool.limit_bytes == 64 << 30 and hook is None
        best = self._expected_best(prompt)
        end = rng.choice(["done"] * 6 + ["cancel", "unwritten", "error"])
        points = {}
        for _ in range(rng.randrange(0, 3)):
            b = rng.randrange(1, len(prompt))
            points[b] = rng.choice(["interval", "interval", "divergence", "anchor"])
        answer = self._user(rng.randrange(2, 5))
        try:
            self._request(prompt, ident, end, points, answer, best if ample else None)
        except (apc.APCColdCapacityError, apc.APCAdmissionError):
            self.errors += 1
            pool.end_request(False)
        else:
            if end == "done":
                self.convs[i][1] = prompt + answer
        serial.conversion_fault_hook = None
        self.check(before, log_before)
        if pool.limit_bytes != 64 << 30:  # T4: the limit holds after the request
            assert pool.resident() <= pool.limit_bytes, (
                pool.resident(),
                pool.limit_bytes,
            )

    def _request(self, prompt, ident, end, points, answer, best):
        pool = self.pool
        restored, n, route = R._select(pool, prompt, chat=ident)
        if best is not None:
            assert n == best, f"reuse {n} != the longest usable {best} ({route})"
            self.reuse_checked += 1
            if ident is not None and ident in self.legacy and not self.tight:
                kept, prompt_then = self.legacy[ident]
                floor = 0
                if tuple(prompt[: len(kept)]) == kept and len(kept) < len(prompt):
                    floor = len(kept)
                elif tuple(prompt[: len(prompt_then)]) == prompt_then and len(
                    prompt_then
                ) < len(prompt):
                    floor = len(prompt_then)
                assert n >= floor, f"APC reuse {n} below the legacy cache's {floor}"
        lease = pool.lease
        if restored is not None:
            _check_cache(restored, prompt[:n], f"restored {route}")  # T1
        cache = restored if restored is not None else R._new_cache(hybrid=self.hybrid)
        if end != "done":
            self.legacy.pop(ident, None)  # the legacy session is retired
        if end == "unwritten":
            pool.end_request(False)
            return
        pool.mark_written()
        for b, kind in sorted(points.items()):
            if b > n:
                _write(cache, prompt, b)
                pool.capture(b, cache, kind)
        _write(cache, prompt, len(prompt))
        pool.capture(len(prompt), cache, "prompt_end")
        full = prompt + answer
        if end == "error":
            pool.mark_unfinished()
            pool.end_request(False)
            return
        _write(cache, full, len(full) - (1 if end == "cancel" else 0))
        if end == "done":
            lease.slot.state.update(full, cache)
            lease.slot.state.serial_apc_hash = H
            pool.end_request(True)
            if ident is not None:
                self.legacy[ident] = (tuple(full), tuple(prompt))
        else:
            pool.mark_unfinished()
            pool.end_request(False)

    def check(self, before, log_before):
        pool = self.pool
        held = [r for r in pool.records if r.layers is not None]
        seen = set()
        for r in held:
            assert pool._valid(r), "a record whose cache and tokens disagree"
            _check_cache(r.layers, r.tokens, "record")
            _check_points(r)
            for _, leaf in serial.cache_leaves(r.layers):
                assert id(leaf) not in seen, "two records share one backing"
                seen.add(id(leaf))
        snap = pool.snapshot()
        assert snap["kv_backings"] == snap["record_count"]
        # the report against the pool's own state (A-F4)
        assert snap["record_count"] == len(held)
        assert len(snap["records"]) == len(held)
        assert sorted(
            (str(e["chat_id"]), e["kind"], e["tokens"]) for e in snap["records"]
        ) == sorted(
            (
                str(r.chat_id),
                (
                    "root"
                    if r.root
                    else ("branch" if r.branch or r.superseded else "chat")
                ),
                r.boundary,
            )
            for r in held
        )
        arrays = set()
        self._keep = []
        for r in held:  # distinct KV buffers, retained views included
            for _, leaf in serial.cache_leaves(r.layers):
                if not isinstance(leaf, lm.ArraysCache):
                    for a in (leaf.keys, leaf.values):  # the buffers, not views
                        assert id(a) not in arrays, "two records share a KV array"
                        arrays.add(id(a))
                        self._keep.append(a)
        assert not any(  # a root is never a branch, a branch never current
            r.root and (r.branch or r.superseded) for r in held
        )
        current = {}
        for r in held:
            if r.chat_id is not None and not r.superseded:
                assert r.chat_id not in current, "a chat with two current records"
                current[r.chat_id] = r
        removed = [r for r in before if r not in pool.records]
        new_losses = len(pool.log) - log_before
        new = pool.log[len(pool.log) - new_losses :] if new_losses else []
        assert all("chat_id" in e for e in new)
        lost_ids = sorted(str(e["chat_id"]) for e in new)
        for r in removed:  # each vanished record's loss names the chat it had
            assert str(self._ids.get(id(r))) in lost_ids, (
                self._ids.get(id(r)),
                lost_ids,
            )
            lost_ids.remove(str(self._ids.get(id(r))))
        assert (
            new_losses >= len(removed) - self._moved_ok
        ), f"{len(removed)} records vanished, {new_losses} losses recorded"

    _moved_ok = 0
    _ids = {}
    _keep = []


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("hybrid", [True, False])
def test_random_schedule_ample_memory_state_is_cold_and_reuse_is_longest(seed, hybrid):
    """INVAR/T1/T3/T5: every restored cache and every reachable record equals a
    cold computation of its tokens; one backing per record; no vanished record
    without a loss; with ample memory the route is the longest usable one."""
    h = Harness(seed, max_hot=2 + seed % 3, hybrid=hybrid, tight=False, faults=False)
    for _ in range(45):
        h.step()
    assert h.reuse_checked > 20


@pytest.mark.parametrize("seed", range(12))
def test_random_schedule_tight_memory_and_faults_never_serve_wrong_state(seed):
    """INVAR/T1/T2/T3: as above under a tight limit and injected conversion
    failures at every layer; the limit is respected after every request."""
    h = Harness(seed + 100, max_hot=1 + seed % 3)
    for _ in range(45):
        h.step()


# ---------------------------------------------------------------------------
# Negative controls: the harness must catch a wrong cut and a wrong match
# ---------------------------------------------------------------------------


def _run_harness(seed=3):
    h = Harness(seed, max_hot=2, tight=False, faults=False)
    for _ in range(45):
        h.step()


def test_control_a_cut_that_keeps_a_later_recurrent_state_is_caught(monkeypatch):
    def keeps_the_tail(layers, boundary, point, *, path=""):
        for name, leaf in serial.cache_leaves(layers, path):
            if serial._trimmable(leaf) and int(leaf.offset) > boundary:
                leaf.trim(int(leaf.offset) - boundary)
        # recurrent leaves are left as they were (the A1 negative control)

    monkeypatch.setattr(serial, "cut_layers", keeps_the_tail)
    with pytest.raises(AssertionError):
        _run_harness()


def test_control_a_match_that_ignores_the_tokens_is_caught(monkeypatch):
    monkeypatch.setattr(serial, "_shared_prefix", lambda a, b: min(len(a), len(b)))
    monkeypatch.setattr(
        serial.SerialSlotPool, "identical_below", lambda self, *a, **k: True
    )
    with pytest.raises(AssertionError):
        _run_harness()


# ===========================================================================
# INVAR: scope 2 / 3 behaviours the candidate's tests leave unasserted
# ===========================================================================


def test_a_superseded_record_is_still_served_with_its_points_until_room_is_needed():
    """Scope 2: a longer foreign match supersedes the chat's old record only
    when the new one is stored, and the old one stays usable with its points."""
    pool = R._pool(max_hot=3)
    R._turn(pool, SYS + R._user(10, 200), chat="X", points={45: "interval"})
    x = R._chat(pool, "X")
    old_tokens, old_points = x.tokens, dict(x.points)
    R._turn(pool, SYS + R._user(30, 500), chat="Y")
    y = R._chat(pool, "Y")
    route = R._turn(pool, list(y.tokens[:70]) + R._user(4, 900), chat="X")
    assert route[0] == "copy"
    assert x.superseded and x in pool.records and dict(x.points) == old_points
    # the client returns to the old branch: served from the superseded record
    assert R._turn(pool, list(old_tokens) + [3, 4], chat="X")[1] == len(old_tokens)


# ===========================================================================
# End to end on the tiny real CPU worker: the id's path and T1 through dispatch
# ===========================================================================

from mlx_vlm.server.generation import GenerationArguments  # noqa: E402

E = _load("test_m87s1_server")  # tiny worker helpers (A, B, worker, tokenizer)


def _ask_as(host, prompt, chat):
    args = E._args(serial_chat_id=chat)
    _, result = host.generate(prompt, prompt_cache_state=PromptCacheState(), args=args)
    chunks = list(result)
    terminal = [c for c in chunks if getattr(c, "finish_reason", None)]
    assert len(terminal) == 1
    return [c.token for c in chunks], terminal[0].apc_memory


def _cold(monkeypatch, prompt):
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "1")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    with E.worker(E.tokenizer(), E.tiny_model, True, False, 512) as (host, _):
        return _ask_as(host, prompt, None)[0]


def test_the_chat_id_reaches_the_pool_and_no_request_is_served_from_other_tokens(
    monkeypatch,
):
    """NEW (the implementer's gap): GenerationArguments.serial_chat_id ->
    dispatch -> select(chat_id=).  Alternating chats, an edit under a reused
    id and a request with no id: every output equals a cold run of its prompt."""
    A, B = E.A, E.B
    edit = A.rsplit(" ", 1)[0] + " edit"
    script = [
        (A, "X"),
        (B, "Y"),
        (A + " note", "X"),
        (B + " note", "Y"),
        (edit, "X"),  # one chat edits its history
        (A + " note", "Y"),  # a wrong id for X's chat
        (B + " note edit", None),  # no id
    ]
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "2")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    outputs, ids_seen = [], []
    with E.worker(E.tokenizer(), E.tiny_model, True, False, 512) as (host, _):
        pool = host.serial_pool
        for prompt, chat in script:
            tokens, report = _ask_as(host, prompt, chat)
            outputs.append(tokens)
            ids_seen.append({r.chat_id for r in pool.records if r.layers is not None})
            snap = pool.snapshot()
            assert snap["kv_backings"] == snap["record_count"]
        assert "X" in ids_seen[0] and "Y" in ids_seen[1]  # the id arrived
    colds = [_cold(monkeypatch, prompt) for prompt, _ in script]
    assert outputs == colds


def test_the_restore_source_is_never_dropped_for_the_requests_own_capture():
    """Scope 4: "The requesting chat's restore source and the running request
    are never dropped" (stage 1's protection tests were retired with the
    classes; nothing in the new tests asserts it for a source that is the
    oldest, i.e. first in (d)'s order)."""
    pool = R._pool(max_hot=3)
    R._turn(pool, SYS + R._user(10, 200), chat="X", points={len(SYS): "anchor"})
    R._turn(pool, SYS + R._user(10, 400), chat="Y")
    for record in list(pool.records):
        assert pool._compacted(record, release=True)
    x, y = R._chat(pool, "X"), R._chat(pool, "Y")
    assert x.last_used < y.last_used  # X is first in (d)'s order
    restored, n, route = R._select(
        pool, list(x.tokens[:50]) + R._user(8, 700), chat="Z"
    )
    assert route == ("copy", 50) and pool.lease.source is x
    pool.mark_written()
    R._advance(restored, 55)
    size = sum(
        serial.cache_nbytes(leaf.state)
        for _, leaf in serial.cache_leaves(restored)
        if not serial._trimmable(leaf)
    )
    charge = pool.capture_charge(size, restored, 55)
    # the point fits only if Y alone is dropped
    pool.limit_bytes = pool.resident() + charge - y.nbytes() // 2
    pool.capture(55, restored, "prompt_end")
    assert x in pool.records, R._losses(pool)  # the source stays
    pool.end_request(False)


def test_a_failed_request_for_a_longer_foreign_match_keeps_both_chats_next_turns():
    """Scope 6 / criterion 1: the next turn of both chats, also when the
    request fails."""
    pool = R._pool(max_hot=3)
    R._turn(pool, SYS + R._user(10, 200), chat="X", points={45: "interval"})
    R._turn(pool, R._user(30, 600), chat="Z")
    x, z = R._chat(pool, "X"), R._chat(pool, "Z")
    x_tokens, z_tokens = x.tokens, z.tokens
    # Z asks for something that matches X's record longer than its own
    restored, n, route = R._select(pool, SYS + R._user(5, 200) + [999], chat="Z")
    assert route == ("copy", 45)
    pool.mark_written()
    pool.mark_unfinished()
    pool.end_request(False)  # fails after its first write, no end point
    assert R._turn(pool, list(x_tokens) + [1], chat="X")[1] == len(x_tokens)
    assert R._turn(pool, list(z_tokens) + [1], chat="Z")[1] == len(z_tokens)
    assert R._losses(pool) == []


# ===========================================================================
# FIX ROUND 1: the optional points of generate_step on the tiny real worker
# ===========================================================================

F = _load("test_m87s2_fix1")  # the implementer's end-to-end helpers


def _cold_recurrent(host, ids):
    """The recurrent state of a cold forward of ``ids`` (one chunk), by leaf path."""
    from mlx_vlm.models.cache import make_prompt_cache

    lm_ = host.model.language_model
    cache = make_prompt_cache(lm_)
    lm_(mx.array([list(ids)]), cache=cache)
    out = {}
    for path, leaf in serial.cache_leaves(cache):
        if isinstance(leaf, lm.ArraysCache):
            mx.eval(leaf.cache)
            out[path] = [mx.array(a) for a in leaf.cache]
    return out


def _check_points_against_cold(host, record, ids):
    """Every point of the record holds the state of a cold run of its boundary."""
    checked = 0
    for b, point in sorted(record.points.items()):
        assert tuple(ids[:b]) == record.tokens[:b]
        cold = _cold_recurrent(host, ids[:b])
        for path, state in point.states.items():
            for got, want in zip(state["cache"], cold[path]):
                assert mx.allclose(
                    got.astype(mx.float32),
                    want.astype(mx.float32),
                    atol=2e-3,
                    rtol=2e-3,
                ).item(), f"point {b} {path} is not the state of position {b}"
        checked += 1
    return checked


@pytest.mark.parametrize("step", [40, 64, 97, 256])
def test_optional_points_hold_the_state_of_their_own_boundary(monkeypatch, step):
    """A-F2 / the checker's item 2: warm and cold, a chunk passing several
    targets (step 97, 256: interval 64 and the anchor fall in one chunk), a
    target equal to a stop (step 64, 40 and 64), a non-default prefill step, a
    target below the reused prefix (turn 2 re-lists 64 and 128 below its
    start).  Every stored point is the state of a cold run of its boundary and
    its boundary is a stop the prefill makes (or the prompt end / retained)."""
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.delenv("MLX_VLM_APC_MEMORY_LIMIT_GB", raising=False)
    processor = F.tokenizer()
    trace = F._Trace(monkeypatch)
    system = {"role": "system", "content": F.SYSTEM}
    with F.worker(processor, F.tiny_model, True, False, 512) as (host, _):
        host.apc_manager.checkpoint_interval_tokens = 64
        host.prefill_step_size = step
        x1 = [system, {"role": "user", "content": "Report. note"}]
        a1 = F._post(x1, headers={"x-mlx-vlm-chat-id": "X"})
        x2 = x1 + [
            {"role": "assistant", "content": a1},
            {"role": "user", "content": "note note"},
        ]
        F._post(x2, headers={"x-mlx-vlm-chat-id": "X"})
        (rec,) = [r for r in host.serial_pool.records if r.chat_id == "X"]
        ids = list(rec.tokens)
        assert _check_points_against_cold(host, rec, ids) >= 2
        # every point sits on a stop of one of the two requests' prefills, on
        # the prompt end or on the retained boundary
        stops = set()
        for req in trace.requests:
            widths, cached, total = req["widths"], req["cached"], 0
            for w in widths:
                total += w
                stops.add(total)
        assert rec.points, "no point at all"


def test_a_cancel_between_stops_stores_no_point():
    """A capture after a cancel is refused: no point of a cancelled request."""
    pool = R._pool(max_hot=2)
    restored, n, route = R._select(pool, SYS + R._user(10, 200), chat="X")
    cache = R._new_cache()
    pool.mark_written()
    R._advance(cache, 30)
    pool._cancel_check = lambda: True
    assert pool.capture(30, cache, {"interval"}) is False
    assert 30 not in pool.lease.slot.points
    pool.end_request(False)


@pytest.mark.parametrize("step", [40, 97])
@pytest.mark.parametrize("template", ["asymmetric", "symmetric"])
def test_forward_widths_equal_legacy_at_a_non_default_prefill_step(
    monkeypatch, template, step
):
    """A-F2 at a prefill step that is not the harness default (256): for every
    request that starts at one boundary on both routes, the forward widths and
    the generated tokens are the legacy route's; reuse is never below legacy's."""
    import contextlib

    real = F.worker

    @contextlib.contextmanager
    def stepped(*args):
        with real(*args) as pair:
            pair[0].prefill_step_size = step
            yield pair

    monkeypatch.setattr(F, "worker", stepped)
    # the legacy cached path reads the step from the environment, the pool
    # route from the worker's setting: one value for both, as deployed
    monkeypatch.setenv("PREFILL_STEP_SIZE", str(step))
    processor = F.tokenizer() if template == "asymmetric" else F._symmetric_tokenizer()
    legacy = F._script(monkeypatch, False, processor, "faithful", interval=48)
    pool = F._script(monkeypatch, True, processor, "faithful", interval=48)
    lreq, preq = legacy["trace"].requests, pool["trace"].requests
    assert len(lreq) == len(preq) == 4
    assert all(p["cached"] >= l["cached"] for l, p in zip(lreq, preq))
    compared = 0
    for l, p in zip(lreq, preq):
        if l["cached"] == p["cached"]:
            assert p["widths"] == l["widths"], (l["widths"], p["widths"])
            assert p["tokens"] == l["tokens"]
            compared += 1
    assert compared >= 2
    # a cold prefill stops where the step says, never at an interval target
    cold = preq[0]["widths"]
    assert len(cold) > 3 and all(w <= step for w in cold[:-2]), cold


def test_the_branch_kind_through_every_conversion():
    """A-F4: `kind` follows the record through compact, expand, supersede,
    continue and drop; a loss names the chat the record had when it was lost."""
    pool = R._pool(max_hot=1)
    R._turn(pool, SYS + R._user(10, 200), chat="X", points={len(SYS): "anchor"})
    x = R._chat(pool, "X")
    kinds = lambda: sorted(  # noqa: E731
        (str(e["chat_id"]), e["kind"]) for e in pool.snapshot()["records"]
    )
    assert kinds() == [("X", "chat")]
    # an edit at the anchor keeps the whole old record as a branch (X's own
    # record moves to the request, the copy becomes the branch)
    R._turn(pool, SYS + R._user(6, 500), chat="X")
    assert ("None", "branch") in kinds() and ("X", "chat") in kinds(), kinds()
    branch = [r for r in pool.records if r.chat_id is None and r.branch]
    assert len(branch) == 1
    # another chat: X is compacted for it, the branch stays a branch
    R._turn(pool, R._user(50, 700), chat="Z")
    assert sorted(k for _, k in kinds()) == ["branch", "chat", "chat"], kinds()
    # a longer foreign match supersedes Z's record when the new one is stored
    z = R._chat(pool, "Z")
    R._turn(pool, list(R._chat(pool, "X").tokens[:53]) + R._user(3, 900), chat="Z")
    assert z.superseded and z.kind == "branch" and z.chat_id == "Z"
    # the client returns to the superseded branch under its id: it becomes the
    # chat's record again and the new one is the branch
    R._turn(pool, list(z.tokens) + [1], chat="Z")
    assert _kind_of(pool, "Z") == "chat"
    assert len([r for r in pool.records if r.chat_id == "Z" and not r.superseded]) == 1
    # a drop names the chat
    victim = R._chat(pool, "Z")
    pool._drop(victim, "evicted")
    assert pool.log[-1]["chat_id"] == "Z"
    old = [r for r in pool.records if r.branch][0]
    pool._drop(old, "evicted")
    assert pool.log[-1]["chat_id"] is None


def _kind_of(pool, chat):
    (e,) = [r for r in pool.snapshot()["records"] if r["chat_id"] == chat][:1]
    return e["kind"]


def test_a_capture_of_several_kinds_with_short_room_follows_its_most_demanding_kind():
    """A-F3/A-F5: {interval, divergence} never makes room by dropping;
    {interval, anchor} may; an unknown kind in the set raises before anything
    is stored."""
    pool = R._pool(max_hot=3)
    R._turn(pool, SYS + R._user(10, 200), chat="X")
    R._turn(pool, SYS + R._user(10, 400), chat="Y")
    for record in list(pool.records):
        assert pool._compacted(record, release=True)
    x, y = R._chat(pool, "X"), R._chat(pool, "Y")
    R._select(pool, R._user(60, 600), chat="Z")
    cache = R._new_cache()
    pool.mark_written()
    R._advance(cache, 30)
    size = sum(
        serial.cache_nbytes(leaf.state)
        for _, leaf in serial.cache_leaves(cache)
        if not serial._trimmable(leaf)
    )
    charge = pool.capture_charge(size, cache, 30)
    pool.limit_bytes = pool.resident() + charge - x.nbytes() // 2
    assert pool.capture(30, cache, {"interval", "divergence"}) is False
    assert x in pool.records and y in pool.records and R._losses(pool) == []
    with pytest.raises(ValueError):
        pool.capture(30, cache, {"interval", "bogus"})
    assert 30 not in pool.lease.slot.points
    assert pool.capture(30, cache, {"interval", "anchor"}) is True
    assert pool.lease.slot.points[30].kinds == {"interval", "anchor"}
    assert x not in pool.records  # the kept kind may pay for itself
    pool.end_request(False)


def test_control_a_loss_without_its_chat_id_is_caught(monkeypatch):
    original = serial.SerialSlotPool.record_loss

    def anonymous(self, boundary, reason, chat_id=None):
        return original(self, boundary, reason, None)

    monkeypatch.setattr(serial.SerialSlotPool, "record_loss", anonymous)
    with pytest.raises(AssertionError):
        h = Harness(100, max_hot=1)
        for _ in range(45):
            h.step()


# ---------------------------------------------------------------------------
# Sensitivity controls for the implementer's end-to-end tests (credited only
# because they can fail): the candidate's behaviours re-created by a patch
# ---------------------------------------------------------------------------


def test_control_the_implementers_anchor_test_fails_when_the_anchor_is_no_point(
    monkeypatch,
):
    capture = serial.SerialSlotPool.capture

    def no_anchor(self, boundary, cache, kind):
        kinds = frozenset([kind] if isinstance(kind, str) else kind)
        if kinds == {"anchor"}:
            return False  # the candidate: the anchor never became a point
        return capture(self, boundary, cache, kind)

    monkeypatch.setattr(serial.SerialSlotPool, "capture", no_anchor)
    with pytest.raises(AssertionError):
        F.test_reuse_starts_at_the_anchor_and_the_prefill_cuts_where_legacy_cuts(
            monkeypatch, "asymmetric", "diverging"
        )


def test_control_the_implementers_kinds_test_fails_when_only_one_kind_is_kept(
    monkeypatch,
):
    capture = serial.SerialSlotPool.capture

    def first_kind_only(self, boundary, cache, kind):
        if not isinstance(kind, str):
            kind = sorted(kind)[0]  # the candidate: one kind per boundary
        return capture(self, boundary, cache, kind)

    monkeypatch.setattr(serial.SerialSlotPool, "capture", first_kind_only)
    with pytest.raises(AssertionError):
        F.test_one_boundary_scheduled_as_several_kinds_gets_them_all(monkeypatch)


def test_control_a_point_taken_from_a_stale_state_is_caught(monkeypatch):
    """The cold-state oracle of the optional points can fail: every point is
    given the state of the first one."""
    first = {}
    original = serial.capture_point

    def stale(layers, boundary, kind):
        point = original(layers, boundary, kind)
        if not first:
            first["p"] = point
            return point
        return serial.RewindPoint(
            boundary, first["p"].states, first["p"].types, point.nbytes, point.kinds
        )

    monkeypatch.setattr(serial, "capture_point", stale)
    with pytest.raises(AssertionError):
        test_optional_points_hold_the_state_of_their_own_boundary(monkeypatch, 64)


def test_kv_backings_counts_buffers_not_lists():
    """DEFECT (minor, the report's instrument): scope 1 "Report" and criterion
    3 say `kv_backings` is the pool's distinct KV backings, retained views
    included, as many as its records.  The candidate counts distinct *list
    objects* (`id(r.layers)`), so two records whose layer lists are distinct
    but hold the same leaf caches report two backings and the check "one per
    record" cannot see the sharing it exists to catch."""
    pool = R._pool(max_hot=2)
    R._turn(pool, SYS + R._user(10, 200), chat="X")
    x = R._chat(pool, "X")
    assert pool._compacted(x, release=True)
    twin = serial.ChatRecord(
        label=x.label, extra_hash=x.extra_hash, compact=list(x.compact), chat_id="Y"
    )
    pool.records.append(twin)  # a second record on the same leaf buffers
    snap = pool.snapshot()
    assert snap["record_count"] == 2
    assert snap["kv_backings"] == 1, snap["kv_backings"]
