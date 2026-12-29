"""Checker's tests of M87 stage 3 part A (behaviour only).

Classes (see the report): [D] reproduces a defect, [I] preserves an invariant,
[N] new behaviour the candidate's tests leave unasserted.
"""

import gc
import os
import random
import subprocess
import sys
import time
import types
import weakref
from types import SimpleNamespace as NS

import mlx.core as mx
import pytest

import mlx_vlm
from mlx_vlm import turboquant as tq
from mlx_vlm.generate import ar
from mlx_vlm.models import cache as kvcache

PKG = os.path.dirname(mlx_vlm.__file__)
H, D = 2, 64


# --------------------------------------------------------------------------
# The released commit's turboquant.py as an independent second module
# --------------------------------------------------------------------------
def _load_old():
    got = subprocess.run(
        ["git", "show", "c978de9a:mlx_vlm/turboquant.py"],
        cwd=PKG,
        capture_output=True,
        text=True,
    )
    if got.returncode:
        pytest.skip("no git history with c978de9a here", allow_module_level=True)
    src = got.stdout
    mod = types.ModuleType("mlx_vlm.turboquant_released")
    mod.__package__ = "mlx_vlm"
    mod.__file__ = tq.__file__
    sys.modules[mod.__name__] = mod
    exec(compile(src, "turboquant_released.py", "exec"), mod.__dict__)
    return mod


OLD = _load_old()


# --------------------------------------------------------------------------
# Building the same cache in both modules
# --------------------------------------------------------------------------
def _kv(rng_key, rows, n):
    k1, k2 = mx.random.split(rng_key)
    return (
        mx.random.normal((rows, H, n, D), key=k1).astype(mx.float16),
        mx.random.normal((rows, H, n, D), key=k2).astype(mx.float16),
    )


CODEC = {"bits": 4}


def build(mod, paddings, used, floor, seed):
    c = mod.BatchTurboQuantKVCache(list(paddings), prealloc_tokens=floor, **CODEC)
    k, v = _kv(mx.random.key(seed), len(paddings), used)
    c.update_and_fetch(k, v)
    return c


def step(c, seed):
    k, v = _kv(mx.random.key(seed), c.batch_size, 1)
    c.update_and_fetch(k, v)


def _leaves(mod, state, idx):
    out = []
    mod._map_state(mod._slice_state(state, idx), lambda a, nd: out.append(a) or a)
    return out


def snap(mod, c):
    return dict(
        idx=c._idx,
        offset=c.offset.tolist(),
        pad=c.left_padding.tolist(),
        elig=c._fused_attention_eligible,
        k=_leaves(mod, c.keys, c._idx),
        v=_leaves(mod, c.values, c._idx),
        klen=mod._state_length(c.keys),
        vlen=mod._state_length(c.values),
        rows=c.batch_size,
    )


def same_contents(a, b):
    for key in ("idx", "offset", "pad", "elig", "rows"):
        assert a[key] == b[key], key
    for key in ("k", "v"):
        assert len(a[key]) == len(b[key])
        for x, y in zip(a[key], b[key]):
            assert x.shape == y.shape and mx.array_equal(x, y).item(), key


def capacity_ok(s, floor):
    """[spec 2] storage exactly the floor while positions fit it."""
    if floor and s["idx"] <= floor:
        assert s["klen"] == s["vlen"] == floor, (s["klen"], s["vlen"], floor)
    else:
        assert s["klen"] >= s["idx"]


# --------------------------------------------------------------------------
# [I] randomised schedule of joins, decode steps and leaves vs the released code
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "codec",
    [{"bits": 4}, {"bits": 3.5}, {"bits": 4, "key_bits": 4, "value_bits": 3}],
    ids=["4", "3.5", "k4v3"],
)
@pytest.mark.parametrize("seed", range(10))
def test_random_schedule_contents_equal_the_released_code(seed, codec, monkeypatch):
    monkeypatch.setitem(CODEC, "bits", codec["bits"])
    for key in ("key_bits", "value_bits"):
        monkeypatch.delitem(CODEC, key, raising=False)
        if key in codec:
            monkeypatch.setitem(CODEC, key, codec[key])
    rnd = random.Random(1000 + seed)
    floor = rnd.choice([0, 48, 64, 96])
    sd = [0]

    def nxt():
        sd[0] += 1
        return seed * 1000 + sd[0]

    def fresh_side():
        n = rnd.choice([1, 1, 2])
        used = rnd.choice(
            [
                rnd.randint(2, 30),
                rnd.randint(30, floor or 60),
                floor - 1,
                floor,
                floor + 1,
            ]
        )
        used = max(2, used)
        pads = [rnd.randint(0, used - 1) if rnd.random() < 0.4 else 0 for _ in range(n)]
        pads[rnd.randrange(n)] = 0
        s = nxt()
        return build(tq, pads, used, floor, s), build(OLD, pads, used, floor, s)

    new, old = fresh_side()
    same_contents(snap(tq, new), snap(OLD, old))
    for _ in range(14):
        op = rnd.choice(["join", "join", "step", "step", "step", "leave"])
        if op == "join" and new.batch_size < 4:
            jn, jo = fresh_side()
            new.extend(jn)
            old.extend(jo)
        elif op == "step":
            s = nxt()
            step(new, s)
            step(old, s)
        elif op == "leave" and new.batch_size > 1:
            keep = sorted(
                rnd.sample(range(new.batch_size), rnd.randint(1, new.batch_size - 1))
            )
            arr = mx.array(keep, mx.int32)
            new.filter(arr)
            old.filter(arr)
        else:
            continue
        a, b = snap(tq, new), snap(OLD, old)
        same_contents(a, b)
        capacity_ok(a, floor)
        # (the released code may hold more, never less than the used part)
        assert a["klen"] <= max(b["klen"], floor)
    # and the next decode step reads identical state (keys of the next token)
    s = nxt()
    step(new, s)
    step(old, s)
    same_contents(snap(tq, new), snap(OLD, old))


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_positions_at_the_floor_and_one_past(delta):
    """[I] join / leave with the longest row at floor-1, floor, floor+1."""
    floor = 64
    for ops in ("join", "leave"):
        new = build(tq, [0, 5], floor + delta, floor, 1)
        old = build(OLD, [0, 5], floor + delta, floor, 1)
        if ops == "join":
            jn, jo = build(tq, [0], 20, floor, 2), build(OLD, [0], 20, floor, 2)
            new.extend(jn)
            old.extend(jo)
        else:
            new.filter(mx.array([1], mx.int32))
            old.filter(mx.array([1], mx.int32))
        a, b = snap(tq, new), snap(OLD, old)
        same_contents(a, b)
        capacity_ok(a, floor)


def test_join_onto_nearly_full_rows_never_holds_more_than_a_floor_D():
    """[D] shown by the spec: 2,487 / 2,560 positions under a floor of 2,048
    (released holds 1.25 floors, 'a short row left behind keeps that')."""
    floor = 64
    new = build(tq, [0], 60, floor, 1)
    new.extend(build(tq, [0], 61, floor, 2))
    new.filter(mx.array([0], mx.int32))
    s = snap(tq, new)
    assert s["klen"] == s["vlen"] == floor


# --------------------------------------------------------------------------
# [N] the charge covers the cache-level peak, in a randomised ordering
# --------------------------------------------------------------------------
def _bytes(c):
    out = []
    tq._map_state(c.keys, lambda a, nd: out.append(a.nbytes) or a)
    tq._map_state(c.values, lambda a, nd: out.append(a.nbytes) or a)
    return sum(out)


def _arrays(c):
    return ar._layer_arrays(c)


@pytest.mark.skipif(not mx.metal.is_available(), reason="peak is the GPU's")
@pytest.mark.parametrize("seed", range(4))
def test_one_layer_peak_within_layer_copies_in_a_random_ordering(seed):
    """[N] extra memory beside the group in a join / leave of one layer is
    within v0.3's bound: one layer of the group's rows + one row of it."""
    rnd = random.Random(seed)
    floor, h, d = 1024, 4, 128
    mx.random.seed(seed)

    def mk(rows, used, pads=None):
        pads = pads or [0] * rows
        c = tq.BatchTurboQuantKVCache(pads, bits=4, prealloc_tokens=floor)
        k = mx.random.normal((rows, h, used, d)).astype(mx.float16)
        c.update_and_fetch(k, k)
        mx.eval(_arrays(c))
        return c

    group = mk(1, rnd.randint(300, 1000))
    one = _bytes(mk(1, 10))  # one row at the floor
    for _ in range(8):
        n = group.batch_size
        if n < 4 and rnd.random() < 0.6:
            other = mk(1, rnd.randint(50, 1000))
            mx.clear_cache()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            group.extend(other)
            mx.eval(_arrays(group))
            other.keys = other.values = None
            extra = mx.get_peak_memory() - base
            rows = group.batch_size
        elif n > 1:
            keep = sorted(rnd.sample(range(n), rnd.randint(1, n - 1)))
            mx.clear_cache()
            base = mx.get_active_memory()
            mx.reset_peak_memory()
            group.filter(mx.array(keep, mx.int32))
            mx.eval(_arrays(group))
            extra = mx.get_peak_memory() - base
            rows = n
        else:
            continue
        assert extra <= one * (rows + 1), (
            extra,
            one,
            rows,
        )  # v0.3 A1 bound (was LAYER_COPIES)
        assert tq._state_length(group.keys) == floor


# --------------------------------------------------------------------------
# [D?] references: old layers released layer by layer
# --------------------------------------------------------------------------
def _entry(rows, used, floor=64, pads=None):
    return build(tq, pads or [0] * rows, used, floor, rows * 100 + used)


def _weak_arrays(c):
    return [weakref.ref(a) for a in _arrays(c)]


def test_join_releases_old_layers_and_donor_arrays():
    """[N] after _extend_cache: the group's old layer arrays, the donor's
    arrays and the incoming list entries are unreachable (weakrefs die)."""
    a = [_entry(1, 40), _entry(1, 41), _entry(1, 42)]
    b = [_entry(1, 20), _entry(1, 21), _entry(1, 22)]
    for e in a + b:
        mx.eval(_arrays(e))
    dead = [w for e in a + b for w in _weak_arrays(e)]
    donors = list(b)
    out = ar._extend_cache(a, b)
    mx.eval([x for e in out for x in _arrays(e)])
    assert b == [None, None, None]  # list entries given up
    assert all(d.keys is None and d.values is None for d in donors)
    del a, donors
    for e in out:
        for x in _arrays(e):
            assert x.shape[0] == 2
    gc.collect()
    # old arrays: only the new ones survive
    alive_old = [w for w in dead if w() is not None]
    assert alive_old == [], len(alive_old)


def test_join_with_pending_next_tokens_graph_does_not_pin_old_layers():
    """[N] a join while the group's pending work is not evaluated: after the
    join, only the new layers are held (the unevaluated tokens graph reads
    the old state until it is evaluated; the engine evaluates it first)."""
    group = [_entry(1, 40)]
    donor = [_entry(1, 20)]
    mx.eval(_arrays(group[0]) + _arrays(donor[0]))
    k, v = _kv(mx.random.key(5), 1, 1)
    group[0].update_and_fetch(k, v)  # lazy decode step, unevaluated
    old = _weak_arrays(group[0])
    pending = group[0].keys
    out = ar._extend_cache(group, donor)
    mx.eval(_arrays(out[0]))
    del group, pending, donor
    gc.collect()
    assert [w for w in old if w() is not None] == []


class _Batch(NS):
    pass


def _gb(cache_list, n):
    """A minimal GenerationBatch for filter()/extend() (unbound methods)."""
    b = _Batch(
        uids=list(range(n)),
        max_tokens=[9] * n,
        _num_tokens=[0] * n,
        token_context=[],
        logits_processors=[],
        thinking_budget_criteria=[],
        seeds=None,
        _row_errors={},
        prompt_cache=cache_list,
        _current_tokens=None,
        _current_lps=None,
        _next_tokens=mx.arange(n),
        _next_lps=None,
        _next_top_idx=None,
        _next_top_lp=None,
        _rope_deltas=None,
        _eval_pending_state=lambda: None,
        _ensure_logits_processor_slots=lambda force=False: None,
        _ensure_token_context=lambda force=False: None,
        isolate_row_errors=False,
    )
    return b


def test_leave_releases_old_layers_one_by_one_with_a_recurrent_layer():
    """[N] mixed layers (packed KV + recurrent state): after a leave every
    old array is dead; the survivors read the same rows."""
    rec = kvcache.ArraysCache(2, left_padding=[0, 0, 0])
    rec.cache = [mx.random.normal((3, 4)), mx.random.normal((3, 5))]
    tqc = _entry(3, 40, pads=[0, 3, 5])
    mx.eval(_arrays(tqc) + rec.cache)
    before = [snap(tq, tqc)]
    old = _weak_arrays(tqc) + [weakref.ref(x) for x in rec.cache]
    expect = (
        rec.cache[1][1:].tolist() if False else rec.cache[0][mx.array([1, 2])].tolist()
    )
    gb = _gb([rec, tqc], 3)
    del tqc
    ar.GenerationBatch.filter(gb, [1, 2])
    mx.eval(_arrays(gb.prompt_cache[1]) + gb.prompt_cache[0].cache)
    gc.collect()
    assert [w for w in old if w() is not None] == []
    assert gb.prompt_cache[0].cache[0].tolist() == expect
    assert gb.uids == [1, 2] and gb.prompt_cache[1].batch_size == 2
    assert getattr(gb, "_broken", None) is None
    assert before


def test_leave_of_the_last_row_empties_the_batch_and_is_not_broken():
    """[N] filter([]) clears the list; the batch is usable for a join."""
    gb = _gb([_entry(1, 30)], 1)
    ar.GenerationBatch.filter(gb, [])
    assert gb.prompt_cache == [] and gb.uids == [] and gb._next_tokens is None
    assert getattr(gb, "_broken", None) is None


# --------------------------------------------------------------------------
# [N] a failed join / leave breaks the batch; nothing uses it again
# --------------------------------------------------------------------------
@pytest.mark.parametrize("where", ["join", "leave"])
@pytest.mark.parametrize("layer", [0, 2])
def test_failure_at_first_and_last_layer_breaks_the_batch(monkeypatch, where, layer):
    cl = [_entry(2, 40), _entry(2, 40), _entry(2, 40)]
    other = [_entry(1, 20), _entry(1, 20), _entry(1, 20)]
    mx.eval([x for e in cl + other for x in _arrays(e)])
    gb = _gb(cl, 2)
    og = _gb(other, 1)
    og.uids = [7]
    calls = {"n": 0}
    real = ar._settle_layer

    def failing(entry):
        if calls["n"] == layer:
            calls["n"] += 1
            raise RuntimeError("boom")
        calls["n"] += 1
        return real(entry)

    monkeypatch.setattr(ar, "_settle_layer", failing)
    with pytest.raises(RuntimeError, match="boom"):
        if where == "join":
            ar.GenerationBatch.extend(gb, og)
        else:
            ar.GenerationBatch.filter(gb, [0])
    monkeypatch.setattr(ar, "_settle_layer", real)
    assert "boom" in gb._broken
    for call in (
        lambda: ar.GenerationBatch.filter(gb, [0]),
        lambda: ar.GenerationBatch.extend(gb, _gb([_entry(1, 5)] * 3, 1)),
        lambda: ar.GenerationBatch.next(gb),
    ):
        with pytest.raises(RuntimeError, match="half changed"):
            call()


def test_failure_inside_the_cache_extend_itself_breaks_the_batch(monkeypatch):
    """[N] the cache's own extend raising (not only the settle) is caught."""
    cl = [_entry(1, 40), _entry(1, 40)]
    other = [_entry(1, 20), _entry(1, 20)]
    gb, og = _gb(cl, 1), _gb(other, 1)
    og.uids = [9]
    n = {"i": 0}
    real = tq.BatchTurboQuantKVCache._extend_into_floor

    def bad(self, o):
        n["i"] += 1
        if n["i"] == 2:
            raise ValueError("late")
        return real(self, o)

    monkeypatch.setattr(tq.BatchTurboQuantKVCache, "_extend_into_floor", bad)
    with pytest.raises(ValueError, match="late"):
        ar.GenerationBatch.extend(gb, og)
    assert gb._broken


def test_isolated_row_error_leave_failing_breaks_the_batch(monkeypatch):
    """[N] rows that leave because they fail (isolate_row_errors): a failure
    in that leave (inside next()) also ends the batch."""
    cl = [_entry(2, 40), _entry(2, 40)]
    gb = _gb(cl, 2)
    gb._row_errors = {1: RuntimeError("row failed")}
    gb.filter = types.MethodType(ar.GenerationBatch.filter, gb)
    gb._end_failed_rows = types.MethodType(ar.GenerationBatch._end_failed_rows, gb)
    gb.Response = ar.GenerationBatch.Response

    def failing(entry):
        raise RuntimeError("leave-boom")

    monkeypatch.setattr(ar, "_settle_layer", failing)
    with pytest.raises(RuntimeError, match="leave-boom"):
        ar.GenerationBatch.next(gb)
    assert gb._broken


# --------------------------------------------------------------------------
# [I] fp16 layout and APC-off paths do not change
# --------------------------------------------------------------------------
def test_fp16_layout_is_not_layer_by_layer_and_donor_is_kept():
    a = [kvcache.BatchKVCache([0]), kvcache.BatchKVCache([0])]
    b = [kvcache.BatchKVCache([0]), kvcache.BatchKVCache([0])]
    for c in a + b:
        k = mx.random.normal((1, 2, 5, 8))
        c.update_and_fetch(k, k)
    assert ar._layer_by_layer(a, b) is False
    out = ar._extend_cache(a, b)
    assert b[0] is not None and b[0].keys is not None
    assert out[0].keys.shape[0] == 2


def test_admission_formula_is_unchanged_without_a_layer_size():
    from mlx_vlm import apc_admission

    pool = NS(
        floor_bytes=1000,
        pinned_floor_bytes=600,
        layer_floor_bytes=0,
        limit_bytes=1 << 40,
    )
    wa = apc_admission.WorkerAdmission.__new__(apc_admission.WorkerAdmission)
    wa.pool = pool
    assert wa._layered(("ordinary",), 0, 100) is False  # v0.3 A4 gate (was _by_layer)
    assert wa._pinned_floor() == 600


# --------------------------------------------------------------------------
# [N] the real worker: failure at the first / last layer, an idle chat, a waiter
# --------------------------------------------------------------------------
from mlx_vlm.tests.test_m87s3_join import _Fault, _worker, device  # noqa: E402,F401


@pytest.mark.parametrize("where", ["extend", "filter"])
@pytest.mark.parametrize("k", [1, 6])
def test_worker_failure_first_and_last_layer_with_an_idle_chat_and_a_waiter(
    monkeypatch, device, where, k  # noqa: F811
):
    from mlx_vlm.tests.test_m87s2_admission import _Client, _post, _state, _until

    deadline = time.monotonic() + 40
    with _worker(monkeypatch, True) as (worker, patch):
        pool = worker.serial_pool
        admission = worker.__dict__.get("worker_admission")
        pool.limit_bytes = 1 << 40
        idle = _post(
            "/v1/chat/completions",
            dict(
                model="oracle-qwen",
                messages=[{"role": "user", "content": "word20 word21 word22"}],
                max_tokens=3,
                temperature=0,
            ),
            headers={"x-apc-tenant": "oracle-owner", "x-mlx-vlm-chat-id": "idle"},
        )
        assert idle.status_code == 200, idle.text
        before = _state(pool)
        fault = _Fault(patch, where, k=k)
        finished = []
        first = _Client(worker, "A", 400, finished)
        _until(lambda: first.tokens >= 5, deadline)
        if where == "extend":
            fault.arm()
            second = _Client(worker, "B", 400, finished)
        else:
            second = _Client(worker, "B", 12, finished)
            _until(lambda: second.tokens >= 2, deadline)
            fault.arm()
        waiter = _Client(worker, "W", 5, finished)  # arrives with the failure
        for client in (first, second):
            client.thread.join(max(0.1, deadline - time.monotonic()))
            assert not client.thread.is_alive(), f"{client.name} did not end"
        assert fault.raised
        for client in (first, second):
            assert "injected" in str(client.error), client.error
        _until(lambda: fault.dropped, deadline)
        assert fault.after == [], fault.after
        waiter.thread.join(max(0.1, deadline - time.monotonic()))
        assert not waiter.thread.is_alive(), "the waiting request hung"
        if admission is not None:
            _until(lambda: not admission.charges, deadline)
        assert _state(pool) == before
        nxt = _Client(worker, "N", 5, finished)
        nxt.thread.join(max(0.1, deadline - time.monotonic()))
        assert nxt.error is None and nxt.tokens == 5
        print("WAITER", where, k, waiter.tokens, waiter.error)


# --------------------------------------------------------------------------
# [N] a detached row (checkpoint, batch-shaped) resumed around a join
# --------------------------------------------------------------------------
def test_a_batch_shaped_checkpoint_resumed_into_a_group_joins_intact_and_is_released():
    ck = _entry(1, 37)
    leaves = []
    tq._map_state(tq._slice_state(ck.keys, 37), lambda a, nd: leaves.append(a) or a)
    leaves = [mx.contiguous(a) for a in leaves]
    mx.eval(leaves + _arrays(ck))
    row = _gb([ck], 1)
    row.uids = [11]
    g2 = _gb([_entry(2, 50, pads=[0, 7])], 2)
    ar.GenerationBatch.extend(g2, row)
    joined = g2.prompt_cache[0]
    assert joined.batch_size == 3 and g2.uids[-1] == 11
    got = []
    tq._map_state(
        tq._slice_state(joined.keys, joined._idx), lambda a, nd: got.append(a) or a
    )
    pad = joined.left_padding.tolist()[2]
    assert pad == 50 - 37 and joined.offset.tolist()[2] == 37
    for a, b in zip(got, leaves):
        assert mx.array_equal(a[2:3, :, pad:], b).item()
    assert ck.keys is None and row.prompt_cache == [None]  # the checkpoint let go
    assert tq._state_length(joined.keys) == 64


# ==========================================================================
# Round 3 (fix round): the unquantized last layer, the price in time
# ==========================================================================
def kvc(pads, used, floor, seed):
    c = kvcache.BatchKVCache(list(pads), prealloc_tokens=floor)
    k, v = _kv(mx.random.key(seed), len(pads), used)
    if used:
        c.update_and_fetch(k, v)
    return c


def kv_read(c):
    return dict(
        idx=c._idx,
        off=c.offset.tolist(),
        pad=c.left_padding.tolist(),
        k=None if c.keys is None else c.keys[..., : c._idx, :],
        v=None if c.values is None else c.values[..., : c._idx, :],
        cap=None if c.keys is None else c.keys.shape[2],
    )


def kv_same(a, b):
    for key in ("idx", "off", "pad"):
        assert a[key] == b[key], key
    for key in ("k", "v"):
        assert (a[key] is None) == (b[key] is None)
        if a[key] is not None:
            assert (
                a[key].shape == b[key].shape and mx.array_equal(a[key], b[key]).item()
            )


@pytest.mark.parametrize("seed", range(16))
def test_last_layer_random_schedule_reads_as_upstream_and_never_outgrows_floor(seed):
    """[I]/[D S2] BatchKVCache joined / left inside a TurboQuant layout (the
    path under test) vs upstream's own extend / filter on identical copies.
    After every change and each decode step: same rows, offsets, padding,
    idx and next-step state; storage == floor while positions fit."""
    rnd = random.Random(7000 + seed)
    floor = rnd.choice([48, 64, 96])
    n = [0]

    def nxt():
        n[0] += 1
        return seed * 100 + n[0]

    def side():
        rows = rnd.choice([1, 1, 2])
        used = max(2, rnd.choice([rnd.randint(2, floor), floor - 2, floor - 1, floor]))
        pads = [
            rnd.randint(0, used - 1) if rnd.random() < 0.4 else 0 for _ in range(rows)
        ]
        pads[rnd.randrange(rows)] = 0
        s = nxt()
        tqe = build(tq, pads, used, floor, s)
        return [tqe, kvc(pads, used, floor, s)], kvc(pads, used, floor, s)

    group, ref = side()
    for _ in range(14):
        op = rnd.choice(["join", "join", "step", "step", "leave"])
        rows = group[1].batch_size
        if op == "join" and rows < 4:
            g2, r2 = side()
            group = ar._extend_cache(group, g2)
            ref.extend(r2)
        elif op == "step":
            s = nxt()
            cap_before = group[1].keys.shape[2]
            for c in (group[0], group[1], ref):
                k, v = _kv(mx.random.key(s), rows, 1)
                if isinstance(c, tq.BatchTurboQuantKVCache):
                    c.update_and_fetch(k, v)
                else:
                    c.update_and_fetch(k, v)
        elif op == "leave" and rows > 1:
            keep = sorted(rnd.sample(range(rows), rnd.randint(1, rows - 1)))
            gb = _gb(group, rows)
            gb.uids = list(range(rows))
            ar.GenerationBatch.filter(gb, keep)
            group = gb.prompt_cache
            ref.filter(mx.array(keep, mx.int32))
        else:
            continue
        a, b = kv_read(group[1]), kv_read(ref)
        kv_same(a, b)
        if a["idx"] <= floor and op != "step":
            assert a["cap"] == floor, (op, a["cap"], floor)  # S2: no growth
        if op == "step" and a["idx"] <= floor:
            assert group[1].keys.shape[2] == cap_before  # a step never reallocates


@pytest.mark.parametrize("kind", ["tq_first", "kv_only_storage_side"])
def test_last_layer_side_without_storage(kind):
    """[I] a side with no rows and no storage joins; rows-but-no-storage is
    refused for the packed layer before anything changes (last layer then
    untouched)."""
    group = [_entry(1, 30, floor=64), kvc([0], 30, 64, 1)]
    empty = [
        tq.BatchTurboQuantKVCache([], bits=4, prealloc_tokens=64),
        kvcache.BatchKVCache([], prealloc_tokens=64),
    ]
    out = ar._extend_cache(group, empty) if kind == "tq_first" else group
    assert out[1].batch_size == 1
    bare = [
        tq.BatchTurboQuantKVCache([0], bits=4, prealloc_tokens=64),
        kvcache.BatchKVCache([0], prealloc_tokens=64),
    ]
    gb = _gb(group, 1)
    before = id(group[1].keys)
    with pytest.raises(ValueError):
        ar.GenerationBatch.extend(gb, _gb(bare, 1))
    assert id(group[1].keys) == before and getattr(gb, "_broken", None) is None


def test_s2_leave_at_2048_with_two_padding_positions_stays_floor_for_both_layers():
    """[D S2 in the released code] a leave at the floor with 2 padding
    positions left 2046 then grew to 2302."""
    floor = 64
    group = [build(tq, [0, 2], floor, floor, 5), kvc([0, 2], floor, floor, 5)]
    gb = _gb(group, 2)
    ar.GenerationBatch.filter(gb, [1])
    for c in gb.prompt_cache:
        assert (
            c.keys if isinstance(c, kvcache.BatchKVCache) else None
        ) is None or c.keys.shape[2] == floor
    kvl = gb.prompt_cache[1]
    assert kvl._idx == floor - 2 and kvl.keys.shape[2] == floor
    for _ in range(2):
        k, v = _kv(mx.random.key(9), 1, 1)
        kvl.update_and_fetch(k, v)
    assert kvl.keys.shape[2] == floor


def test_last_layer_leave_peak_is_one_new_copy_plus_one_row():
    """[N] real memory: leave on a BatchKVCache layer of 3 rows."""
    floor, h, d = 2048, 8, 128
    mx.random.seed(3)
    k = mx.random.normal((3, h, 1500, d)).astype(mx.float16)
    c = kvcache.BatchKVCache([0, 40, 90], prealloc_tokens=floor)
    c.update_and_fetch(k, k)
    mx.eval(c.keys, c.values)
    row = c.keys.nbytes // 3 * 2  # one row, keys + values
    tqe = [build(tq, [0, 1, 2], 20, 64, 1), c]
    gb = _gb(tqe, 3)
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    ar.GenerationBatch.filter(gb, [1, 2])
    extra = mx.get_peak_memory() - base
    layer_two_rows = row * 2
    assert extra <= layer_two_rows + row + (64 << 20), (extra, row)


# ---- the price in time ----------------------------------------------------
def _ledger(**over):
    from mlx_vlm import apc_admission as ad

    pool = NS(
        floor_bytes=1000,
        layer_floor_bytes=100,
        decode_kv_elements=8,
        pinned_floor_bytes=0,
        workspace=NS(capacity=4096),
        step_workspace=lambda rows, context, **kw: 10,
        prefill_workspace=lambda suffix, context, chunk=None: 50,
    )
    for k, v in over.items():
        setattr(pool, k, v)
    return ad, ad.WorkerAdmission(pool, NS(config=NS(hidden_size=4)))


def _admit(led, charge):
    for peer, amount in charge.raises:
        peer.kv += amount
        peer.nbytes += amount
        charge.nbytes -= amount
    charge.raises = []
    led.charges.append(charge)
    return charge


KEY = ("ordinary",)


def test_a_joiner_cancelled_before_its_first_token_leaves_peers_raised_and_ledger_consistent():
    """[N] the raise belongs to the peer afterwards (never below the group's
    real step); the cancelled joiner's whole charge, prompt part included,
    is gone; first_token on an ended charge changes nothing."""
    ad, led = _ledger()
    a = _admit(led, led.charge_for(prompt_tokens=100, max_tokens=10, key=KEY))
    b = _admit(led, led.charge_for(prompt_tokens=3000, max_tokens=10, key=KEY))
    raised = a.kv
    assert raised == b.kv > 1000 + 10
    led.charges.remove(b)  # cancelled before its first token
    version = led.version
    led.first_token(b)  # a stale call
    assert led.version == version and a.kv == raised
    assert sum(c.nbytes for c in led.charges) == a.nbytes == a.kv + a.prompt


def test_two_prompts_together_second_sees_first_and_each_prompt_given_back_once():
    ad, led = _ledger()
    a = _admit(led, led.charge_for(prompt_tokens=500, max_tokens=10, key=KEY))
    b = _admit(led, led.charge_for(prompt_tokens=500, max_tokens=10, key=KEY))
    assert b.kv > 1000 + 10  # priced as joined (peer present)
    assert a.kv == b.kv  # the first was raised to the joined share
    total = sum(c.nbytes for c in led.charges)
    led.first_token(a)
    led.first_token(a)
    assert a.prompt == 0 and b.prompt > 0


def test_padded_lone_row_after_a_leave_keeps_its_joined_share():
    """[N] a row that stays alone but padded still pays the dequantising
    step: its charge is never lowered when the wide peer ends."""
    ad, led = _ledger()
    a = _admit(led, led.charge_for(prompt_tokens=100, max_tokens=10, key=KEY))
    b = _admit(led, led.charge_for(prompt_tokens=3000, max_tokens=10, key=KEY))
    led.charges.remove(b)
    assert a.kv >= 1000 + max(100, 10 + max(12 * 8 * 3072, ad._IN_FLIGHT // 2))


def test_resumed_row_charge_beside_layered_peers_is_not_below_a_layered_row():
    """[N] a mix of rows priced the new way and stage 2's way: the stage 2
    price of a resumed row stays above the layered per-row price (floor + step
    share) at the same width, first-model sizes."""
    ad, led = _ledger(
        floor_bytes=5_320_000_000,
        layer_floor_bytes=1_070_000_000,
        pinned_floor_bytes=1_070_000_000,
        decode_kv_elements=2048,
        workspace=NS(capacity=262144),
    )
    led.model = NS(config=NS(hidden_size=5120))
    _admit(led, led.charge_for(prompt_tokens=9000, max_tokens=100, key=KEY))
    _admit(led, led.charge_for(prompt_tokens=100000, max_tokens=100, key=KEY))
    layered = led.charges[-1].kv
    r = led.charge_for(prompt_tokens=100000, max_tokens=0, key=KEY, holds=1_000_000_000)
    assert not r.layered and r.nbytes >= layered
