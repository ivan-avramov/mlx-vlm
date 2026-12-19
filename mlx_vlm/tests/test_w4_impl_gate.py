"""M86 W4: the per-block verify gate in ``Tq4Mode.verify_lengths`` on synthetic TurboQuant 4 caches (this machine's GPU).

Two levels, each comparing the gated mode against the ungated modes on the SAME cache state:

* kernel level, one long synthetic cache (245,768 tokens, the served 256K capacity): blocks through ``Tq4Mode.verify`` (the
  production length derivation, ``kv_sequence_length`` of the keys) and ``verify_lengths`` / ``verify_block`` (explicit
  lengths): I1 below T -> X's bytes, I2 at or above T -> V's bytes, I3 the boundary vectors for k 2..5 and the short branch,
  I6 the exact and inexact kernels interleaved on one cache;
* model level, the M72 synthetic qwen3_5 model (TQ4 full-attention layers + a native last layer) driven by ``speculative_verify``
  blocks: per-block identity through the verifier, the route trace on every layer, a straddle block after a partial-accept
  rollback (I6), the mode-independent paths (Design 1) and the absent key (I4).

T in the model-level tests is small (2,600) so the synthetic caches stay small; T is configuration, not a code default.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
from test_tq4_m72_routing import build, stamp_policies
from test_tq4_m72_support import (
    CAP_FULL,
    SCALE,
    bits_equal,
    counts,
    mode_module,
    mx,
    needs_metal,
    normal,
    queries_for,
    state_proxies,
    tq,
    tq4_cache,
    tq4_layers,
)

pytestmark = needs_metal

T_SERVED = 65536  # the adoption value the specification writes in the registry
BIG = 245760 + 8
GATED_NEW = {"gate:exact", "gate:v1"}


def ta():
    return mode_module()


def gated(T=T_SERVED):
    return ta().Tq4Mode("m72_v1", exact_verify_below=T)


def X():
    return ta().Tq4Mode("m72_exact")


def V():
    return ta().Tq4Mode("m72_v1")


@contextlib.contextmanager
def delta():
    before = counts()
    box = SimpleNamespace(d={})
    yield box
    after = counts()
    box.d = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}


@contextlib.contextmanager
def traced(mode, caches=None):
    t = ta().Tq4Trace(caches)
    mode.trace = t
    try:
        yield t
    finally:
        mode.trace = None


@pytest.fixture(scope="module")
def big():
    return tq4_cache(BIG, cap=CAP_FULL, seed=3)


def lengths_from(first, k):
    return [first + j for j in range(k)]


def through_verify(mode, cache, q, last):
    """A block through ``Tq4Mode.verify`` with the keys sliced to ``last`` (the production length derivation)."""
    ks, vs = state_proxies(cache)
    out = mode.verify(
        q, ks[:, :, :last, :], vs[:, :, :last, :], cache=cache, scale=SCALE, mask=None
    )
    if out is not None:
        mx.eval(out)
    return out


def block(mode, cache, q, lengths):
    """``verify_block``: the routed output, or today's per-query loop where the route returns None."""
    ks, vs = state_proxies(cache)
    out = mode.verify_block(cache, q, ks, vs, SCALE, lengths)
    mx.eval(out)
    return out


# ================================================================== kernel level: I1 / I2 through the production derivation
@pytest.mark.parametrize("first", [8192, 32768, T_SERVED - 4096])
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_i1_below_T_is_bitwise_X(big, first, k):
    q = queries_for(k, seed=first + k)
    g = gated()
    with delta() as d, traced(g) as t:
        got = through_verify(g, big, q, first + k - 1)
    want = through_verify(X(), big, q, first + k - 1)
    assert got is not None and bits_equal(got, want)
    assert t.records == [
        {"first": first, "layer": 0, "policy": "m72_exact", "route": "d2_verify"}
    ]
    assert d.d == {"gate:exact": 1, "d2_verify": 1}, d.d


@pytest.mark.parametrize("first", [T_SERVED, 131072, 245760])
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_i2_at_or_above_T_is_bitwise_V(big, first, k):
    q = queries_for(k, seed=first + k)
    g = gated()
    with delta() as d, traced(g) as t:
        got = through_verify(g, big, q, first + k - 1)
    want = through_verify(V(), big, q, first + k - 1)
    assert got is not None and bits_equal(got, want)
    assert t.records == [
        {"first": first, "layer": 0, "policy": "m72_v1", "route": "mma"}
    ]
    assert d.d == {"gate:v1": 1, "mma": 1}, d.d


# the identity checks above discriminate: on these states X's and V's bytes differ for every block size at every length
@pytest.mark.parametrize("first", [8192, T_SERVED - 1, T_SERVED, 131072])
def test_x_and_v_differ_on_this_state(big, first):
    differs = []
    for k in (2, 3, 4, 5):
        q = queries_for(k, seed=first + k)
        lengths = lengths_from(first, k)
        differs.append(
            not bits_equal(
                X().verify_lengths(big, q, SCALE, lengths),
                V().verify_lengths(big, q, SCALE, lengths),
            )
        )
    assert all(differs), differs


# ================================================================== kernel level: I3 boundary
@pytest.mark.parametrize(
    "lengths,policy",
    [([65535, 65536, 65537], "m72_exact"), ([65536, 65537, 65538], "m72_v1")],
)
def test_i3_spec_vectors(big, lengths, policy):
    q = queries_for(3, seed=lengths[0])
    g = gated()
    with traced(g) as t:
        explicit = g.verify_lengths(big, q, SCALE, lengths)
        derived = through_verify(g, big, q, lengths[-1])
    ref = X() if policy == "m72_exact" else V()
    want = ref.verify_lengths(big, q, SCALE, lengths)
    assert bits_equal(explicit, want) and bits_equal(derived, want)
    route = "d2_verify" if policy == "m72_exact" else "mma"
    assert [(r["first"], r["policy"], r["route"]) for r in t.records] == [
        (lengths[0], policy, route)
    ] * 2


# every deployed block size: first = T - 1 -> X, first = T and T + 1 -> V (derived from the key length)
@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize(
    "first,policy",
    [(T_SERVED - 1, "m72_exact"), (T_SERVED, "m72_v1"), (T_SERVED + 1, "m72_v1")],
)
def test_i3_boundary_each_block_size(big, k, first, policy):
    q = queries_for(k, seed=7 * first + k)
    g = gated()
    with traced(g) as t:
        got = through_verify(g, big, q, first + k - 1)
    ref = X() if policy == "m72_exact" else V()
    assert bits_equal(got, through_verify(ref, big, q, first + k - 1))
    assert t.records[0]["first"] == first and t.records[0]["policy"] == policy


# the short-block branch: below T with lengths[0] <= 2048 is X's per-query loop (exact), not D2 or the matrix-unit kernel
@pytest.mark.parametrize(
    "lengths,route",
    [
        ([2047, 2048, 2049], "per_query:short"),
        ([2048, 2049, 2050, 2051, 2052], "per_query:short"),
        ([2049, 2050], "d2_verify"),
        ([600, 601, 602, 603], "per_query:short"),
    ],
)
def test_i3_short_block_branch(big, lengths, route):
    k = len(lengths)
    q = queries_for(k, seed=lengths[0])
    g = gated(4096)
    with delta() as d, traced(g) as t:
        got = block(g, big, q, lengths)
    assert bits_equal(got, block(X(), big, q, lengths))
    assert t.records[0] == {
        "first": lengths[0],
        "layer": 0,
        "policy": "m72_exact",
        "route": route,
    }
    assert d.d.get("gate:exact") == 1 and "mma" not in d.d, d.d
    with delta() as dv:
        block(V(), big, q, lengths)
    assert "mma" in dv.d and not (GATED_NEW & set(dv.d))


# a threshold at or below the short edge still routes by lengths[0] alone
def test_i3_threshold_inside_the_short_range(big):
    g = gated(1000)
    with traced(g) as t:
        a = block(g, big, queries_for(3, 1), [999, 1000, 1001])
        b = block(g, big, queries_for(3, 2), [1000, 1001, 1002])
    assert bits_equal(a, block(X(), big, queries_for(3, 1), [999, 1000, 1001]))
    assert bits_equal(b, block(V(), big, queries_for(3, 2), [1000, 1001, 1002]))
    assert [r["route"] for r in t.records] == ["per_query:short", "mma"]


# ================================================================== kernel level: mode-independent blocks
def test_k_gt_5_and_gapped_are_mode_independent(big):
    g = gated()
    q6 = queries_for(6, 1)
    for lengths in (lengths_from(8000, 6), lengths_from(100000, 6)):
        with delta() as d, traced(g) as t:
            assert g.verify_lengths(big, q6, SCALE, lengths) is None
        assert d.d == {"per_query:k_gt_5": 1}, d.d
        assert t.records[0]["policy"] is None
        assert bits_equal(block(g, big, q6, lengths), block(V(), big, q6, lengths))
        assert bits_equal(block(g, big, q6, lengths), block(X(), big, q6, lengths))
    q3 = queries_for(3, 2)
    for lengths in ([8000, 8002, 8003], [100000, 100001, 100003]):
        with delta() as d:
            assert g.verify_lengths(big, q3, SCALE, lengths) is None
        assert d.d == {"per_query:gapped": 1}, d.d
        assert bits_equal(block(g, big, q3, lengths), block(V(), big, q3, lengths))


def test_batch_cache_falls_back_without_a_gate_counter():
    keys, values = normal((1, 4, 300, 256), 1), normal((1, 4, 300, 256), 2)
    c = tq.BatchTurboQuantKVCache([0], bits=4)
    ks, vs = c.update_and_fetch(keys, values)
    g = gated(100)
    with delta() as d, traced(g) as t:
        assert (
            g.verify(queries_for(3, 3), ks, vs, cache=c, scale=SCALE, mask=None) is None
        )
    assert d.d == {"fallback:batch_cache": 1}, d.d
    assert t.records == [
        {"first": None, "layer": 0, "policy": None, "route": "fallback:batch_cache"}
    ]


# ================================================================== kernel level: I6 no shared scratch between the kernels
def test_i6_interleaved_kernels_on_one_cache(big):
    g = gated()
    qx, qv = queries_for(5, 11), queries_for(3, 12)
    lx, lv = lengths_from(T_SERVED - 4096, 5), lengths_from(131072, 3)
    x_ref = X().verify_lengths(big, qx, SCALE, lx)
    v_ref = V().verify_lengths(big, qv, SCALE, lv)
    mx.eval(x_ref, v_ref)
    for _ in range(2):
        # pollute with the other kernel at a longer / different block before each check
        mx.eval(
            g.verify_lengths(big, queries_for(5, 99), SCALE, lengths_from(245760, 5))
        )
        x = g.verify_lengths(big, qx, SCALE, lx)
        mx.eval(x)
        assert bits_equal(x, x_ref)
        mx.eval(g.verify_lengths(big, queries_for(4, 98), SCALE, lengths_from(9000, 4)))
        v = g.verify_lengths(big, qv, SCALE, lv)
        mx.eval(v)
        assert bits_equal(v, v_ref)
        # a straddle block (lengths[0] < T <= lengths[-1]) right after the inexact kernel: X's bytes
        straddle = lengths_from(T_SERVED - 2, 5)
        qs = queries_for(5, 13)
        mx.eval(
            g.verify_lengths(big, queries_for(5, 97), SCALE, lengths_from(200000, 5))
        )
        s = g.verify_lengths(big, qs, SCALE, straddle)
        mx.eval(s)
        assert bits_equal(s, X().verify_lengths(big, qs, SCALE, straddle))


# ================================================================== trace: off by default, costs nothing when off
def test_trace_is_off_by_default_and_records_nothing(big):
    g = gated()
    assert g.trace is None and ta().Tq4Mode.trace is None
    through_verify(g, big, queries_for(3, 1), 9000)
    assert g.trace is None and "trace" not in vars(g)


def test_trace_layer_index_from_a_cache_list(big):
    other = tq4_cache(3000, cap=3072, seed=9)
    g = gated()
    with traced(g, caches=[other, big]) as t:
        through_verify(g, big, queries_for(2, 1), 9001)
        through_verify(g, other, queries_for(2, 1), 2999)
    assert [r["layer"] for r in t.records] == [1, 0]


# ================================================================== model level (the verifier path)
T_MODEL = 2600


def stamp(m, mode):
    hook = ta().Tq4Mode(mode) if isinstance(mode, str) else mode
    ta().apply_to_model(m.lm, hook)
    return hook


def model(T, mode):
    m = build(T, mode=None)
    m.hook = stamp(m, mode)
    return m


def vstep(m, k, *, accept=None, seed=5):
    """One speculative_verify block of k tokens; ``accept`` < k is a partial accept (the rejected tail rolled back)."""
    ids = mx.array([[(seed + 3 * i) % 64 for i in range(k)]], dtype=mx.int32)
    out = m.lm(ids, cache=m.cache, speculative_verify=True)
    mx.eval(out.logits)
    out.gdn_states.commit(k if accept is None else accept)
    return out.logits


def plain(m, n, seed=5):
    ids = mx.array([[(seed + 3 * i) % 64 for i in range(n)]], dtype=mx.int32)
    out = m.lm(ids, cache=m.cache)
    mx.eval(out.logits)
    return out.logits


def same(a, b):
    return a.shape == b.shape and bool(mx.array_equal(a, b).item())


def offset(m):
    return tq4_layers(m.cache)[0].offset


def check_trace(t, m, policy, route, first):
    tq4_ids = {id(c) for c in tq4_layers(m.cache)}
    by_layer = {}
    for r in t.records:
        by_layer.setdefault(r["layer"], []).append(r)
    tq4_idx = [i for i, c in enumerate(m.cache) if id(c) in tq4_ids]
    assert tq4_idx and all(len(by_layer.get(i, [])) == 1 for i in tq4_idx), t.records
    for i in tq4_idx:
        assert by_layer[i][0] == {
            "first": first,
            "layer": i,
            "policy": policy,
            "route": route,
        }
    rest = [r for i, rs in by_layer.items() if i not in tq4_idx for r in rs]
    assert rest and all(r["route"] == "native:verify" for r in rest), t.records
    # the native last layer carries ``first`` from its key length (the same block, the same T_eff)
    assert all(r["first"] == first and r["policy"] is None for r in rest), t.records


# I1 / I2 through the model: per block bitwise equal to the ungated mode on the same state; the trace on every layer
@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize(
    "prefix,ref,route",
    [
        (2100, "m72_exact", "d2_verify"),
        (1000, "m72_exact", "per_query:short"),
        (3000, "m72_v1", "mma"),
    ],
)
def test_model_block_identity_and_trace(prefix, ref, route, k):
    a, b = model(prefix, gated(T_MODEL)), model(prefix, ref)
    with delta() as d, traced(a.hook, caches=a.cache) as t:
        la = vstep(a, k)
    assert same(la, vstep(b, k))
    check_trace(t, a, ref, route, prefix + 1)
    gate = "gate:exact" if ref == "m72_exact" else "gate:v1"
    n_tq4 = len(tq4_layers(a.cache))
    assert d.d.get(gate) == n_tq4 and not (GATED_NEW - {gate}) & set(d.d), d.d
    assert ("mma" in d.d) == (ref == "m72_v1"), d.d


# the boundary through the model: lengths[0] = T - 1 -> X, = T -> V
@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("first,ref", [(T_MODEL - 1, "m72_exact"), (T_MODEL, "m72_v1")])
def test_model_boundary(first, ref, k):
    a, b = model(first - 1, gated(T_MODEL)), model(first - 1, ref)
    with traced(a.hook, caches=a.cache) as t:
        la = vstep(a, k)
    assert same(la, vstep(b, k))
    assert {r["first"] for r in t.records if r["policy"]} == {first}
    assert {r["policy"] for r in t.records if r["policy"]} == {ref}


# I6: blocks below, straddling and above T with partial accepts and rollbacks in between; the reference twin is
# re-stamped per block with the policy the gate must choose, so every block is compared on the same state
def test_i6_straddle_after_partial_accept_rollback():
    a, b = model(2594, gated(T_MODEL)), model(2594, "m72_exact")
    script = (
        [  # (k, accept, decode after, expected policy, expected first query length)
            (5, 2, False, "m72_exact", 2595),  # [2595..2599] below T; keep 2 -> 2596
            (
                5,
                1,
                False,
                "m72_exact",
                2597,
            ),  # [2597..2601] straddles T; keep 1 -> 2597
            (4, 1, False, "m72_exact", 2598),  # [2598..2601] straddles; keep 1 -> 2598
            (
                3,
                1,
                True,
                "m72_exact",
                2599,
            ),  # [2599..2601] straddles; keep 1 + a decode -> 2600
            (3, 0, False, "m72_v1", 2601),  # above T; reject all -> 2600
            (
                5,
                1,
                True,
                "m72_v1",
                2601,
            ),  # the same position after the zero accept; keep 1 + decode -> 2602
            (2, 1, False, "m72_v1", 2603),
        ]
    )
    seed = 1
    for k, accept, decode, policy, first in script:
        seed += 1
        stamp(b, policy)
        assert offset(a) == offset(b) == first - 1
        with traced(a.hook, caches=a.cache) as t:
            la = vstep(a, k, accept=accept, seed=seed)
        lb = vstep(b, k, accept=accept, seed=seed)
        assert same(la, lb), (k, accept, policy, first)
        assert {(r["policy"], r["first"]) for r in t.records if r["policy"]} == {
            (policy, first)
        }
        assert offset(a) == offset(b) == first - 1 + accept
        if decode:  # a plain decode token between blocks
            assert same(plain(a, 1, seed=seed), plain(b, 1, seed=seed))


# Design 1: prefill chunks, the short prefill row, plain decode and k > 5 do not consult the gate: same bytes and
# the same counters as V and as X (no gate counter)
@pytest.mark.parametrize(
    "n,verify,route",
    [
        (512, False, "p2s"),
        (3, False, "mma_prefill"),
        (1, False, "d2"),
        (6, True, "per_query:k_gt_5"),
        (1, True, "d2"),
    ],
    ids=["prefill", "short_prefill", "decode", "verify_k6", "verify_k1"],
)
def test_model_mode_independent_paths(n, verify, route):
    outs, deltas = [], []
    for mode in (gated(T_MODEL), "m72_v1", "m72_exact"):
        m = model(2100, mode)
        with delta() as d:
            if verify:
                outs.append(vstep(m, n))
            else:
                outs.append(plain(m, n))
        deltas.append(d.d)
    assert same(outs[0], outs[1]) and same(outs[0], outs[2])
    assert deltas[0] == deltas[1] == deltas[2], deltas
    assert route in deltas[0] and not (GATED_NEW & set(deltas[0])), deltas[0]


# ================================================================== I4: the key absent is today's V
def test_i4_absent_key_is_todays_v():
    a, b = model(2100, ta().Tq4Mode("m72_v1", exact_verify_below=None)), model(
        2100, "m72_v1"
    )
    assert a.hook.exact_verify_below is None
    for k in (2, 3, 5):
        with delta() as da:
            la = vstep(a, k)
        with delta() as db:
            lb = vstep(b, k)
        assert same(la, lb)
        assert da.d == db.d and "mma" in da.d and not (GATED_NEW & set(da.d)), (
            da.d,
            db.d,
        )
    for mode in ("m72_v1", "m72_exact"):  # no gate counter ever appears without the key
        m = model(3000, mode)
        with delta() as d:
            vstep(m, 3)
            plain(m, 1)
        assert not (GATED_NEW & set(d.d)), d.d


def test_stamping_after_policies_keeps_the_loader_shape():
    m = build(2100, mode=None)
    stamp_policies(m.lm)
    hook = gated(T_MODEL)
    assert ta().apply_to_model(m.lm, hook) > 0
    assert m.lm.tq4_attention is hook
    assert hook.name == "m72_v1" and hook.exact_verify_below == T_MODEL
