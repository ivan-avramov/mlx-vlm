"""M86 W4 (frozen, delivery 1): the exact-verify gate on V (``m72_v1``) below a context threshold T.

Spec: ``.w4-material/spec.md`` v0.2, Goal, Design 1-4, Acceptance I1-I6. Every `lengths[0] < T` verify block routes as
``m72_exact`` (X) routes it; every other block as ``m72_v1`` (V) does; the key absent leaves V byte for byte.

THE ONLY NAMES TO ADJUST (the spec leaves them to the implementer; everything else below is behaviour):
  * ``FLAG``    the worker CLI flag (mlx-serve's argv carries the same flag: see the mlx-serve file's discovery test)
  * ``ENV_T``   the worker environment variable the CLI always writes
  * ``GATE_KW`` the keyword ``Tq4Mode`` takes for T (the helper ``gated`` also sets ``ENV_T`` before constructing, so an
                implementation that reads the environment in ``Tq4Mode.__init__`` works without the keyword)
No test depends on the runtime report's key name for T (it is searched for as a value) or on the trace (see the report).

Every test is classed in its comment: [fix] reproduces a failure the specification fixes (V serves below-T blocks inexactly),
[invariant] preserves an invariant of today's code, [new] exercises new behaviour.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent)
)  # the sibling M72 helper modules

from test_tq4_m72_support import (  # noqa: E402
    BF16,
    NKV,
    SCALE,
    bits_equal,
    counted,
    mode_module,
    model_cache,
    mx,
    needs_metal,
    queries_for,
    shared_cache,
    state_proxies,
    tiny_model,
    tq,
    tq4_cache,
)

from mlx_vlm import attention_policy as ap  # noqa: E402
from mlx_vlm import mtp_verify_scan as mv  # noqa: E402
from mlx_vlm.server import cli as cli_module  # noqa: E402
from mlx_vlm.server import generation as generation_module  # noqa: E402

FLAG = "--tq4-exact-verify-below"
ENV_T = "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"
GATE_KW = "exact_verify_below"

ENV_MODE = "MLX_VLM_TQ4_ATTENTION"
TODAY = {  # the route counters today's code can produce (new names appear only with the key set)
    "mma", "d2_verify", "d2", "single_pass", "p2s", "mma_prefill", "per_query:short",
    "per_query:k_gt_5", "per_query:gapped", "native:prefill", "native:verify", "native:decode",
}  # fmt: skip

pytestmark = needs_metal

GATE = 2600  # the test threshold: > 2048 so X's d2_verify and short branches both lie below it for suitable states
N = 2700  # the state every block test reads (cap == N)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        ENV_MODE, ENV_T, "TQ_DECODE_2PASS_LEGACY", "MLX_VLM_ATTENTION_POLICY", "MLX_VLM_MTP_VERIFY_SCAN",
        "MLX_VLM_MTP_VERIFY_AB", "MLX_VLM_DRAFT_KIND", "MLX_VLM_DRAFT_MODEL", "MLX_VLM_MAX_KV_SIZE",
    ):  # fmt: skip
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gated(monkeypatch):
    """gated(T, name="m72_v1") -> a ``Tq4Mode`` carrying the threshold (keyword, else the environment)."""

    def make(T, name="m72_v1"):
        ta = mode_module()
        monkeypatch.setenv(ENV_T, str(T))
        try:
            return ta.Tq4Mode(name, **{GATE_KW: T})
        except TypeError:
            return ta.Tq4Mode(name)

    return make


def X():
    return mode_module().Tq4Mode("m72_exact")


def V():
    return mode_module().Tq4Mode("m72_v1")


def lens(first, k):
    return [first + i for i in range(k)]


def run_block(mode, cache, k, lengths, seed=7):
    """One verify block through ``verify_block`` (the router plus today's per-query loop as the fallback)."""
    q = queries_for(k, seed)
    ks, vs = state_proxies(cache)
    with counted() as c:
        out = mode.verify_block(cache, q, ks, vs, SCALE, lengths)
        mx.eval(out)
    # amended (delivery 3): the gate's own counters (``gate:*``) are allowed new names (Design 3); the comparisons below are
    # on X's / V's route names and counts only (the delivery-2 file asserts the gate's names)
    return out, ungated(c.delta)


def ungated(delta):
    return {k: v for k, v in delta.items() if not k.startswith("gate:")}


def routes(delta):
    return {k for k, v in delta.items() if v > 0}


# ================================================================== I1 / I2 / I3: per block, on the same state
# [fix] I1: a block with lengths[0] < T is bit-identical to X's and counts X's routes (V serves it through mma today)
@pytest.mark.parametrize("k", (2, 3, 4, 5))
@pytest.mark.parametrize("first", (2100, 2400, GATE - 5, GATE - 1))
def test_below_threshold_block_is_x_bitwise(gated, k, first):
    cache = shared_cache(N, cap=N)
    g, (ox, dx) = gated(GATE), run_block(X(), cache, k, lens(first, k))
    og, dg = run_block(g, cache, k, lens(first, k))
    assert dx == {"d2_verify": 1}, dx
    assert dg == dx, (dg, dx)
    assert bits_equal(og, ox)


# [fix] I2: a block with lengths[0] >= T is bit-identical to V's and counts V's route
@pytest.mark.parametrize("k", (2, 3, 4, 5))
@pytest.mark.parametrize("first", (GATE, GATE + 1, GATE + 40, N - 4))
def test_at_or_above_threshold_block_is_v_bitwise(gated, k, first):
    cache = shared_cache(N, cap=N)
    first = min(first, N - k + 1)
    ov, dv = run_block(V(), cache, k, lens(first, k))
    og, dg = run_block(gated(GATE), cache, k, lens(first, k))
    assert dv == {"mma": 1}, dv
    assert dg == dv, (dg, dv)
    assert bits_equal(og, ov)


# [invariant] the comparison above is not vacuous: V and X differ in bits on this state (else a wrong route would pass)
@pytest.mark.parametrize("k", (3, 5))
def test_v_and_x_differ_on_the_test_state(k):
    cache = shared_cache(N, cap=N)
    ox, _ = run_block(X(), cache, k, lens(2650, k))
    ov, _ = run_block(V(), cache, k, lens(2650, k))
    assert not bits_equal(ox, ov)


# [new] I3: the explicit boundary vectors through ``verify_lengths``; lengths[0] decides, the straddle block is X whole
@pytest.mark.parametrize("k", (2, 3, 4, 5))
def test_boundary_vectors_route_by_first_length(gated, k):
    cache = shared_cache(N, cap=N)
    q = queries_for(k, 9)
    g = gated(GATE)
    cases = {  # lengths[0] -> expected counter
        GATE
        - 1: "d2_verify",  # [T-1, T, ...]: first below, later rows at or above T: still X
        GATE: "mma",  # [T, T+1, ...]
        GATE + 1: "mma",
        GATE - k: "d2_verify",
    }
    for first, expect in cases.items():
        with counted() as c:
            out = g.verify_lengths(cache, q, SCALE, lens(first, k))
            mx.eval(out)
        assert ungated(c.delta) == {expect: 1}, (first, k, c.delta)


# [new] I3 literal vectors of the spec, k = 3: [T-1, T, T+1] -> X, [T, T+1, T+2] -> V
def test_spec_boundary_vectors_literal(gated):
    cache = shared_cache(N, cap=N)
    q = queries_for(3, 9)
    g = gated(GATE)
    with counted() as c:
        mx.eval(g.verify_lengths(cache, q, SCALE, [GATE - 1, GATE, GATE + 1]))
    assert ungated(c.delta) == {"d2_verify": 1}, c.delta
    with counted() as c:
        mx.eval(g.verify_lengths(cache, q, SCALE, [GATE, GATE + 1, GATE + 2]))
    assert ungated(c.delta) == {"mma": 1}, c.delta


# [new] I3 through the production length derivation (``Tq4Mode.verify``: lengths from the key length and k)
@pytest.mark.parametrize("k", (2, 3, 4, 5))
@pytest.mark.parametrize("first_offset,expect", [(-1, "d2_verify"), (0, "mma")])
def test_production_length_derivation(gated, k, first_offset, expect):
    cache = shared_cache(N, cap=N)
    first = GATE + first_offset
    T_eff = first + k - 1  # lengths[0] = T_eff - k + 1
    ks, vs = state_proxies(cache)
    q = queries_for(k, 11)
    with counted() as c:
        out = gated(GATE).verify(
            q,
            ks[:, :, :T_eff, :],
            vs[:, :, :T_eff, :],
            cache=cache,
            scale=SCALE,
            mask="causal",
        )
        mx.eval(out)
    assert ungated(c.delta) == {expect: 1}, c.delta


# [fix] I3 short-block branch: below T and lengths[0] <= 2048, X's per-query loop (counted per_query:short), bit-identical
@pytest.mark.parametrize("k", (2, 3, 5))
def test_short_block_below_threshold_takes_xs_per_query_loop(gated, k):
    cache = shared_cache(2040, cap=2040)
    first = 2040 - k + 1
    ox, dx = run_block(X(), cache, k, lens(first, k))
    og, dg = run_block(gated(GATE), cache, k, lens(first, k))
    assert "per_query:short" in dx and "mma" not in dx, dx
    assert "mma" not in dg, dg
    assert {k_: v for k_, v in dg.items()} == dx, (dg, dx)
    assert bits_equal(og, ox)


# [invariant] a threshold at or below 2048: blocks at or above T take V (mma) even where X would run its short branch
def test_threshold_below_the_short_limit_sends_short_blocks_at_or_above_to_v(gated):
    cache = shared_cache(2040, cap=2040)
    ov, dv = run_block(V(), cache, 3, lens(2038, 3))
    og, dg = run_block(gated(1500), cache, 3, lens(2038, 3))
    assert dv == {"mma": 1} and dg == dv, (dv, dg)
    assert bits_equal(og, ov)
    # and just below T (1500) on a 1499-first block: X's short loop
    cache2 = shared_cache(1600, cap=1600)
    ox, dx = run_block(X(), cache2, 3, lens(1499, 3))
    og, dg = run_block(gated(1500), cache2, 3, lens(1499, 3))
    assert "per_query:short" in dx and dg == dx
    assert bits_equal(og, ox)


# ================================================================== I4: the key absent is today's V
# [invariant] no key: every block is V's (counters, bits), whatever its length, short ones included
@pytest.mark.parametrize("first", (900, 2040, 2100, 2650))
def test_absent_key_is_v_byte_for_byte(first):
    cache = shared_cache(N, cap=N)
    k = 3
    ov, dv = run_block(V(), cache, k, lens(first, k))
    o2, d2 = run_block(mode_module().Tq4Mode("m72_v1"), cache, k, lens(first, k))
    assert dv == {"mma": 1} and d2 == dv
    assert bits_equal(o2, ov)


# [invariant] no key, X unchanged: m72_exact still routes by its own rule regardless of any threshold machinery
def test_exact_mode_is_unchanged():
    cache = shared_cache(N, cap=N)
    _, d = run_block(X(), cache, 4, lens(2650, 4))
    assert d == {"d2_verify": 1}
    cache2 = shared_cache(2040, cap=2040)
    _, d = run_block(X(), cache2, 3, lens(2038, 3))
    assert "per_query:short" in d and "mma" not in d


# [invariant] no key: the runtime report is byte-identical to today's (mode name + route counters, nothing else)
def test_absent_key_report_is_todays(monkeypatch):
    # amended (delivery 3): counters are process-global, so compare against a snapshot taken here, not the whole dict
    before = dict(V().counters())
    run_block(V(), shared_cache(N, cap=N), 3, lens(2650, 3))
    body = health_body(
        monkeypatch, SimpleNamespace(tq4_attention=V(), mtp_verify_policy=None)
    )
    section = (
        body["tq4_attention"]
        if "tq4_attention" in body
        else _find(body, "tq4_attention")
    )
    assert set(section) == {"mode", "route_counts"}, section
    assert section["mode"] == "m72_v1"
    rc = section["route_counts"]
    grown = {k for k, v in rc.items() if v != before.get(k, 0)}
    assert grown == {"mma"} and rc["mma"] == before.get("mma", 0) + 1, (grown, rc)


# [invariant] no key: a battery of calls creates no counter name beyond today's
def test_absent_key_creates_no_new_counter_names():
    cache = shared_cache(N, cap=N)
    before = set(mode_module().Tq4Mode("m72_v1").counters())
    for k in (2, 3, 5, 6):
        run_block(V(), cache, k, lens(2650, k))
    run_block(V(), cache, 3, [2650, 2652, 2653])
    new = set(mode_module().Tq4Mode("m72_v1").counters()) - before
    assert new <= TODAY | {n for n in new if n.startswith("fallback:")}, new


# ================================================================== Design 1: paths the gate leaves mode-independent
def all_modes(gated):
    return {"V": V(), "X": X(), "G_below": gated(GATE), "G_above": gated(1)}


# [invariant] k > 5: the per-query loop in every mode, below and above T, identical counters and bits
@pytest.mark.parametrize("first", (2100, GATE - 2, GATE + 50))
def test_k_gt_5_is_mode_independent(gated, first):
    cache = shared_cache(N, cap=N)
    results = {
        n: run_block(m, cache, 6, lens(first, 6)) for n, m in all_modes(gated).items()
    }
    ref_out, ref_d = results["V"]
    assert (
        "per_query:k_gt_5" in ref_d and "mma" not in ref_d and "d2_verify" not in ref_d
    )
    for name, (out, d) in results.items():
        assert d == ref_d, (name, d, ref_d)
        assert bits_equal(out, ref_out), name


# [invariant] gapped blocks: per_query:gapped in every mode
@pytest.mark.parametrize(
    "lengths",
    (
        [2100, 2102, 2103],
        [GATE - 3, GATE - 1, GATE + 1],
        [GATE + 5, GATE + 7, GATE + 8],
    ),
)
def test_gapped_blocks_are_mode_independent(gated, lengths):
    cache = shared_cache(N, cap=N)
    results = {n: run_block(m, cache, 3, lengths) for n, m in all_modes(gated).items()}
    ref_out, ref_d = results["V"]
    assert (
        "per_query:gapped" in ref_d and "mma" not in ref_d and "d2_verify" not in ref_d
    )
    for name, (out, d) in results.items():
        assert d == ref_d, (name, d, ref_d)
        assert bits_equal(out, ref_out), name


# [invariant] batch caches: fallback:batch_cache, no route counter, None, in every mode (through Tq4Mode.verify)
def test_batch_cache_is_mode_independent(gated):
    stub = object.__new__(tq.BatchTurboQuantKVCache)
    q = queries_for(3, 5)
    for name, mode in all_modes(gated).items():
        with counted() as c:
            out = mode.verify(q, None, None, cache=stub, scale=SCALE, mask="causal")
        assert out is None and c.delta == {"fallback:batch_cache": 1}, (name, c.delta)


# [invariant] the native last layer: native:verify, None (joint_v1 runs), in every mode, below and above T
def test_native_layer_is_mode_independent(gated):
    from mlx_vlm.models import cache as kv

    native = kv.KVCache()
    q = queries_for(3, 5)
    for name, mode in all_modes(gated).items():
        with counted() as c:
            out = mode.verify(q, None, None, cache=native, scale=SCALE, mask="causal")
        assert out is None and c.delta == {"native:verify": 1}, (name, c.delta)


# [invariant] prefill chunks and plain decode (``attend``) are mode-independent: the gate never reaches them
@pytest.mark.parametrize("L", (1, 3, 37))
@pytest.mark.parametrize("T_eff", (2200, GATE + 20))
def test_attend_is_mode_independent(gated, L, T_eff):
    cache = shared_cache(N, cap=N)
    ks, vs = state_proxies(cache)
    q = queries_for(L, 13)
    res = {}
    for name, mode in all_modes(gated).items():
        with counted() as c:
            out = mode.attend(
                q,
                ks[:, :, :T_eff, :],
                vs[:, :, :T_eff, :],
                cache=cache,
                scale=SCALE,
                mask="causal" if L > 1 else None,
            )
            mx.eval(out)
        res[name] = (out, c.delta)
    ref_out, ref_d = res["V"]
    assert not {"d2_verify", "per_query:short"} & set(ref_d)
    for name, (out, d) in res.items():
        assert d == ref_d, (name, d, ref_d)
        assert bits_equal(out, ref_out), name


# ================================================================== I6: no shared mutable scratch between the kernels
# [new] V block, then a straddle block: the straddle block (X) equals the one computed on a pristine twin
@pytest.mark.parametrize("k", (3, 5))
def test_straddle_block_after_a_v_block_equals_a_clean_x_block(gated, k):
    clean = tq4_cache(N, cap=N, seed=1)
    ref, _ = run_block(X(), clean, k, lens(GATE - 2, k), seed=21)
    cache = tq4_cache(N, cap=N, seed=1)
    g = gated(GATE)
    run_block(
        g, cache, k, lens(GATE + 30, k), seed=22
    )  # a V block first (dirties any V scratch)
    run_block(g, cache, 5, lens(GATE + 90, 5), seed=23)
    got, d = run_block(g, cache, k, lens(GATE - 2, k), seed=21)
    assert d == {"d2_verify": 1}, d
    assert bits_equal(got, ref)


# [new] and the reverse: an X block first, then a V block equals V on a pristine twin
@pytest.mark.parametrize("k", (3, 5))
def test_v_block_after_an_x_block_equals_a_clean_v_block(gated, k):
    clean = tq4_cache(N, cap=N, seed=1)
    ref, _ = run_block(V(), clean, k, lens(GATE + 5, k), seed=31)
    cache = tq4_cache(N, cap=N, seed=1)
    g = gated(GATE)
    run_block(g, cache, 5, lens(GATE - 40, 5), seed=32)
    got, d = run_block(g, cache, k, lens(GATE + 5, k), seed=31)
    assert d == {"mma": 1}, d
    assert bits_equal(got, ref)


# [new] after a partial-accept rollback (cache.trim), a straddle block reads the rolled-back state: X's bits, X's route
def test_straddle_block_after_cache_rollback(gated):
    k = 5
    clean = tq4_cache(N, cap=N, seed=1)
    ref, _ = run_block(X(), clean, k, lens(GATE - 2, k), seed=41)
    cache = tq4_cache(N, cap=N, seed=1)
    g = gated(GATE)
    run_block(
        g, cache, k, lens(N - k + 1, k), seed=42
    )  # a V block at the end of the state
    cache.trim(3)  # partial accept: 3 of the 5 rows rolled back
    assert cache.offset == N - 3
    got, d = run_block(g, cache, k, lens(GATE - 2, k), seed=41)
    assert d == {"d2_verify": 1}, d
    assert bits_equal(got, ref)


# ---------------------------------------------------------------- model-level partial accept (real verify transactions)
def build_model(T, hook, cap=4096):
    lm = tiny_model(layers=4)
    cache = model_cache(lm, "tq4", cap)
    from test_tq4_m72_support import prefill

    prefill(lm, cache, T, chunk=512)
    ap.apply_to_model(lm, ap.FusedV1Policy())
    mv.apply_to_model(lm, mv.JointV1Policy())
    if hook is not None:
        mode_module().apply_to_model(lm, hook)
    return SimpleNamespace(lm=lm, cache=cache)


def verify_partial(m, n, accept, seed):
    ids = mx.array([[(seed + 3 * i) % 64 for i in range(n)]], dtype=mx.int32)
    out = m.lm(ids, cache=m.cache, speculative_verify=True)
    mx.eval(out.logits)
    out.gdn_states.commit(accept)
    for c in m.cache:
        if (
            hasattr(c, "trim")
            and hasattr(c, "offset")
            and not isinstance(c, list)
            and hasattr(c, "keys")
        ):
            c.trim(n - accept)
    return out.logits


# [new] I6 served shape: two partial-accept blocks straddling T on a model, then a block above T. Below T the gated model
# equals the X model bit for bit; the block at or above T equals V on the same state (X model with V hook swapped in)
def test_partial_accept_sequence_across_the_threshold_on_a_model(gated):
    # amended (delivery 3): the offsets are read from the cache, not assumed (the earlier arithmetic never reached T); the oracle
    # for each block is a twin on the same state stamped with the single policy the gate must pick for that block's lengths[0]
    g = build_model(GATE - 8, gated(GATE))
    x = build_model(GATE - 8, X())
    blocks = [
        (5, 2, 3),
        (5, 4, 4),
        (5, 3, 5),
        (5, 3, 6),
        (5, 2, 7),
        (5, 4, 8),
        (3, 3, 9),
        (4, 1, 10),
        (5, 5, 11),
    ]
    firsts, v_blocks = [], 0
    for n, accept, seed in blocks:
        first = (
            g.cache[1].offset + 1
        )  # lengths[0] of this block (the reused prefix included)
        firsts.append(first)
        mode_module().apply_to_model(x.lm, X() if first < GATE else V())
        with counted() as cg:
            lg = verify_partial(g, n, accept, seed)
        lx = verify_partial(x, n, accept, seed)
        want = "d2_verify" if first < GATE else "mma"
        assert (
            cg.delta.get(want, 0) > 0
            and ("mma" if first < GATE else "d2_verify") not in cg.delta
        ), (first, cg.delta)
        v_blocks += first >= GATE
        assert bits_equal(lg, lx), (first, n, accept)
    assert (
        min(firsts) < GATE <= max(firsts) and v_blocks > 0
    ), firsts  # the V stage was exercised


# ================================================================== Design 2 / 3 at the worker: refusals, environment, report
VALID_ENV = {
    "MLX_VLM_ATTENTION_POLICY": "fused_v1",
    "MLX_VLM_MTP_VERIFY_SCAN": "joint_v1",
    ENV_MODE: "m72_v1",
}


def startup(monkeypatch, kv_bits=4):
    """The worker's real startup path (amended, delivery 3): ``ResponseGenerator._initialize_model`` on the synthetic model with the
    environment as set. Returns the exception it raised (None if it went through). The specification requires a refusal before the
    first request, not a location, so every refusal below is asserted here, wherever the implementation makes it.
    """
    lm = tiny_model(layers=4)
    model = SimpleNamespace(language_model=lm, config=lm.config)
    monkeypatch.setattr(
        generation_module,
        "load_model_resources",
        lambda *a, **k: (model, SimpleNamespace(), lm.config),
    )
    fake = SimpleNamespace(
        model_path="x", adapter_path=None, draft_kind_override=None, draft_model_path=None, apc_manager=None,
        kv_bits=kv_bits, kv_quant_scheme="turboquant",
    )  # fmt: skip
    try:
        generation_module.ResponseGenerator._initialize_model(fake)
    except (
        BaseException
    ) as exc:  # noqa: BLE001 - a later stage needs a real processor / drafter (not under test)
        return exc
    return None


def refused(exc):
    """A refusal by the TQ4 attention module's startup check (its own error type), or a parse-time exit; a later unrelated failure
    of the synthetic setup (no processor, no drafter) is not a refusal."""
    return isinstance(exc, (mode_module().Tq4AttentionError, SystemExit))


def worker_env(monkeypatch, env, draft_kind="mtp"):
    for k, v in {**VALID_ENV, "MLX_VLM_DRAFT_KIND": draft_kind, **env}.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)


def started(monkeypatch, env, draft_kind="mtp", kv_bits=4):
    worker_env(monkeypatch, env, draft_kind)
    return startup(monkeypatch, kv_bits)


# [new] the valid configuration is not refused (control for every refusal below: a refusal must be the key's, not the setup's)
def test_worker_accepts_a_valid_threshold(monkeypatch):
    assert not refused(started(monkeypatch, {ENV_T: "65536"}))


BAD_VALUES = [
    "true",
    "True",
    "false",
    "1.5",
    "65536.0",
    "6.5e4",
    "abc",
    "-5",
    "-65536",
    " ",
]


# [new] I5 worker: bool / float / string / negative values are refused at startup
@pytest.mark.parametrize("value", BAD_VALUES)
def test_worker_refuses_a_malformed_threshold(monkeypatch, value):
    assert not refused(started(monkeypatch, {ENV_T: "65536"}))
    assert refused(started(monkeypatch, {ENV_T: value}))


# [new] I5 worker: the key with m72_exact, with the mode absent, with MTP off, with the A/B instrument
@pytest.mark.parametrize(
    "env,draft_kind",
    [
        ({ENV_MODE: "m72_exact"}, "mtp"),
        ({ENV_MODE: "off"}, "mtp"),
        ({ENV_MODE: None}, "mtp"),
        ({}, None),
        ({}, ""),
        ({"MLX_VLM_MTP_VERIFY_AB": "1"}, "mtp"),
    ],
    ids=[
        "m72_exact",
        "mode-off",
        "mode-unset",
        "mtp-off-None",
        "mtp-off-empty",
        "mtp_verify_ab",
    ],
)
def test_worker_refuses_a_meaningless_combination(monkeypatch, env, draft_kind):
    assert not refused(started(monkeypatch, {ENV_T: "65536"}))
    mtp_off = draft_kind in (None, "")
    exc = started(
        monkeypatch,
        {
            ENV_T: "65536",
            **env,
            **({"MLX_VLM_MTP_VERIFY_SCAN": "per_query"} if mtp_off else {}),
        },
        draft_kind=draft_kind,
    )
    assert refused(exc), exc


# ---------------------------------------------------------------- CLI
@pytest.fixture
def cli_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        cli_module.uvicorn, "run", lambda *a, **k: seen.setdefault("ran", True)
    )
    monkeypatch.setattr(cli_module, "_apply_mlx_memory_limits", lambda *a, **k: None)
    monkeypatch.setattr(cli_module, "_configure_session_manager", lambda **k: None)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["mlx_vlm.server", *argv])
        seen.clear()
        before = dict(os.environ)
        try:
            cli_module.main()
        finally:
            # Fork: the CLI writes the worker's settings into os.environ; hand each write to monkeypatch so
            # teardown undoes it in order (a direct write would outlive the test and leak into later ones).
            for key in set(before) | set(os.environ):
                if before.get(key) != os.environ.get(key):
                    value = os.environ.get(key)
                    if key in before:
                        os.environ[key] = before[key]
                    else:
                        os.environ.pop(key, None)
                    if value is None:
                        monkeypatch.delenv(key, raising=False)
                    else:
                        monkeypatch.setenv(key, value)
        assert seen.get("ran")

    return run


BASE = [
    "--tq4-attention", "m72_v1", "--kv-bits", "4", "--kv-quant-scheme", "turboquant", "--attention-policy", "fused_v1",
    "--mtp-verify-scan", "joint_v1", "--draft-kind", "mtp", "--max-kv-size", "262144",
]  # fmt: skip


# [new] the flag reaches the worker environment verbatim
def test_cli_flag_reaches_the_environment(cli_run):
    cli_run(*BASE, FLAG, "65536")
    assert os.environ[ENV_T] == "65536"


# [new] Design 2: the environment variable is ALWAYS written, so a stale export cannot gate a worker whose key is absent
def test_cli_always_writes_the_variable_so_a_stale_export_cannot_gate(
    cli_run, monkeypatch
):
    cli_run(*BASE, FLAG, "65536")  # the flag exists
    monkeypatch.setenv(ENV_T, "4096")  # a stale export from the shell
    cli_run(*BASE)
    assert (
        ENV_T in os.environ
    ), "the CLI must write the variable (a neutral value) when the key is absent"
    assert os.environ[ENV_T] != "4096"
    # and the neutral value yields today's V: the worker's load path resolves with no threshold in force
    assert (
        generation_module._resolve_tq4_mode_from_env(
            kv_bits=4, kv_quant_scheme="turboquant", draft_kind="mtp"
        )
        == "m72_v1"
    )


# [new] the same with the mode itself absent (no --tq4-attention at all): the variable is still overwritten
def test_cli_overwrites_a_stale_variable_with_everything_absent(cli_run, monkeypatch):
    cli_run(*BASE, FLAG, "65536")
    monkeypatch.setenv(ENV_T, "4096")
    cli_run()
    assert os.environ.get(ENV_T) != "4096" and ENV_T in os.environ


# [new] I5 CLI: malformed values
@pytest.mark.parametrize(
    "value", ["true", "false", "1.5", "65536.0", "abc", "-5", "-65536"]
)
def test_cli_refuses_a_malformed_threshold(cli_run, monkeypatch, value):
    # amended (delivery 3): CLI parse, then the worker's real startup on the environment the CLI wrote (the refusal may be at either)
    assert not refused(serve(cli_run, monkeypatch, *BASE, FLAG, "65536"))
    assert refused(serve(cli_run, monkeypatch, *BASE, FLAG, value))


def serve(cli_run, monkeypatch, *argv, kv_bits=4):
    """CLI parse then worker startup; the first refusal (a parse-time exit or the startup check) is returned."""
    try:
        cli_run(*argv)
    except SystemExit as exc:
        return exc
    return startup(monkeypatch, kv_bits)


def _drop(argv, *pairs):
    out, i = [], 0
    while i < len(argv):
        if any(tuple(argv[i : i + 2]) == p for p in pairs):
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


# [new] I5 CLI: meaningless combinations
@pytest.mark.parametrize(
    "mutate",
    [
        lambda a: [("m72_exact" if x == "m72_v1" else x) for x in a],  # with m72_exact
        lambda a: _drop(
            a,
            ("--tq4-attention", "m72_v1"),
            ("--kv-bits", "4"),
            ("--kv-quant-scheme", "turboquant"),
        ),  # tq4 absent
        lambda a: _drop(
            a, ("--draft-kind", "mtp"), ("--mtp-verify-scan", "joint_v1")
        ),  # MTP off
        lambda a: a + ["--mtp-verify-ab"],  # the A/B instrument
        lambda a: [
            ("65536" if x == "262144" else x) for x in a
        ],  # T >= max_kv_cache_size (65536 >= 65536)
        lambda a: [
            ("32768" if x == "262144" else x) for x in a
        ],  # T > max_kv_cache_size
    ],
    ids=[
        "m72_exact",
        "tq4-absent",
        "mtp-off",
        "mtp_verify_ab",
        "T==max_kv",
        "T>max_kv",
    ],
)
def test_cli_refuses_a_meaningless_combination(cli_run, monkeypatch, mutate):
    assert not refused(serve(cli_run, monkeypatch, *BASE, FLAG, "65536"))
    argv = mutate(list(BASE))
    kv_bits = 4 if "--kv-bits" in argv else 0
    assert refused(serve(cli_run, monkeypatch, *argv, FLAG, "65536", kv_bits=kv_bits))


# [new] T just below max_kv_cache_size is accepted (the refusal is exactly T >= max)
def test_cli_accepts_a_threshold_just_below_the_cache_size(cli_run, monkeypatch):
    assert not refused(serve(cli_run, monkeypatch, *BASE, FLAG, str(262144 - 1)))


# ---------------------------------------------------------------- Design 3: the runtime report
def health_body(monkeypatch, generator):
    from fastapi.testclient import TestClient

    import mlx_vlm.server as server
    from mlx_vlm.server.runtime import runtime

    monkeypatch.setattr(runtime, "response_generator", generator, raising=False)
    r = TestClient(server.app).get("/health")
    assert r.status_code == 200, r.text
    return r.json()


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            hit = _find(v, key)
            if hit is not None:
                return hit
    return None


# [new] the report carries T (as a value; the key name is the implementer's), so run manifests tell V_T from V
def test_report_carries_the_threshold(monkeypatch, gated):
    body = health_body(
        monkeypatch, SimpleNamespace(tq4_attention=gated(65536), mtp_verify_policy=None)
    )
    section = _find(body, "tq4_attention")
    assert section is not None and section.get("mode") == "m72_v1"
    values = [v for k, v in section.items() if k not in ("mode", "route_counts")]
    assert 65536 in values or "65536" in values, section


# [new] the report distinguishes two thresholds, and the counters in it show the served routes
def test_report_counters_show_the_served_routes(monkeypatch, gated):
    cache = shared_cache(N, cap=N)
    g = gated(GATE)
    run_block(g, cache, 3, lens(GATE - 5, 3))
    run_block(g, cache, 3, lens(GATE + 5, 3))
    body = health_body(
        monkeypatch, SimpleNamespace(tq4_attention=g, mtp_verify_policy=None)
    )
    counts = _find(body, "tq4_attention")["route_counts"]
    assert counts.get("d2_verify", 0) >= 1 and counts.get("mma", 0) >= 1, counts
    other = health_body(
        monkeypatch,
        SimpleNamespace(tq4_attention=gated(GATE + 1), mtp_verify_policy=None),
    )
    a, b = _find(body, "tq4_attention"), _find(other, "tq4_attention")
    assert {k: v for k, v in a.items() if k != "route_counts"} != {
        k: v for k, v in b.items() if k != "route_counts"
    }
