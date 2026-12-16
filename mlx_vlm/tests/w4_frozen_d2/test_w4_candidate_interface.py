"""M86 W4 delivery 2: tests against the interface the candidate exposes (``Tq4Mode(name, exact_verify_below=T)``, ``Tq4Trace``,
``Tq4Mode.trace``, ``--tq4-exact-verify-below`` / ``MLX_VLM_TQ4_EXACT_VERIFY_BELOW``, the worker's load-time validation functions,
the ``gate:exact`` / ``gate:v1`` counters, ``/health`` ``tq4_attention.exact_verify_below``) and the designer's clarifications
(``.w4-material/candidate/clarifications.md``). Delivery-1 tests compare counter dicts exactly and so reject the new ``gate:*``
counters (allowed by Design 3); the per-block identity and route checks are repeated here with ``gate:*`` filtered out.

Baseline reasoning (the baseline has none of: the keyword, ``Tq4Trace``, the flag, the load validators): every test that
constructs a gated mode or imports ``Tq4Trace`` fails on the baseline with TypeError / ImportError; the tests marked
[invariant-baseline] pass on the baseline too. Classes: [new] new behaviour, [fix] a failure the specification fixes,
[invariant] an invariant of today's code.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import importlib  # noqa: E402

from test_tq4_m72_support import (  # noqa: E402
    SCALE,
    bits_equal,
    counted,
    mode_module,
    model_cache,
    mx,
    needs_metal,
    prefill,
    queries_for,
    shared_cache,
    state_proxies,
    tiny_model,
    tq,
    tq4_cache,
)

from mlx_vlm import apc as _apc  # noqa: E402
from mlx_vlm import attention_policy as ap  # noqa: E402
from mlx_vlm import mtp_verify_scan as mv  # noqa: E402

app_module = importlib.import_module(
    "mlx_vlm.server.app"
)  # (``mlx_vlm.server.app`` the attribute is the FastAPI object)
from mlx_vlm.server import cli as cli_module  # noqa: E402
from mlx_vlm.server import generation as gen  # noqa: E402

pytestmark = needs_metal

ENV_T = "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"
ENV_MODE = "MLX_VLM_TQ4_ATTENTION"
GATE, N = 2600, 2700


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        ENV_T,
        ENV_MODE,
        "MLX_VLM_MTP_VERIFY_AB",
        "MLX_VLM_ATTENTION_POLICY",
        "MLX_VLM_MTP_VERIFY_SCAN",
    ):
        monkeypatch.delenv(name, raising=False)


def Tq4Mode(name, T=None, trace=False):
    ta = mode_module()
    mode = ta.Tq4Mode(name) if T is None else ta.Tq4Mode(name, exact_verify_below=T)
    if trace:
        mode.trace = ta.Tq4Trace()
    return mode


def lens(first, k):
    return [first + i for i in range(k)]


def ungated(delta):
    return {k: v for k, v in delta.items() if not k.startswith("gate:")}


def run_block(mode, cache, k, lengths, seed=7):
    q = queries_for(k, seed)
    ks, vs = state_proxies(cache)
    with counted() as c:
        out = mode.verify_block(cache, q, ks, vs, SCALE, lengths)
        mx.eval(out)
    return out, c.delta


# ================================================================== I1 / I2 / I3 by the trace
# [new] I1: below T the trace shows X's route (policy m72_exact, d2_verify), first = lengths[0]; the bits are X's
@pytest.mark.parametrize("k", (2, 3, 4, 5))
@pytest.mark.parametrize("first", (2100, 2400, GATE - 1))
def test_trace_below_threshold_is_x(k, first):
    cache = shared_cache(N, cap=N)
    g = Tq4Mode("m72_v1", GATE, trace=True)
    og, dg = run_block(g, cache, k, lens(first, k))
    ox, dx = run_block(Tq4Mode("m72_exact"), cache, k, lens(first, k))
    assert g.trace.records == [
        dict(first=first, layer=0, policy="m72_exact", route="d2_verify")
    ], g.trace.records
    assert (
        ungated(dg) == dx == {"d2_verify": 1}
        and dg.get("gate:exact") == 1
        and "gate:v1" not in dg
    )
    assert bits_equal(og, ox)


# [new] I2: at or above T the trace shows V's route (policy m72_v1, mma); bits are V's
@pytest.mark.parametrize("k", (2, 3, 4, 5))
@pytest.mark.parametrize("first", (GATE, GATE + 1, N - 5))
def test_trace_at_or_above_threshold_is_v(k, first):
    cache = shared_cache(N, cap=N)
    g = Tq4Mode("m72_v1", GATE, trace=True)
    og, dg = run_block(g, cache, k, lens(first, k))
    ov, dv = run_block(Tq4Mode("m72_v1"), cache, k, lens(first, k))
    assert g.trace.records == [
        dict(first=first, layer=0, policy="m72_v1", route="mma")
    ], g.trace.records
    assert (
        ungated(dg) == dv == {"mma": 1}
        and dg.get("gate:v1") == 1
        and "gate:exact" not in dg
    )
    assert bits_equal(og, ov)


# [new] I3: the boundary vectors through verify_lengths: the trace's first / policy flip exactly at lengths[0] == T
@pytest.mark.parametrize("k", (2, 3, 4, 5))
def test_trace_boundary_vectors(k):
    cache = shared_cache(N, cap=N)
    q = queries_for(k, 9)
    g = Tq4Mode("m72_v1", GATE, trace=True)
    expect = {
        GATE - k: "m72_exact",
        GATE - 1: "m72_exact",
        GATE: "m72_v1",
        GATE + 1: "m72_v1",
    }
    for first, policy in expect.items():
        mx.eval(g.verify_lengths(cache, q, SCALE, lens(first, k)))
    got = [(r["first"], r["policy"]) for r in g.trace.records]
    assert got == list(expect.items()), got


# [new] I3 literal vectors: [T-1, T, T+1] -> X, [T, T+1, T+2] -> V
def test_trace_spec_vectors():
    cache = shared_cache(N, cap=N)
    q = queries_for(3, 9)
    g = Tq4Mode("m72_v1", GATE, trace=True)
    mx.eval(g.verify_lengths(cache, q, SCALE, [GATE - 1, GATE, GATE + 1]))
    mx.eval(g.verify_lengths(cache, q, SCALE, [GATE, GATE + 1, GATE + 2]))
    assert [(r["first"], r["policy"], r["route"]) for r in g.trace.records] == [
        (GATE - 1, "m72_exact", "d2_verify"),
        (GATE, "m72_v1", "mma"),
    ]


# [new] I3 short-block branch: below T with lengths[0] <= 2048 the trace shows X's per_query:short; bits and the ungated counters are X's
@pytest.mark.parametrize("k", (2, 3, 5))
def test_trace_short_block_is_xs_loop(k):
    cache = shared_cache(2040, cap=2040)
    first = 2040 - k + 1
    g = Tq4Mode("m72_v1", GATE, trace=True)
    og, dg = run_block(g, cache, k, lens(first, k))
    ox, dx = run_block(Tq4Mode("m72_exact"), cache, k, lens(first, k))
    assert g.trace.records == [
        dict(first=first, layer=0, policy="m72_exact", route="per_query:short")
    ]
    assert ungated(dg) == dx and "mma" not in dg
    assert bits_equal(og, ox)


# [new] a threshold at or below 2048: at or above T even short blocks are V's (mma), below T X's short loop
def test_trace_threshold_below_the_short_limit():
    g = Tq4Mode("m72_v1", 1500, trace=True)
    c1, c2 = shared_cache(2040, cap=2040), shared_cache(1600, cap=1600)
    ov, _ = run_block(Tq4Mode("m72_v1"), c1, 3, lens(2038, 3))
    og, _ = run_block(g, c1, 3, lens(2038, 3))
    ox, _ = run_block(Tq4Mode("m72_exact"), c2, 3, lens(1499, 3))
    og2, _ = run_block(g, c2, 3, lens(1499, 3))
    assert [(r["policy"], r["route"]) for r in g.trace.records] == [
        ("m72_v1", "mma"),
        ("m72_exact", "per_query:short"),
    ]
    assert bits_equal(og, ov) and bits_equal(og2, ox)


# [new] the production length derivation (Tq4Mode.verify) feeds the trace the derived first length
@pytest.mark.parametrize("k", (2, 3, 4, 5))
@pytest.mark.parametrize("first,policy", [(GATE - 1, "m72_exact"), (GATE, "m72_v1")])
def test_trace_production_derivation(k, first, policy):
    cache = shared_cache(N, cap=N)
    T_eff = first + k - 1
    ks, vs = state_proxies(cache)
    g = Tq4Mode("m72_v1", GATE, trace=True)
    mx.eval(
        g.verify(
            queries_for(k, 11),
            ks[:, :, :T_eff, :],
            vs[:, :, :T_eff, :],
            cache=cache,
            scale=SCALE,
            mask="causal",
        )
    )
    assert [(r["first"], r["policy"]) for r in g.trace.records] == [(first, policy)]


# [new] the trace is test-only and off by default: no records, no attribute on the shipped path, absent key unaffected
def test_trace_is_off_by_default():
    ta = mode_module()
    assert ta.Tq4Mode.trace is None
    for mode in (Tq4Mode("m72_v1"), Tq4Mode("m72_exact"), Tq4Mode("m72_v1", GATE)):
        assert mode.trace is None
        run_block(mode, shared_cache(N, cap=N), 3, lens(2650, 3))
        assert mode.trace is None


# [new] paths the gate leaves mode-independent: trace shows policy None, the same route in every mode, and no gate:* counter
@pytest.mark.parametrize("first", (2100, GATE - 2, GATE + 50))
def test_trace_mode_independent_paths(first):
    cache = shared_cache(N, cap=N)
    g = Tq4Mode("m72_v1", GATE, trace=True)
    _, d = run_block(g, cache, 6, lens(first, 6))  # k > 5
    assert not any(k.startswith("gate:") for k in d), d
    _, d = run_block(g, cache, 3, [first, first + 2, first + 3])  # gapped
    assert not any(k.startswith("gate:") for k in d), d
    stub = object.__new__(tq.BatchTurboQuantKVCache)
    with counted() as c:
        assert (
            g.verify(
                queries_for(3, 5), None, None, cache=stub, scale=SCALE, mask="causal"
            )
            is None
        )
    assert not any(k.startswith("gate:") for k in c.delta), c.delta
    from mlx_vlm.models import cache as kv

    with counted() as c:
        assert (
            g.verify(
                queries_for(3, 5),
                None,
                None,
                cache=kv.KVCache(),
                scale=SCALE,
                mask="causal",
            )
            is None
        )
    assert not any(k.startswith("gate:") for k in c.delta), c.delta
    got = [(r["policy"], r["route"]) for r in g.trace.records]
    assert got == [
        (None, "per_query:k_gt_5"),
        (None, "per_query:gapped"),
        (None, "fallback:batch_cache"),
        (None, "native:verify"),
    ], got


# ---------------------------------------------------------------- the full model, every layer and block (I1/I2 "every layer")
def build_model(T, hook, cap=4096):
    lm = tiny_model(layers=4)
    cache = model_cache(lm, "tq4", cap)
    prefill(lm, cache, T, chunk=512)
    ap.apply_to_model(lm, ap.FusedV1Policy())
    mv.apply_to_model(lm, mv.JointV1Policy())
    mode_module().apply_to_model(lm, hook)
    return SimpleNamespace(lm=lm, cache=cache)


def verify_partial(m, n, accept, seed):
    ids = mx.array([[(seed + 3 * i) % 64 for i in range(n)]], dtype=mx.int32)
    out = m.lm(ids, cache=m.cache, speculative_verify=True)
    mx.eval(out.logits)
    out.gdn_states.commit(accept)
    for c in m.cache:
        if hasattr(c, "trim") and hasattr(c, "keys") and not isinstance(c, list):
            c.trim(n - accept)
    return out.logits


# [new] I1/I2 on a model: every block records every attention layer (TQ4 layer 1 with the policy, native layer 3 mode-independent);
# below T the gated model equals the X model bitwise, at or above T the V model on the same state
def test_model_trace_every_layer_and_block():
    start = GATE - 8
    g_hook = Tq4Mode("m72_v1", GATE, trace=True)
    g = build_model(start, g_hook)
    g_hook.trace = mode_module().Tq4Trace(caches=g.cache)
    x = build_model(start, Tq4Mode("m72_exact"))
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
    firsts = []
    for n, accept, seed in blocks:
        first = (
            g.cache[1].offset + 1
        )  # lengths[0] of this block: the first query's key length (prefix included)
        firsts.append(first)
        # the oracle: the same state under the single policy the gate must pick for this block
        mode_module().apply_to_model(
            x.lm, Tq4Mode("m72_exact" if first < GATE else "m72_v1")
        )
        assert bits_equal(
            verify_partial(g, n, accept, seed), verify_partial(x, n, accept, seed)
        ), (first, n, accept)
    assert min(firsts) < GATE <= max(firsts), firsts  # the sequence crossed T
    recs = g_hook.trace.records
    assert len(recs) == 2 * len(blocks), recs
    for i, first in enumerate(firsts):
        tq_rec, native_rec = recs[2 * i], recs[2 * i + 1]
        expect = ("m72_exact", "d2_verify") if first < GATE else ("m72_v1", "mma")
        assert (
            tq_rec["layer"],
            tq_rec["first"],
            tq_rec["policy"],
            tq_rec["route"],
        ) == (1, first, *expect)
        assert (native_rec["layer"], native_rec["policy"], native_rec["route"]) == (
            3,
            None,
            "native:verify",
        )


# ================================================================== I6 (the delivery-1 versions with gate:* tolerated)
# [new] straddle block after V blocks, after the opposite order, and after a cache rollback equal clean single-route results
@pytest.mark.parametrize("k", (3, 5))
def test_interleaved_kernels_share_no_scratch(k):
    cache = tq4_cache(N, cap=N, seed=1)
    g = Tq4Mode("m72_v1", GATE)
    clean = tq4_cache(N, cap=N, seed=1)
    ref_x, _ = run_block(Tq4Mode("m72_exact"), clean, k, lens(GATE - 2, k), seed=21)
    ref_v, _ = run_block(Tq4Mode("m72_v1"), clean, k, lens(GATE + 5, k), seed=31)
    run_block(g, cache, 5, lens(GATE + 90, 5), seed=23)  # V first
    got_x, d = run_block(g, cache, k, lens(GATE - 2, k), seed=21)
    assert ungated(d) == {"d2_verify": 1} and bits_equal(got_x, ref_x)
    got_v, d = run_block(g, cache, k, lens(GATE + 5, k), seed=31)  # X then V
    assert ungated(d) == {"mma": 1} and bits_equal(got_v, ref_v)


# [new] after trim (partial accept) a straddle block reads the rolled-back state with X's bits and route
def test_straddle_block_after_cache_rollback():
    k = 5
    ref, _ = run_block(
        Tq4Mode("m72_exact"), tq4_cache(N, cap=N, seed=1), k, lens(GATE - 2, k), seed=41
    )
    cache = tq4_cache(N, cap=N, seed=1)
    g = Tq4Mode("m72_v1", GATE, trace=True)
    run_block(g, cache, k, lens(N - k + 1, k), seed=42)
    cache.trim(3)
    got, d = run_block(g, cache, k, lens(GATE - 2, k), seed=41)
    assert ungated(d) == {"d2_verify": 1} and bits_equal(got, ref)
    assert [(r["first"], r["policy"]) for r in g.trace.records] == [
        (N - k + 1, "m72_v1"),
        (GATE - 2, "m72_exact"),
    ]


# ================================================================== Design 2: refusals, with the candidate's validation points
def mode_and_gate(monkeypatch, env, draft_kind="mtp", max_kv=262144):
    base = {
        "MLX_VLM_ATTENTION_POLICY": "fused_v1",
        "MLX_VLM_MTP_VERIFY_SCAN": "joint_v1",
        ENV_MODE: "m72_v1",
    }
    for k, v in {**base, **env}.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    monkeypatch.setattr(gen, "get_configured_context_limit", lambda: max_kv)
    mode = gen._resolve_tq4_mode_from_env(
        kv_bits=4, kv_quant_scheme="turboquant", draft_kind=draft_kind
    )
    return gen._resolve_tq4_exact_verify_below_from_env(mode, draft_kind=draft_kind)


# [new] the adoption value resolves to an int; the neutral spellings ("" per the clarification, "off" the CLI's) and unset resolve to None
@pytest.mark.parametrize(
    "value,expect",
    [
        ("65536", 65536),
        ("1", 1),
        ("262143", 262143),
        ("", None),
        ("off", None),
        (None, None),
    ],
)
def test_worker_resolves_values(monkeypatch, value, expect):
    assert mode_and_gate(monkeypatch, {ENV_T: value}) == expect


# [new] I5 worker: malformed values, including "0" (non-positive, refused everywhere per the clarification)
@pytest.mark.parametrize(
    "value",
    [
        "true",
        "True",
        "false",
        "1.5",
        "65536.0",
        "6.5e4",
        "abc",
        "0",
        "-5",
        "-65536",
        " ",
        " 1",
        "1 ",
        "+5",
        "0x10",
        "٣",
        "1_000",
    ],
)
def test_worker_refuses_malformed(monkeypatch, value):
    assert mode_and_gate(monkeypatch, {ENV_T: "65536"}) == 65536
    with pytest.raises(Exception):
        mode_and_gate(monkeypatch, {ENV_T: value})


# [new] I5 worker: meaningless combinations
@pytest.mark.parametrize(
    "env,draft_kind",
    [
        ({ENV_MODE: "m72_exact"}, "mtp"),
        ({ENV_MODE: "off"}, "mtp"),
        ({ENV_MODE: None}, "mtp"),
        ({"MLX_VLM_MTP_VERIFY_SCAN": "per_query"}, None),
        ({"MLX_VLM_MTP_VERIFY_SCAN": "per_query"}, ""),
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
def test_worker_refuses_combinations(monkeypatch, env, draft_kind):
    assert mode_and_gate(monkeypatch, {ENV_T: "65536"}) == 65536
    with pytest.raises(Exception):
        mode_and_gate(monkeypatch, {ENV_T: "65536", **env}, draft_kind=draft_kind)


# [new] T >= the worker's cache size refused (equal, above); below accepted; no cap known accepted (clarification 4)
@pytest.mark.parametrize(
    "value,max_kv,ok",
    [
        ("65536", 65536, False),
        ("65537", 65536, False),
        ("65535", 65536, True),
        ("999999999", None, True),
        ("65536", 0, True),
    ],
)
def test_worker_t_against_cache_size(monkeypatch, value, max_kv, ok):
    if ok:
        assert mode_and_gate(monkeypatch, {ENV_T: value}, max_kv=max_kv) == int(value)
    else:
        with pytest.raises(Exception):
            mode_and_gate(monkeypatch, {ENV_T: value}, max_kv=max_kv)


# [new] programmatic construction cannot bypass the refusals
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, 65536.0, "abc", "65536.0"])
def test_tq4mode_refuses_bad_thresholds(value):
    Tq4Mode("m72_v1", 65536)
    with pytest.raises(Exception):
        Tq4Mode("m72_v1", value)


def test_tq4mode_refuses_the_gate_on_exact():
    with pytest.raises(Exception):
        Tq4Mode("m72_exact", 65536)


# ---------------------------------------------------------------- CLI: the neutral value (clarification 1: the empty string)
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


BASE = ["--tq4-attention", "m72_v1", "--kv-bits", "4", "--kv-quant-scheme", "turboquant", "--attention-policy", "fused_v1",
        "--mtp-verify-scan", "joint_v1", "--draft-kind", "mtp", "--max-kv-size", "262144"]  # fmt: skip


# [new] the flag reaches the environment
def test_cli_flag_reaches_env(cli_run):
    cli_run(*BASE, "--tq4-exact-verify-below", "65536")
    assert os.environ[ENV_T] == "65536"


# [new] always written; a stale export is overwritten; the neutral value resolves to "no gate" at the worker
def test_cli_stale_export_cannot_gate(cli_run, monkeypatch):
    cli_run(*BASE, "--tq4-exact-verify-below", "65536")
    monkeypatch.setenv(ENV_T, "4096")
    cli_run(*BASE)
    assert os.environ.get(ENV_T) not in (None, "4096")
    assert (
        gen._resolve_tq4_exact_verify_below_from_env("m72_v1", draft_kind="mtp") is None
    )


# [new] amended (delivery 3): the neutral value written when the key is absent is "off" (clarification 1, amended); renamed from
# ``..._is_the_empty_string``
def test_cli_neutral_value_is_off(cli_run, monkeypatch):
    cli_run(*BASE, "--tq4-exact-verify-below", "65536")
    cli_run(*BASE)
    assert os.environ[ENV_T] == "off"


# ================================================================== Design 3: the report
def health_body(monkeypatch, generator):
    from fastapi.testclient import TestClient

    import mlx_vlm.server as server
    from mlx_vlm.server.runtime import runtime

    monkeypatch.setattr(runtime, "response_generator", generator, raising=False)
    r = TestClient(server.app).get("/health")
    assert r.status_code == 200, r.text
    return r.json()


def section(body):
    def find(o):
        if isinstance(o, dict):
            if "tq4_attention" in o:
                return o["tq4_attention"]
            for v in o.values():
                r = find(v)
                if r is not None:
                    return r
        return None

    return find(body)


# [new] the report carries T; absent key: exactly today's two fields; and the two thresholds differ in the report
def test_report_carries_t_and_absent_is_todays(monkeypatch):
    s = section(
        health_body(
            monkeypatch,
            SimpleNamespace(
                tq4_attention=Tq4Mode("m72_v1", 65536), mtp_verify_policy=None
            ),
        )
    )
    assert s["exact_verify_below"] == 65536 and s["mode"] == "m72_v1"
    s2 = section(
        health_body(
            monkeypatch,
            SimpleNamespace(
                tq4_attention=Tq4Mode("m72_v1", 32768), mtp_verify_policy=None
            ),
        )
    )
    assert s2["exact_verify_below"] == 32768
    s0 = section(
        health_body(
            monkeypatch,
            SimpleNamespace(tq4_attention=Tq4Mode("m72_v1"), mtp_verify_policy=None),
        )
    )
    assert set(s0) == {"mode", "route_counts"}


# [new] gate:* counters appear only with the key set (a fresh process-wide check: absent-key blocks add none)
def test_gate_counters_only_with_the_key():
    cache = shared_cache(N, cap=N)
    _, d = run_block(Tq4Mode("m72_v1"), cache, 3, lens(2650, 3))
    assert not any(k.startswith("gate:") for k in d)
    _, d = run_block(Tq4Mode("m72_exact"), cache, 3, lens(2650, 3))
    assert not any(k.startswith("gate:") for k in d)
    _, d = run_block(Tq4Mode("m72_v1", GATE), cache, 3, lens(2650, 3))
    assert d.get("gate:v1") == 1


# ================================================================== Design 4: persistence (on-disk prefix cache)
def ns(**kw):
    return _apc.apc_disk_namespace(
        "/models/m", kv_bits=4, kv_quant_scheme="turboquant", quantized_kv_start=0, **kw
    )


# [invariant-baseline] absent / neutral: the namespace is exactly today's
@pytest.mark.parametrize("value", [None, "", "off"])
def test_apc_namespace_unchanged_without_the_key(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(ENV_T, value)
    assert app_module._tq4_gate_apc_namespace(ns()) == ns()


# [new] with the key the namespace differs from the absent one and between thresholds
def test_apc_namespace_is_per_policy(monkeypatch):
    monkeypatch.setenv(ENV_MODE, "m72_v1")
    monkeypatch.setenv(ENV_T, "65536")
    a = app_module._tq4_gate_apc_namespace(ns())
    monkeypatch.setenv(ENV_T, "32768")
    b = app_module._tq4_gate_apc_namespace(ns())
    assert a != b and a != ns() and b != ns()


# [new] [threat] the on-disk store truncates names at 128 characters AFTER sanitising (apc._safe_namespace); a prefix that pushes the
# KV-quant fingerprint past the cut lets two KV configurations share a directory. With a 100-character model path:
def test_apc_namespace_keeps_the_kv_fingerprint_within_the_128_character_store_name(
    monkeypatch,
):
    monkeypatch.setenv(ENV_MODE, "m72_v1")
    monkeypatch.setenv(ENV_T, "65536")
    path = (
        "/Users/user/models/" + "x" * 91
    )  # 110 characters: today's fingerprint ends near 124, the prefix pushes it past 128
    a = _apc.apc_disk_namespace(
        path, kv_bits=4, kv_quant_scheme="turboquant", quantized_kv_start=0
    )
    b = _apc.apc_disk_namespace(
        path, kv_bits=8, kv_quant_scheme="turboquant", quantized_kv_start=0
    )
    assert _apc._safe_namespace(a) != _apc._safe_namespace(
        b
    )  # today's guarantee (fingerprint inside 128)
    ga, gb = (
        _apc._safe_namespace(app_module._tq4_gate_apc_namespace(n)) for n in (a, b)
    )
    assert (
        ga != gb
    ), "gated namespaces collide after the store's 128-character truncation"
