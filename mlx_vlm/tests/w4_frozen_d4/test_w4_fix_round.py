"""M86 W4 delivery 4: failing cases for the adopted defects (ledger rows 1-3) of the review of the first candidate.

Row 1 (the on-disk APC namespace under the TQ4 gate) is retired: M87 stage 2 scope 9 removes that namespace.
Row 2: the native last layer's trace entry carries ``first``. Previous candidate: fails (``first`` was None).
Row 3: the left-padded attention helper declines a TurboQuant cache when driven through the verifier's real caller, so the gate's
       routing decides. Previous candidate: passes (the behaviour was already right; the caller-level test was missing), i.e. this
       is a coverage test, not a reproduction.
Classes: [fix] reproduces a failure the fix removes, [new] new coverage of existing behaviour.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from test_tq4_m72_support import (  # noqa: E402
    SCALE,
    mode_module,
    model_cache,
    mx,
    needs_metal,
    prefill,
    queries_for,
    tiny_model,
    tq4_layers,
)

from mlx_vlm import attention_policy as ap  # noqa: E402
from mlx_vlm import mtp_verify_scan as mv  # noqa: E402

language = importlib.import_module("mlx_vlm.models.qwen3_5.language")

ENV_T = "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"
ENV_MODE = "MLX_VLM_TQ4_ATTENTION"
GATE = 2600


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(ENV_T, raising=False)
    monkeypatch.delenv(ENV_MODE, raising=False)


# ================================================================== row 2 and 3: the verifier's real caller
def build(T, hook, cap=4096):
    lm = tiny_model(layers=4)
    cache = model_cache(lm, "tq4", cap)
    prefill(lm, cache, T, chunk=512)
    ap.apply_to_model(lm, ap.FusedV1Policy())
    mv.apply_to_model(lm, mv.JointV1Policy())
    mode_module().apply_to_model(lm, hook)
    return SimpleNamespace(lm=lm, cache=cache)


def verify(m, n, seed=3):
    ids = mx.array([[(seed + 3 * i) % 64 for i in range(n)]], dtype=mx.int32)
    out = m.lm(ids, cache=m.cache, speculative_verify=True)
    mx.eval(out.logits)
    out.gdn_states.commit(n)
    return out.logits


def gated(T=GATE):
    return mode_module().Tq4Mode("m72_v1", exact_verify_below=T)


# [fix] row 2: on a model, the native last layer's trace entry carries ``first`` = the block's lengths[0] (as the TQ4 layer's does),
# policy None, route native:verify, for blocks below and above T
@needs_metal
@pytest.mark.parametrize("start", (GATE - 40, GATE + 20))
def test_native_layer_trace_carries_first(start):
    hook = gated()
    m = build(start, hook)
    hook.trace = mode_module().Tq4Trace(caches=m.cache)
    for k in (2, 3, 5):
        first = m.cache[1].offset + 1
        verify(m, k, seed=k)
        tq_rec, nat_rec = hook.trace.records[-2:]
        assert (tq_rec["layer"], tq_rec["first"]) == (1, first), tq_rec
        assert (
            nat_rec["layer"],
            nat_rec["first"],
            nat_rec["policy"],
            nat_rec["route"],
        ) == (3, first, None, "native:verify"), nat_rec


# [fix] row 2: through ``Tq4Mode.verify`` directly with a native cache: first derived from the key length, None only without keys
@needs_metal
def test_native_verify_first_from_the_key_length():
    from mlx_vlm.models import cache as kv

    mode = gated()
    mode.trace = mode_module().Tq4Trace()
    k, N = 3, 2700
    keys = mx.zeros((1, 4, N, 8), dtype=mx.bfloat16)
    assert (
        mode.verify(
            queries_for(k, 5),
            keys,
            keys,
            cache=kv.KVCache(),
            scale=SCALE,
            mask="causal",
        )
        is None
    )
    assert mode.trace.records == [
        dict(first=N - k + 1, layer=0, policy=None, route="native:verify")
    ], mode.trace.records
    mode.trace.records.clear()
    assert (
        mode.verify(
            queries_for(k, 5),
            None,
            None,
            cache=kv.KVCache(),
            scale=SCALE,
            mask="causal",
        )
        is None
    )
    assert mode.trace.records[0]["first"] is None


# [new] row 3: driven through the verifier's real caller (the model's speculative verify), the left-padded helper is consulted for
# every attention layer and DECLINES (returns None) on the TurboQuant cache, so the gate's routing decides: below T X's route
# (d2_verify), at or above T V's (mma), each with its trace entry
@needs_metal
@pytest.mark.parametrize(
    "start,policy,route",
    [(GATE - 40, "m72_exact", "d2_verify"), (GATE + 20, "m72_v1", "mma")],
)
def test_left_padded_helper_declines_turboquant_through_the_real_caller(
    monkeypatch, start, policy, route
):
    seen = []
    real = language._qwen3_5_left_padded_attention

    def spy(queries, keys, values, *, cache, scale, mask):
        out = real(queries, keys, values, cache=cache, scale=scale, mask=mask)
        seen.append((type(cache).__name__, out is None))
        return out

    monkeypatch.setattr(language, "_qwen3_5_left_padded_attention", spy)
    hook = gated()
    m = build(start, hook)
    hook.trace = mode_module().Tq4Trace(caches=m.cache)
    seen.clear()
    verify(m, 3)
    tq = [s for s in seen if s[0] == "TurboQuantKVCache"]
    assert tq and all(declined for _, declined in tq), seen  # consulted, and declined
    rec = hook.trace.records[0]
    assert (rec["layer"], rec["policy"], rec["route"]) == (1, policy, route), rec


# [new] row 3: a TurboQuant cache is never served by the helper even when a left-padding attribute is present on a single-sequence
# TQ4 cache (the helper's ragged path is for batch caches); the gate still decides
@needs_metal
def test_left_padded_helper_declines_a_tq4_cache_carrying_padding_metadata(monkeypatch):
    hook = gated()
    m = build(GATE - 40, hook)
    hook.trace = mode_module().Tq4Trace(caches=m.cache)
    for c in tq4_layers(m.cache):
        c.left_padding = mx.array([0], dtype=mx.int32)
    verify(m, 3)
    rec = hook.trace.records[0]
    assert (rec["policy"], rec["route"]) == ("m72_exact", "d2_verify") or rec[
        "route"
    ].startswith("fallback:"), rec
