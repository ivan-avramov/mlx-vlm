"""Sink-free TQ4 model prefill and direct packed attention share eligible caches."""

import mlx.core as mx
import numpy as np
import pytest

import mlx_vlm.turboquant as tq
from mlx_vlm.models.base import scaled_dot_product_attention


@pytest.mark.parametrize("batch_cache", [False, True], ids=["single", "single-row"])
def test_model_prefill_and_direct_packed_attention_on_same_state(
    monkeypatch, batch_cache
):
    monkeypatch.setenv("TQ_FUSED_PREFILL", "0")
    cache = (
        tq.BatchTurboQuantKVCache([0], bits=4)
        if batch_cache
        else tq.TurboQuantKVCache(bits=4)
    )
    dim, repeats, length, tokens = 64, 3, 5, 13
    cache.prefill_query_block_size = 3
    cache.prefill_key_chunk_size = 8
    rng = np.random.default_rng(156)
    queries, k, v = (
        mx.array(rng.standard_normal(shape).astype(np.float32))
        for shape in [
            (1, repeats, length, dim),
            (1, 1, tokens, dim),
            (1, 1, tokens, dim),
        ]
    )
    keys, values = cache.update_and_fetch(k, v)
    float_k, float_v = cache.dequantize(keys, values)
    scale = dim**-0.5
    scores = (queries * scale) @ float_k.swapaxes(-1, -2)
    reference = mx.softmax(scores, axis=-1, precise=True) @ float_v
    mx.eval(reference)

    def forbid(*args, **kwargs):
        pytest.fail("Attention materialized the KV cache on a packed-only path")

    monkeypatch.setattr(cache, "dequantize", forbid)
    groups = []
    prepare = cache.key_codec.prepare_queries

    def observe(query_block):
        groups.append(tuple(query_block.shape[-3:-1]))
        return prepare(query_block)

    # Observe the actual codec input while performing the full model operation.
    with monkeypatch.context() as patch:
        patch.setattr(cache.key_codec, "prepare_queries", observe)
        model = scaled_dot_product_attention(queries, keys, values, cache, scale, None)
        mx.eval(model)
    assert all(
        r == repeats and 0 < q <= cache.prefill_query_block_size for r, q in groups
    )
    assert sum(q for _, q in groups) == length
    assert model.shape == queries.shape and model.dtype == queries.dtype
    assert mx.all(mx.isfinite(model)).item()

    # A direct call on the very same state must use the upstream packed kernels.
    # On CPU the upstream codec itself falls back to unpacking.
    if mx.metal.is_available() and mx.default_device() == mx.gpu:
        monkeypatch.setattr(tq, "_unpack_lowbit", forbid)
    direct = cache.quantized_attention(queries, keys, values, scale=scale, mask=None)
    assert direct.shape == model.shape == queries.shape
    np.testing.assert_allclose(
        np.array(direct), np.array(reference), atol=2e-5, rtol=2e-5
    )
