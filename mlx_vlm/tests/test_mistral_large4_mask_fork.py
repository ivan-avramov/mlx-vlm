"""A decode step can start with a mask per head (C498).

The first call after a load decided whether the compiled scores slice their mask,
and the slice then failed on the next, longer cache.
"""

import mlx.core as mx

from mlx_vlm.models.mistral_large4 import language


def test_the_first_compiled_scores_can_have_a_mask_per_head(monkeypatch):
    compiled = mx.compile(language._indexer_scores, shapeless=True)
    monkeypatch.setattr(language, "_compiled_scores", compiled)
    indexer = language.Indexer(
        type(
            "Args",
            (),
            dict(
                index_n_heads=2,
                index_head_dim=16,
                qk_rope_head_dim=8,
                no_rope_layers=[False],
                index_topk=4,
                hidden_size=32,
            ),
        ),
        0,
    )
    for length in (6, 7, 8):
        cache = type("Cache", (), {})()
        keys = mx.random.normal((1, length, 16), key=mx.random.key(length))
        cache.size = lambda length=length: length - 1
        cache.update_index = lambda _, keys=keys: keys
        mask = mx.ones((1, 2, 1, length), mx.bool_)
        x = mx.random.normal((1, 1, 32), key=mx.random.key(0))
        chosen = indexer(x, mx.array([[length - 1]]), None, None, cache, mask)
        assert chosen.shape == (1, 1, 4)
