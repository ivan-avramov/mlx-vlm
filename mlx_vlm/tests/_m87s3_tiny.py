"""Fixtures of the M87 stage 3 tests (fork-only): a tiny hybrid model with
several TurboQuant layers, and the released commit's join and leave."""

import importlib.util
import os
from contextlib import contextmanager

import mlx.core as mx
import pytest

from mlx_vlm import turboquant as tq
from mlx_vlm.generate import ar


def tiny_model(layers=8, head_dim=64, kv_heads=2, positions=8192):
    """qwen3_5 with ``layers`` layers, every second one full attention (the
    TurboQuant layers); the others are recurrent (fixed-size state)."""
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.models.qwen3_5.config import TextConfig, VisionConfig

    mx.random.seed(404)
    text = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=64,
        intermediate_size=64,
        num_attention_heads=kv_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        num_hidden_layers=layers,
        full_attention_interval=2,
        rms_norm_eps=1e-6,
        linear_num_value_heads=1,
        linear_num_key_heads=1,
        linear_key_head_dim=32,  # the Metal gated-delta kernel's least
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        vocab_size=256,
        max_position_embeddings=positions,
        rope_parameters={
            "type": "default",
            "rope_theta": 100000,
            "mrope_section": [1, 1, 2],
            "partial_rotary_factor": 0.25,
        },
    )
    vision = VisionConfig(
        depth=0,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=32,
        num_heads=1,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    model = Model(
        ModelConfig(
            text_config=text, vision_config=vision, model_type="qwen3_5", vocab_size=256
        )
    )
    model.set_dtype(mx.float16)
    model.eval()
    mx.eval(model.parameters())
    return model


def driver():
    """``dev/m87s3_join_check.py`` as a module."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    path = os.path.join(root, "dev", "m87s3_join_check.py")
    spec = importlib.util.spec_from_file_location("m87s3_join_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def on_cpu():
    """The CPU device and host TurboQuant paths, restored afterwards."""
    device = mx.default_device()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mx.metal, "is_available", lambda: False)
        _clear_kernels()
        mx.set_default_device(mx.cpu)
        try:
            yield patch
        finally:
            mx.set_default_device(device)
            _clear_kernels()


def _clear_kernels():
    for name, value in vars(tq).items():
        if "_kernel" in name and hasattr(value, "cache_clear"):
            value.cache_clear()


# The released commit's (c978de9a) ``BatchTurboQuantKVCache.filter`` and
# ``extend``, behaviourally equal to them (not verbatim): the known positive of
# the peak and the capacity.
def released_filter(self, batch_indices):
    capacity = tq._state_length(self.keys) if self.prealloc_tokens else 0
    if self.keys is not None:
        self.keys = tq._filter_state(self.keys, batch_indices)
        self.values = tq._filter_state(self.values, batch_indices)
    self.offset = self.offset[batch_indices]
    self.left_padding = self.left_padding[batch_indices]

    min_lp = min(self.left_padding.min().item(), self._idx)
    if min_lp > 0:
        if self.keys is not None:
            end = self._idx if self.prealloc_tokens else None

            def _trim(a, ndim):
                if ndim == 3:
                    return a[..., min_lp:end]
                return a[..., min_lp:end, :]

            self.keys = tq._map_state(self.keys, _trim)
            self.values = tq._map_state(self.values, _trim)
        self._idx -= min_lp
        self.left_padding -= min_lp
    self._reserve_capacity(capacity)
    self._refresh_fused_attention_eligibility()


def released_extend(self, other):
    self.prealloc_tokens = max(self.prealloc_tokens, other.prealloc_tokens)
    if self.keys is None and other.keys is None:
        self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
        self.offset = mx.concatenate([self.offset, other.offset])
        self._reserve_capacity()
        self._refresh_fused_attention_eligibility()
        return

    max_idx = max(self._idx, other._idx)

    def _pad_side(cache_obj):
        if cache_obj.keys is None:
            return None
        left = max_idx - cache_obj._idx
        k = tq._pad_state_tokens(
            tq._slice_state(cache_obj.keys, cache_obj._idx), left, 0
        )
        v = tq._pad_state_tokens(
            tq._slice_state(cache_obj.values, cache_obj._idx), left, 0
        )
        return k, v, cache_obj.offset, cache_obj.left_padding + left

    r_self = _pad_side(self)
    r_other = _pad_side(other)

    if r_self is None and r_other is None:
        self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
        self.offset = mx.concatenate([self.offset, other.offset])
        self._reserve_capacity()
        self._refresh_fused_attention_eligibility()
        return
    if r_self is None:
        self.keys, self.values, so, slp = r_other
        self.offset = mx.concatenate([self.offset, so])
        self.left_padding = mx.concatenate([self.left_padding + max_idx, slp])
        self._idx = max_idx
        self._reserve_capacity()
        self._refresh_fused_attention_eligibility()
        return
    if r_other is None:
        self.keys, self.values, so, slp = r_self
        self.offset = mx.concatenate([so, other.offset])
        self.left_padding = mx.concatenate([slp, other.left_padding + max_idx])
        self._idx = max_idx
        self._reserve_capacity()
        self._refresh_fused_attention_eligibility()
        return

    sk, sv, so, slp = r_self
    ok, ov, oo, olp = r_other
    self.keys = tq._concat_state_batch(sk, ok)
    self.values = tq._concat_state_batch(sv, ov)
    self.offset = mx.concatenate([so, oo])
    self.left_padding = mx.concatenate([slp, olp])
    self._idx = max_idx
    self._reserve_capacity()
    self._refresh_fused_attention_eligibility()


def as_released(patch):
    """Today's engine: lazy joins and leaves through the released methods."""
    patch.setattr(tq.BatchTurboQuantKVCache, "filter", released_filter)
    patch.setattr(tq.BatchTurboQuantKVCache, "extend", released_extend)
    patch.setattr(ar, "_layer_by_layer", lambda *caches: False)
