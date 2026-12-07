import ast
import inspect

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_vlm.models import indic_ocr, qwen3_5, qwen3_5_moe
from mlx_vlm.models.qwen3_vl import vision as vl_vision
from mlx_vlm.models.qwen3_vl.config import VisionConfig as VLConfig
from mlx_vlm.models.qwen3_vl.vision import VisionModel as VLVision
from mlx_vlm.models.qwen4.config import VisionConfig as Qwen4Config
from mlx_vlm.models.qwen4.qwen4 import VisionModel as Qwen4Vision


def vision_config(config_type, size):
    return config_type(
        depth=0,
        hidden_size=4,
        intermediate_size=8,
        out_hidden_size=4,
        num_heads=1,
        in_channels=size,
        temporal_patch_size=size,
        patch_size=size,
        spatial_patch_size=size,
        spatial_merge_size=1,
        num_position_embeddings=1,
        deepstack_visual_indexes=[],
    )


def product_patch(module, size, model_type=None):
    is_moe = module is qwen3_5_moe
    architecture = "qwen3_5_moe" if is_moe else "qwen3_5"
    config_module = qwen3_5_moe if is_moe else qwen3_5
    mlp = (
        dict(
            num_experts=2,
            num_experts_per_tok=1,
            shared_expert_intermediate_size=32,
            moe_intermediate_size=32,
        )
        if is_moe
        else dict(intermediate_size=32)
    )
    config = module.ModelConfig(
        model_type=model_type or architecture,
        text_config=config_module.TextConfig(
            model_type=architecture + "_text",
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_value_heads=1,
            linear_num_key_heads=1,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            vocab_size=32,
            max_position_embeddings=32,
            **mlp,
        ),
        vision_config=vision_config(config_module.VisionConfig, size),
    )
    return module.Model(config).vision_tower.patch_embed


def check_projection(patch, dtype, monkeypatch, use_conv):
    # Use two unevenly scaled patches and nonsymmetric weights across C,T,H,W.
    pixels = ((mx.arange(32).reshape(2, 16) - 11) / 13).astype(dtype)
    weights = ((mx.arange(64).reshape(4, 2, 2, 2, 2) - 23) / 19).astype(dtype)
    bias = mx.array([0.125, -0.25, 0.75, -1.0], dtype=dtype)
    patch.load_weights([("proj.weight", weights), ("proj.bias", bias)])
    conv_input = pixels.reshape(2, 2, 2, 2, 2).transpose(0, 2, 3, 4, 1)
    if use_conv:
        reference = nn.Conv3d(2, 4, kernel_size=2, stride=2)
        reference.load_weights([("weight", weights), ("bias", bias)])
        expected = reference(conv_input).reshape(2, 4)
    else:
        flat_weights = weights.transpose(0, 4, 1, 2, 3).reshape(4, 16)
        expected = pixels @ flat_weights.T + bias

    calls = []
    products = []
    real_conv = nn.Conv3d.__call__

    def observe_conv(layer, x):
        calls.append((layer, x))
        return real_conv(layer, x)

    def observe_product(operation):
        def measured(left, right, *args, **kwargs):
            products.append((left, right))
            return operation(left, right, *args, **kwargs)

        return measured

    # Both can round identically on CPU. Observe the real Python-dispatched operators.
    monkeypatch.setattr(mx.array, "__matmul__", observe_product(mx.array.__matmul__))
    monkeypatch.setattr(mx, "matmul", observe_product(mx.matmul))
    monkeypatch.setattr(nn.Conv3d, "__call__", observe_conv)
    actual = patch(pixels)
    assert actual.dtype == expected.dtype
    assert mx.array_equal(actual, expected).item()
    if use_conv:
        assert len(calls) == 1
        layer, x = calls[0]
        assert layer is patch.proj
        assert x.dtype == dtype
        assert mx.array_equal(x, conv_input).item()
    else:
        assert not calls
        assert any(
            left.dtype == dtype
            and right.dtype == dtype
            and mx.array_equal(left, pixels).item()
            and mx.array_equal(right, flat_weights.T).item()
            for left, right in products
        )


@pytest.mark.parametrize("module", [qwen3_5, qwen3_5_moe], ids=["dense", "moe"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16], ids=["fp32", "bf16"])
def test_product_patch_dispatch_and_values(module, dtype, monkeypatch):
    with mx.stream(mx.cpu):
        check_projection(
            product_patch(module, 2), dtype, monkeypatch, use_conv=module is qwen3_5
        )


@pytest.mark.parametrize(
    "patch_factory",
    [
        pytest.param(
            lambda: VLVision(vision_config(VLConfig, 2)).patch_embed, id="qwen3-vl"
        ),
        pytest.param(
            lambda: Qwen4Vision(vision_config(Qwen4Config, 2)).patch_embed, id="qwen4"
        ),
        pytest.param(
            lambda: qwen3_5.VisionModel(
                vision_config(qwen3_5.VisionConfig, 2)
            ).patch_embed,
            id="dense-tower",
        ),
        pytest.param(
            lambda: qwen3_5_moe.VisionModel(
                vision_config(qwen3_5_moe.VisionConfig, 2)
            ).patch_embed,
            id="moe-tower",
        ),
        pytest.param(
            lambda: product_patch(indic_ocr, 2, "indic_ocr"), id="indic-ocr-wrapper"
        ),
        pytest.param(
            lambda: product_patch(qwen3_5, 2, "qwen3_5_moe"),
            id="dense-mismatched-config",
        ),
        pytest.param(
            lambda: product_patch(qwen3_5_moe, 2, "qwen3_5"), id="moe-mismatched-config"
        ),
    ],
)
def test_other_entry_points_keep_matmul(patch_factory, monkeypatch):
    with mx.stream(mx.cpu):
        check_projection(patch_factory(), mx.bfloat16, monkeypatch, use_conv=False)


def test_shared_vision_rotary_keeps_mlx_compile():
    # Equal outputs cannot distinguish compiled and eager rotary.
    tree = ast.parse(inspect.getsource(vl_vision))
    rotary = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "apply_rotary_pos_emb_vision"
    )
    assert "mx.compile" in [
        ast.unparse(decorator) for decorator in rotary.decorator_list
    ]
