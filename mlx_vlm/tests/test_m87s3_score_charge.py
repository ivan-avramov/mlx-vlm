"""Fork (M87 s3, C510): the charge for attention scores follows the dtype the
model computes in.

It counted two fp32 arrays (8 bytes a score) and refused three served models
that need a fraction of it.  It must stay an upper bound of the real peak, stay
near it, and leave a ``fused_v1`` model's charges exactly as they were."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_vlm import apc_serial as serial

GIB = 1 << 30
CAPACITY = 262_144
QWEN_27B = dict(
    hidden_size=5120,
    intermediate_size=17408,
    num_hidden_layers=64,
    num_attention_heads=24,
    num_key_value_heads=4,
    head_dim=256,
    vocab_size=248320,
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel_dim=4,
    full_attention_interval=4,
)
NEMOTRON_30B = dict(
    hidden_size=2688,
    intermediate_size=1856,
    num_hidden_layers=52,
    num_attention_heads=32,
    num_key_value_heads=2,
    head_dim=128,
    vocab_size=131072,
)
TQ4 = dict(kv_bits=4, kv_quant_scheme="turboquant")
TILED = dict(TQ4, packed_tile=(2048, 256))


class _Text(nn.Module):
    """The tensors that show the dtype a text model computes in."""

    def __init__(self, dtype, norm_dtype=None):
        super().__init__()
        self.embed = nn.QuantizedEmbedding(64, 64, group_size=32, bits=4)
        self.embed.scales = self.embed.scales.astype(dtype)
        self.norm = nn.RMSNorm(64)
        self.norm.weight = self.norm.weight.astype(norm_dtype or dtype)
        # Kept in fp32 by design; it never widens the activations.
        self.gate_bias = mx.zeros((4,), mx.float32)


class _Model(nn.Module):
    def __init__(self, text, dtype=mx.bfloat16, norm_dtype=None):
        super().__init__()
        self.language_model = _Text(dtype, norm_dtype)
        self.vision_tower = nn.RMSNorm(8)  # fp32: not the text model's dtype
        self.config = SimpleNamespace(text_config=SimpleNamespace(**text))


def _workspace(text, *, dtype=mx.bfloat16, norm_dtype=None, **options):
    return serial.serial_step_workspace(
        _Model(text, dtype, norm_dtype), CAPACITY, 512, **options
    )


def _flush():
    """Nothing in flight and no freed buffer kept: a clean baseline."""
    for _ in range(2):
        mx.eval(mx.zeros((1,)))
        mx.synchronize()
        mx.clear_cache()


def _peak(build, *inputs):
    mx.eval(*inputs)
    _flush()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    mx.eval(build())
    mx.synchronize()
    return mx.get_peak_memory() - before


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("mask", [None, "causal", "bool"])
@pytest.mark.parametrize("text", [QWEN_27B, NEMOTRON_30B], ids=["qwen", "nemotron"])
def test_the_charge_covers_a_native_layers_real_peak(text, mask, dtype):
    rows, keys = 512, 16_384
    heads, kv, dim = (
        text[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    q = mx.random.normal((1, heads, rows, dim)).astype(dtype)
    k = mx.random.normal((1, kv, keys, dim)).astype(dtype)
    if mask == "bool":
        mask = mx.tril(mx.ones((rows, keys), mx.bool_), keys - rows)
        mx.eval(mask)
    peak = _peak(
        lambda: mx.fast.scaled_dot_product_attention(
            q, k, k, scale=dim**-0.5, mask=mask
        ),
        q,
        k,
    )
    assert peak <= _workspace(text, dtype=dtype).attention_bytes(rows, keys)


def test_the_charge_is_near_the_real_peak():
    """24 heads of width 256 with a causal mask hold every score at once."""
    rows, keys, heads, dim = 512, 16_384, 24, 256
    q = mx.random.normal((1, heads, rows, dim)).astype(mx.bfloat16)
    k = mx.random.normal((1, 4, keys, dim)).astype(mx.bfloat16)
    peak = _peak(
        lambda: mx.fast.scaled_dot_product_attention(
            q, k, k, scale=dim**-0.5, mask="causal"
        ),
        q,
        k,
    )
    # An MLX that reads this width fused needs less; the charge stays by design.
    real = max(peak, 2 * rows * heads * keys)
    assert _workspace(QWEN_27B).attention_bytes(rows, keys) <= 1.5 * real


def _packed(keys, dtype=mx.bfloat16, **options):
    from mlx_vlm.turboquant import TurboQuantKVCache

    cache = TurboQuantKVCache(**{"bits": 4, **options})
    x = mx.random.normal((1, 4, keys, 256)).astype(dtype)
    packed = cache.update_and_fetch(x, x)
    mx.eval(cache.state)
    return cache, packed


def _packed_only(rows, keys, workspace):
    """The packed layers' part of the charge (the native last layer's, which
    is larger, would hide it)."""
    from dataclasses import replace

    ws = replace(workspace, native_score_cap=0)  # no native scores at all
    return ws.attention_bytes(rows, keys)


@pytest.mark.parametrize("keys", [1_024, 8_192, 65_536, 131_072])
@pytest.mark.parametrize("rows", [1, 3, 64, 512])
def test_the_charge_covers_a_packed_layer_by_the_route_the_model_takes(rows, keys):
    """``models.base.scaled_dot_product_attention``, as every layer calls it."""
    from mlx_vlm.models import base

    cache, (k, v) = _packed(keys)
    q = mx.random.normal((1, 24, rows, 256)).astype(mx.bfloat16)
    mask = "causal" if rows > 1 else None
    peak = _peak(
        lambda: base.scaled_dot_product_attention(q, k, v, cache, scale=1, mask=mask),
        q,
    )
    ws = _workspace(QWEN_27B, **TILED)
    assert peak <= _packed_only(rows, keys, ws)
    assert peak <= ws.attention_bytes(rows, keys)


def _one_row_steps(layers, keys, steps=5):
    """Pipelined one-token steps over ``layers`` packed layers, each reading
    up to ``keys`` tokens of a longer floor (a slice: the kernel copies it)."""
    from mlx_vlm.models import base

    cache, _ = _packed(1_024)
    state = [type(s)(*(a[:, :, :1_024] for a in s)) for s in (cache.keys, cache.values)]
    floor = -(-keys // 1_024) + 1
    floors = [
        [type(s)(*(mx.repeat(a, floor, axis=2) for a in s)) for s in state]
        for _ in range(layers)
    ]
    h = mx.random.normal((1, 24, 1, 256)).astype(mx.bfloat16)
    mx.eval(floors, h)
    _flush()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    last = None
    for step in range(steps):
        for k, v in floors:
            end = keys - steps + 1 + step
            k, v = (type(s)(*(a[:, :, :end] for a in s)) for s in (k, v))
            h = h + base.scaled_dot_product_attention(
                h, k, v, cache, scale=1, mask=None
            )
        mx.async_eval(h)
        if last is not None:
            mx.eval(last)
        last = h
    mx.eval(h)
    mx.synchronize()
    return mx.get_peak_memory() - before


@pytest.mark.parametrize(
    "layers,keys",
    [(1, 1_024), (16, 1_024), (16, 2_048), (16, 2_056), (2, 8_192), (16, 8_192)]
    + [(16, 8_200), (16, 32_768), (16, 32_776), (4, 65_536), (16, 65_536)]
    + [(16, 131_072)],
)
def test_a_lone_row_is_charged_every_layers_copy_mlx_keeps_in_flight(layers, keys):
    """MLX encodes the next layers, and the next step, while the GPU still
    reads the first one's copy: one layer's copy is not the step's peak."""
    text = dict(QWEN_27B, num_hidden_layers=4 * layers)
    ws = _workspace(text, **TILED)
    assert ws.layers - ws.recurrent_layers == layers
    peak = max(_one_row_steps(layers, keys) for _ in range(2))
    assert peak <= _packed_only(1, keys, ws)
    route_unknown = _workspace(text, **TQ4)
    assert peak <= _packed_only(1, keys, route_unknown)
    if keys > 32_776:
        assert peak > 2 * 4 * keys * 256 + 25 * 10**6  # the known positive
        assert _packed_only(1, keys, ws) < 3 * peak


@pytest.mark.parametrize("rows", [1, 3, 32])
@pytest.mark.parametrize("budget", [16_384, None])
def test_a_reply_is_charged_the_single_steps_at_its_end(rows, budget):
    """Speculative decoding also decodes single tokens, and the copies grow
    with the reply; a ``fused_v1`` model in the m72 mode pays what it did."""
    from mlx_vlm.apc_serial import SerialSlotPool

    def charge(ws):
        pool = SerialSlotPool.__new__(SerialSlotPool)
        pool.workspace, pool.drafter, taken = ws, None, []
        plan = SimpleNamespace(serial_bytes=lambda *a, **k: 0)
        pool.manager = SimpleNamespace(memory_plan=plan)
        pool.admit_working_set = lambda n: taken.append(n) or True
        pool.admit_decode([], 8_000, CAPACITY, rows, budget=budget)
        return taken[0]

    ws = _workspace(QWEN_27B, **TILED)
    end = CAPACITY if budget is None else 8_000 + budget + rows
    assert charge(ws) >= ws.step_bytes(1, end, verify=True) > 10**9
    m72 = _workspace(QWEN_27B, tq4_mode=object(), attention_policy="fused_v1", **TQ4)
    assert charge(m72) == m72.step_bytes(rows, 8_000 + rows, verify=True)


def test_a_lone_rows_charge_grows_with_the_context_and_fits_the_load_check():
    ws = _workspace(QWEN_27B, **TILED)
    grid = range(1_024, CAPACITY + 1, 1_024)
    lone = [ws.step_bytes(1, keys) for keys in grid]
    assert lone == sorted(lone)
    assert ws.step_bytes(1, CAPACITY) < ws.load_bytes()  # the load check rules
    capped = _workspace(QWEN_27B, attention_policy="fused_v1", **TILED)
    assert capped.load_bytes() >= capped.step_bytes(1, CAPACITY, verify=True)


def test_a_packed_chunks_tile_does_not_grow_with_the_context():
    ws = _workspace(QWEN_27B, **TILED)
    assert _packed_only(512, 8_192, ws) == _packed_only(512, CAPACITY, ws)
    assert _packed_only(512, CAPACITY, ws) < GIB // 2


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("keys", [1_024, 8_192, 65_536])
def test_a_joined_row_is_charged_the_layer_it_unpacks(keys, dtype):
    """A padded row of a batch cannot take the lone row's kernels."""
    cache, (k, v) = _packed(keys, dtype)
    q = mx.random.normal((1, 24, 1, 256)).astype(dtype)

    def build():
        dk, dv = cache.dequantize(k, v)
        return mx.fast.scaled_dot_product_attention(
            q, dk.astype(dtype), dv.astype(dtype), scale=1
        )

    peak = _peak(build, q)
    ws = _workspace(QWEN_27B, dtype=dtype, **TILED)
    assert peak <= ws.attention_bytes(1, keys, joined=True)
    kernel = _workspace(QWEN_27B, tq4_mode=object(), **TQ4)
    assert kernel.step_bytes(1, keys, joined=True) == kernel.step_bytes(1, keys)


def test_the_tile_is_read_from_the_cache_and_unknown_routes_have_none():
    cache, _ = _packed(64)
    tile = (cache.prefill_key_chunk_size, cache.prefill_query_block_size)
    assert serial.packed_tile_from_cache([cache]) == tile == TILED["packed_tile"]
    decomposed, _ = _packed(64, fused_prefill=True)
    assert serial.packed_tile_from_cache([cache, decomposed]) == (0, 0)
    wide, _ = _packed(64, bits=8)
    assert serial.packed_tile_from_cache([cache, wide]) == (0, 0)
    assert serial.packed_tile_from_cache([]) == (0, 0)


@pytest.mark.parametrize("rows", [64, 512])
def test_the_opt_in_decomposed_prefill_stays_covered(rows):
    """Its scores are fp32: with no tile known the wide charge holds."""
    from mlx_vlm.models import base

    keys = 8_192
    cache, (k, v) = _packed(keys, fused_prefill=True)
    q = mx.random.normal((1, 24, rows, 256)).astype(mx.bfloat16)
    peak = _peak(
        lambda: base.scaled_dot_product_attention(
            q, k, v, cache, scale=1, mask="causal"
        ),
        q,
    )
    tile = serial.packed_tile_from_cache([cache])
    ws = _workspace(QWEN_27B, packed_tile=tile, **TQ4)
    assert ws.score_bytes == 8
    assert peak <= ws.attention_bytes(rows, keys)


@pytest.mark.parametrize(
    "text,options,weights,floor",
    [
        (QWEN_27B, TILED, 15.25, 4.95),
        (QWEN_27B, TILED, 18.16, 4.95),
        (NEMOTRON_30B, {}, 16.56, 1.55),
    ],
    ids=["qwen3.8-uniform", "qwen3.6-optiq", "nemotron"],
)
def test_the_refused_models_load_under_the_default_limit(text, options, weights, floor):
    """What ``check_feasible`` adds up at load, against 42 GiB (C511)."""
    ws = _workspace(text, **options)
    need = (weights + floor) * GIB + serial.SERIAL_WORKING_SET_RESERVE_BYTES
    assert need + ws.load_bytes() <= 42 * GIB


@pytest.mark.parametrize(
    "rows,context,verify,charge",
    [
        (1, 2049, True, 44024192),
        (1, 262144, True, 86016384),
        (3, 32768, True, 564659328),
        (5, 255006, True, 1072232448),
        (5, 255006, False, 290664448),
        (32, 262144, True, 5596442624),
        (512, 600, False, 2509684736),
        (512, 32768, False, 2509684736),
        (512, 262144, False, 2509684736),
    ],
)
def test_a_fused_v1_model_is_charged_as_before(rows, context, verify, charge):
    """A layout in the m72 mode under ``fused_v1``: the bytes the code before
    this change gave (``bf90a19c``).  Without the mode a joined row was charged
    less than it holds; that charge rises, whatever the policy."""
    ws = _workspace(QWEN_27B, tq4_mode=object(), attention_policy="fused_v1", **TQ4)
    assert ws.step_bytes(rows, context, verify=verify) == charge


@pytest.mark.parametrize(
    "case",
    [
        dict(dtype=mx.float32),
        dict(norm_dtype=mx.float32),
        dict(kv_bits=4, kv_quant_scheme="uniform"),
        dict(TILED, host_kernels=True),
        TQ4,
        dict(TQ4, tq4_mode=object()),
    ],
    ids=["fp32", "one-fp32-norm", "affine-kv", "host", "packed-no-tile", "m72-no-tile"],
)
def test_what_was_not_measured_keeps_the_wide_charge(case):
    assert _workspace(QWEN_27B, **case).score_bytes == 8


def test_a_model_whose_tensors_cannot_be_read_keeps_the_wide_charge():
    text = SimpleNamespace(**QWEN_27B)
    model = SimpleNamespace(config=SimpleNamespace(text_config=text))
    assert serial.serial_step_workspace(model, CAPACITY, 512).score_bytes == 8


@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("holds", [0, 1 << 20])
def test_a_continuation_pays_a_joined_rows_step_from_the_start(pinned, holds):
    """It may be left alone but padded: the raise its peer paid has then gone."""
    from mlx_vlm.apc_admission import WorkerAdmission

    seen = []

    def step(rows, context, *, joined=False, **_):
        seen.append(joined)
        return 1000 if joined else 10

    pool = SimpleNamespace(
        step_workspace=step,
        prefill_workspace=lambda *a: 5,
        floor_bytes=100,
        pinned_floor_bytes=60 if pinned else 0,
        layer_floor_bytes=0,
        workspace=SimpleNamespace(capacity=CAPACITY),
    )
    ledger = WorkerAdmission(pool, SimpleNamespace(config=SimpleNamespace()))
    ledger.charge_for(
        prompt_tokens=100, max_tokens=50, key=("continuation", 1), holds=holds
    )
    assert seen and (True in seen) == pinned
    seen.clear()
    ledger.charge_for(prompt_tokens=100, max_tokens=50, key=None, holds=holds)
    assert set(seen) == {False}  # never in a batch
