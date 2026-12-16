"""Checker (M87 s1): criterion-2 style transient bounds on a synthetic fp16 cache (GPU).

Class: exercises new behaviour (candidate's ``measure_conversion``) + known positive
(today's whole-cache clone must FAIL the bound, else the instrument is void).
"""

import gc

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.models import cache as lm

MIB = 1 << 20
M = 64 * MIB
H, D = 8, 128
LAYERS = 16
USED = 8192
FLOOR = 65536  # per layer floor: 256 MiB; compact used slice: 32 MiB

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="needs the GPU for allocator numbers"
)


def _slot_layers():
    out = []
    for i in range(LAYERS):
        kv = lm.PreallocKVCache(FLOOR)
        k = mx.random.normal((1, H, USED, D)).astype(mx.float16)
        v = mx.random.normal((1, H, USED, D)).astype(mx.float16)
        kv.update_and_fetch(k, v)
        mx.eval(kv.state)
        out.append(kv)
    return out


def _compact(layers):
    c = apc._clone_prompt_cache_for_apc(layers, compact=True)
    mx.eval([x.state for x in c])
    return c


def _settle():
    gc.collect()
    mx.synchronize()
    mx.clear_cache()


def _nbytes(layers):
    return sum(
        a.nbytes for l in layers for a in (l.state if hasattr(l, "state") else [])
    )


def test_expansion_bound_and_known_positive():
    slot = _slot_layers()
    compact = _compact(slot)
    floor_total = LAYERS * 2 * H * FLOOR * D * 2
    compact_total = _nbytes(compact)
    del slot
    _settle()

    # candidate: moved expansion
    mx.reset_peak_memory()
    result, w = serial.measure_conversion("restore", compact, capacity=FLOOR, move=True)
    mx.eval([x.state for x in result])
    print(
        "EXPANSION window",
        {k: (v // MIB if isinstance(v, int) else v) for k, v in w.items()},
    )
    peak, end_a, start_a = w["peak"], w["end_active"], w["start_active"]
    assert peak <= end_a + w["largest_released"] + M, "peak bound"
    assert end_a - start_a <= (floor_total - compact_total) + M, "end-state delta"
    del result
    _settle()

    # known positive: today's whole-cache clone, source retained, then unlinked
    slot = _slot_layers()
    compact = _compact(slot)
    del slot
    _settle()
    w2 = serial.MemoryWindows("kp")
    w2.begin("restore")
    old = apc._clone_prompt_cache_for_apc(compact, min_capacity_tokens=FLOOR)
    mx.eval([x.state for x in old])
    src_total = _nbytes(compact)
    del compact
    w2.close()
    rec = w2.windows[-1].as_dict()
    print(
        "OLD whole-cache window",
        {k: (v // MIB if isinstance(v, int) else v) for k, v in rec.items()},
    )
    bound = rec["end_active"] + (src_total // LAYERS) + M
    assert rec["peak"] > bound + src_total // 2, "known positive must exceed the bound"


def _tq4_slot():
    from mlx_vlm import turboquant as tq

    out = []
    for _ in range(LAYERS):
        c = tq.TurboQuantKVCache(4, prealloc_tokens=FLOOR, max_kv_size=FLOOR)
        k = mx.random.normal((1, H, USED, D)).astype(mx.float16)
        v = mx.random.normal((1, H, USED, D)).astype(mx.float16)
        c.update_and_fetch(k, v)
        mx.eval(c.state)
        out.append(c)
    return out


def test_tq4_expansion_and_compaction_bounds():
    """Exercises new behaviour: criterion-2 bounds for a TQ4 layout (the shipped V's KV scheme)."""
    _settle()
    a0 = mx.get_active_memory()
    slot = _tq4_slot()
    mx.synchronize()
    floor_total = mx.get_active_memory() - a0
    mx.reset_peak_memory()
    compact, w = serial.measure_conversion("compact", slot, release=True)
    mx.eval([x.state for x in compact])
    print(
        "TQ4 COMPACT",
        {k: (v // MIB if isinstance(v, int) else v) for k, v in w.items()},
    )
    mx.synchronize()
    compact_total = mx.get_active_memory() - a0
    assert w["peak"] <= w["start_active"] + w["largest_allocated"] + M
    assert w["start_active"] - w["end_active"] >= (floor_total - compact_total) - M
    del slot
    _settle()
    res, w = serial.measure_conversion("restore", compact, capacity=FLOOR, move=True)
    mx.eval([x.state for x in res])
    print(
        "TQ4 EXPAND", {k: (v // MIB if isinstance(v, int) else v) for k, v in w.items()}
    )
    assert w["peak"] <= w["end_active"] + w["largest_released"] + M
    assert w["end_active"] - w["start_active"] <= (floor_total - compact_total) + M
    del res
    _settle()
    assert mx.get_active_memory() - a0 <= M


def test_compaction_bound():
    slot = _slot_layers()
    _settle()
    floor_total = LAYERS * 2 * H * FLOOR * D * 2
    mx.reset_peak_memory()
    res, w = serial.measure_conversion("compact", slot, release=True)
    mx.eval([x.state for x in res])
    compact_total = _nbytes(res)
    print(
        "COMPACT window",
        {k: (v // MIB if isinstance(v, int) else v) for k, v in w.items()},
    )
    assert w["peak"] <= w["start_active"] + w["largest_allocated"] + M
    assert w["start_active"] - w["end_active"] >= (floor_total - compact_total) - M
    del res
    _settle()
