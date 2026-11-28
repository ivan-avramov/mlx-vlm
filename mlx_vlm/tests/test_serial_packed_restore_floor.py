"""Storage and decode contracts across serial APC restore and two live retirements."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm import apc
from mlx_vlm import turboquant as tq
from mlx_vlm.generate import common
from mlx_vlm.generate.dispatch import _restore_live_prefix


def _append(cache, count):
    # Nonuniform keys and values make row loss, aliasing and codec changes visible.
    x = mx.arange(cache.offset * 32, (cache.offset + count) * 32)
    x = x.reshape(1, 1, count, 32)
    keys = ((x % 53 - 26) / 16).astype(mx.float16)
    values = ((x % 31 - 15) / 32).astype(mx.float16)
    cache.update_and_fetch(keys, values)
    mx.eval(cache.keys, cache.values)


def _arrays(tree):
    if isinstance(tree, mx.array):
        yield np.asarray(tree)
    elif isinstance(tree, tuple):
        for child in tree:
            yield from _arrays(child)


def _rows(cache, rows):
    actual = [a.shape[2] for a in _arrays((cache.keys, cache.values))]
    assert actual and set(actual) == {rows}, (rows, actual)


def _equivalent(a, b):
    assert a.offset == b.offset
    assert (a.bits, a.key_bits, a.value_bits, a.seed) == (
        b.bits,
        b.key_bits,
        b.value_bits,
        b.seed,
    )
    for left, right in zip(_arrays(a.state), _arrays(b.state), strict=True):
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)
    for left, right in zip(a.dequantize(), b.dequantize(), strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


@pytest.mark.parametrize(
    "floor,capacity,prefix",
    [
        (131072, 131072, 7044),
        (262144, 262144, 7044),
        (4096, 4096, 3584),
        (4096, 8192, 1025),
    ],
    ids=["128k", "256k", "near-cap", "one-request-headroom"],
)
def test_exact_restore_keeps_working_floor_after_retirement(
    monkeypatch, floor, capacity, prefix
):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setenv("KV_PREALLOC_TOKENS", str(floor))
    monkeypatch.setattr(common, "_SESSION_SHRINK_ON_RETIRE", True)
    with mx.stream(mx.cpu):
        cache = tq.TurboQuantKVCache(4, prealloc_tokens=floor, max_kv_size=floor)
        control = tq.TurboQuantKVCache(4, prealloc_tokens=floor, max_kv_size=floor)
        _append(cache, prefix)
        _append(control, prefix)
        manager = apc.APCManager(num_blocks=2, block_size=16)
        monkeypatch.setattr(manager, "_memory_headroom", lambda: 64 << 30)
        allocate = tq._allocate_state_like
        allocations = []

        def measure(state, rows):
            allocations.append(rows)
            return allocate(state, rows)

        monkeypatch.setattr(tq, "_allocate_state_like", measure)
        ids = list(range(prefix))
        assert manager.store_exact_cache(ids, [cache], serial_root=True)
        assert max(allocations, default=0) <= prefix
        query = ids + [prefix]
        (hit,) = manager.probe_serial_exact(
            query,
            extra_hash=0,
            max_prefix_tokens=prefix,
            capacity=capacity,
            chunk_size=512,
        )
        stored = manager._exact_cache[hit.key]
        assert list(stored.token_ids) == ids
        (immutable,) = stored.prompt_cache
        _rows(immutable, prefix)
        _equivalent(immutable, control)
        allocations.clear()
        live = manager.restore_serial_exact(hit, query, extra_hash=0, capacity=capacity)
        (active,) = live
        _rows(active, capacity)
        assert max(allocations, default=0) <= capacity
        _equivalent(active, control)
        common.maybe_quantize_kv_cache(
            live, 0, 64, 4, "turboquant", max_kv_size=floor, kv_prealloc_tokens=floor
        )
        common.maybe_preallocate_kv_cache(live, floor)
        # A large admission is valid for its request. Repeated retirement must
        # return to the configured floor, including when that admission was larger.
        for width in (3, 13):
            _append(active, width)
            _append(control, width)
            slot = common.PromptCacheState()
            tokens = list(range(active.offset))
            slot.update(tokens, live)
            assert slot.token_ids == tokens
            _rows(
                active,
                ((active.offset + active.cache_step - 1) // active.cache_step)
                * active.cache_step,
            )
            (active,) = _restore_live_prefix(slot, active.offset, None)
            for count in (1, 129):
                _append(active, count)
                _append(control, count)
                _rows(active, floor)
                _equivalent(active, control)
            _rows(immutable, prefix)
            _equivalent(immutable, cache)
