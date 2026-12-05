"""Native session retirement at the step-rounded copy threshold."""

# Fork: exercise the native preallocation floor through turn retirement.
import mlx.core as mx
import pytest

from mlx_vlm.generate import common
from mlx_vlm.models.cache import PreallocKVCache


@pytest.fixture(autouse=True)
def _cpu_retirement(monkeypatch):
    monkeypatch.setattr(common, "_SESSION_SHRINK_ON_RETIRE", True)
    with mx.stream(mx.cpu):
        yield


class _InheritedCache(PreallocKVCache):
    pass


def _filled_cache(capacity, offset, floor, cache_type=PreallocKVCache):
    cache = cache_type(prealloc_tokens=floor)
    positions = mx.arange(capacity)
    keys = (positions % 997).astype(mx.float16).reshape(1, 1, -1, 1)
    values = -(positions % 991 + 1).astype(mx.float16).reshape(1, 1, -1, 1)
    cache.update_and_fetch(keys, values)
    mx.eval(cache.keys, cache.values)
    cache.trim(capacity - offset)
    assert cache.keys.shape[2] == cache.values.shape[2] == capacity
    return cache, (keys[:, :, :offset], values[:, :, :offset])


def _retire(cache):
    state = common.PromptCacheState()
    ids = list(range(cache.offset))
    state.update(ids, [cache])
    assert state.cache[0] is cache
    assert state.find_prefix_length(ids + [-1]) == len(ids)


def _assert_prefix(cache, expected):
    keys, values = expected
    assert cache.offset == keys.shape[2]
    assert mx.array_equal(cache.keys[:, :, : cache.offset], keys).item()
    assert mx.array_equal(cache.values[:, :, : cache.offset], values).item()


def _append_and_check(cache, expected):
    keys, values = expected
    new_key = mx.full((1, 1, 1, 1), 1200, dtype=mx.float16)
    new_value = -new_key
    cache.update_and_fetch(new_key, new_value)
    _assert_prefix(
        cache,
        (
            mx.concatenate([keys, new_key], axis=2),
            mx.concatenate([values, new_value], axis=2),
        ),
    )


@pytest.mark.parametrize(
    "capacity,offset,floor,cache_type",
    [
        pytest.param(262144, 259093, 262144, PreallocKVCache, id="measured-256k"),
        # Raw slack is exactly 1/32. Only 256 of the 264 slots are releasable.
        # The configured floor also differs from the actual capacity.
        pytest.param(8448, 8184, 8192, _InheritedCache, id="step-rounded"),
    ],
)
def test_retirement_keeps_buffers(capacity, offset, floor, cache_type):
    cache, expected = _filled_cache(capacity, offset, floor, cache_type)
    keys, values = cache.keys, cache.values
    _retire(cache)
    _assert_prefix(cache, expected)
    assert (cache.keys is keys, cache.values is values) == (True, True)
    assert cache.prealloc_tokens == floor
    assert cache._needs_refloor is False
    _append_and_check(cache, expected)
    assert (cache.keys is keys, cache.values is values) == (True, True)
    assert cache.keys.shape[2] == cache.values.shape[2] == capacity


def test_exact_threshold_shrinks_then_refloors():
    # The next append still fits in the rounded target, so growth to 8192
    # specifically exercises re-flooring.
    cache, expected = _filled_cache(8192, 7935, 8192)
    _retire(cache)
    _assert_prefix(cache, expected)
    assert cache.keys.shape[2] == cache.values.shape[2] == 7936
    assert cache._needs_refloor is True
    _append_and_check(cache, expected)
    assert cache.keys.shape[2] == cache.values.shape[2] == 8192
    assert cache._needs_refloor is False


def test_explicit_shrink_reclaims_small_tail():
    cache, expected = _filled_cache(8448, 8184, 8448)
    before, after = cache.shrink_to_offset()
    assert (before, after) == (8448 * 4, 8192 * 4)
    assert cache.keys.shape[2] == cache.values.shape[2] == 8192
    assert cache._needs_refloor is True
    _assert_prefix(cache, expected)


def test_retirement_restores_raised_floor_on_next_append():
    cache, expected = _filled_cache(8448, 8184, 8448)
    layers = [cache]
    common.maybe_preallocate_kv_cache(layers, 16384)
    assert layers[0] is cache
    assert cache.prealloc_tokens == 16384
    assert cache.keys.shape[2] == cache.values.shape[2] == 8448
    assert cache._needs_refloor is False
    _retire(cache)
    assert cache.keys.shape[2] == cache.values.shape[2] == 8192
    assert cache._needs_refloor is True
    _assert_prefix(cache, expected)
    _append_and_check(cache, expected)
    assert cache.keys.shape[2] == cache.values.shape[2] == 16384
    assert cache._needs_refloor is False


def test_retirement_calls_native_override_without_arguments():
    class CustomCache(PreallocKVCache):
        shrink_calls = 0

        def shrink_to_offset(self):
            self.shrink_calls += 1
            return super().shrink_to_offset()

    cache, expected = _filled_cache(8448, 8184, 8448, CustomCache)
    _retire(cache)
    assert cache.shrink_calls == 1
    assert cache.keys.shape[2] == cache.values.shape[2] == 8192
    _assert_prefix(cache, expected)


def test_no_floor_retirement_reclaims_small_tail():
    cache, expected = _filled_cache(8448, 8184, 0)
    _retire(cache)
    assert cache.keys.shape[2] == cache.values.shape[2] == 8192
    assert cache._needs_refloor is False
    _assert_prefix(cache, expected)
    _append_and_check(cache, expected)
    assert cache.keys.shape[2] == cache.values.shape[2] == 8192
