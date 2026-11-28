"""An unaligned per-request reservation buys one step, without changing the next floor."""

import mlx.core as mx

from mlx_vlm import apc, turboquant
from mlx_vlm.generate import common
from mlx_vlm.generate.dispatch import _restore_live_prefix


def test_unaligned_packed_restore_rounds_once_then_refloors(monkeypatch):
    floor, requested, prefix = 4096, 4097, 3584
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setenv("KV_PREALLOC_TOKENS", str(floor))
    monkeypatch.setattr(common, "_SESSION_SHRINK_ON_RETIRE", True)
    with mx.stream(mx.cpu):
        leaf = turboquant.TurboQuantKVCache(4, prealloc_tokens=floor, max_kv_size=floor)
        keys = mx.ones((1, 1, prefix, 32), dtype=mx.float16)
        leaf.update_and_fetch(keys, -keys)
        manager = apc.APCManager(num_blocks=2, block_size=16)
        monkeypatch.setattr(manager, "_memory_headroom", lambda: 64 << 30)
        ids = tuple(range(prefix))
        assert manager.store_exact_cache(ids, [leaf], serial_root=True)
        query = ids + (prefix,)
        (hit,) = manager.probe_serial_exact(
            query,
            extra_hash=0,
            max_prefix_tokens=prefix,
            capacity=requested,
            chunk_size=512,
        )
        allocated = []
        allocate = turboquant._allocate_state_like

        def observed(state, size):
            allocated.append(size)
            return allocate(state, size)

        monkeypatch.setattr(turboquant, "_allocate_state_like", observed)
        cache = manager.restore_serial_exact(
            hit, query, extra_hash=0, capacity=requested
        )
        (active,) = cache
        step = active.cache_step
        expected = (requested + step - 1) // step * step
        assert step == 256 and expected == 4352
        assert [
            turboquant._state_length(state) for state in (active.keys, active.values)
        ] == [expected, expected]
        assert max(allocated, default=0) <= expected
        common.maybe_preallocate_kv_cache(cache, floor)
        slot = common.PromptCacheState()
        slot.update(list(ids), cache)
        (resumed,) = _restore_live_prefix(slot, prefix, None)
        resumed.update_and_fetch(keys[:, :, :1], -keys[:, :, :1])
        assert [
            turboquant._state_length(state) for state in (resumed.keys, resumed.values)
        ] == [floor, floor]
