"""Frozen CPU contracts for native serial APC allocation-first admission.

Reader and cache payload fakes keep these tests independent of machine pressure.
The selector, coordinator, leasing, eviction and byte accounting remain real.
"""

import importlib
import subprocess
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm.apc_coordinator import APCCoordinator
from mlx_vlm.models.cache import ArraysCache, CacheMemory, PreallocKVCache

dispatch = importlib.import_module("mlx_vlm.generate.dispatch")
coord_module = importlib.import_module("mlx_vlm.apc_coordinator")


class Payload:
    def __init__(self, boundary, size=20):
        self.offset = boundary
        self.nbytes = size
        self.rows = tuple(range(boundary))


class Slot:
    def __init__(self, tokens, *, scope=7):
        self.token_ids = list(tokens)
        self.cache = [Payload(len(tokens))] if tokens else None
        self.serial_apc_hash = scope
        self.clears = 0

    def find_prefix_length(self, tokens, *, video_timing):
        for i, (left, right) in enumerate(zip(self.token_ids, tokens)):
            if left != right:
                return i
        return min(len(self.token_ids), len(tokens))

    def clear(self):
        self.cache = None
        self.token_ids = []
        self.clears += 1


@pytest.fixture
def rig(monkeypatch):
    readings = SimpleNamespace(primary=0, fallback=10000, active=0, cached=0)
    events = []
    monkeypatch.setattr(apc, "_metal_working_set_bytes", lambda: 10000)
    monkeypatch.setattr(mx, "get_active_memory", lambda: readings.active)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: readings.cached)
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("clear_allocator"))

    def primary():
        events.append(("primary", manager.stats.memory_evictions))
        return readings.primary

    def fallback():
        events.append(("vm_stat", manager.stats.memory_evictions))
        return readings.fallback

    monkeypatch.setattr(apc, "_free_ram_bytes", primary)
    monkeypatch.setattr(apc, "_psutil_available_bytes", primary, raising=False)
    monkeypatch.setattr(apc, "_vm_stat_available_bytes", fallback, raising=False)
    monkeypatch.setattr(
        apc, "serial_cache_boundary", lambda layers: layers[0].offset if layers else 0
    )

    def components(layers, count, **kwargs):
        return [
            CacheMemory(source_bytes=layer.nbytes, bytes_per_token=1)
            for layer in layers or ()
        ]

    monkeypatch.setattr(coord_module, "cache_memory_components", components)
    monkeypatch.setattr(dispatch, "cache_memory_components", components)
    manager = apc.APCManager(num_blocks=3, block_size=4)
    manager.memory_max_bytes = 1000
    manager.memory_reserve_bytes = 10
    manager.memory_plan.components = [CacheMemory(source_bytes=20, bytes_per_token=1)]
    coordinator = object.__new__(APCCoordinator)
    coordinator.manager = manager
    clones = []

    def clone(layers, *, min_capacity_tokens):
        source = layers[0]
        clones.append((source.offset, min_capacity_tokens, set(manager._exact_leases)))
        return [Payload(source.offset, min_capacity_tokens)]

    monkeypatch.setattr(apc, "_clone_prompt_cache_for_apc", clone)
    return SimpleNamespace(
        manager=manager,
        coordinator=coordinator,
        readings=readings,
        events=events,
        clones=clones,
        clone=clone,
    )


def save(rig, key, tokens, *, size=20, scope=7, required=100):
    entry = apc.APCExactCacheEntry(tuple(tokens), scope, [Payload(len(tokens), size)])
    rig.manager._exact_cache[key] = entry
    return apc.APCExactCandidate(key, id(entry), len(tokens), required)


def select(rig, state, tokens, *, allocation_first=False, **kwargs):
    options = dict(
        extra_hash=7,
        maximum=len(tokens) - 1,
        capacity=64,
        chunk_size=4,
        suffix_is_text_only=lambda boundary: True,
        prime_rope=lambda: True,
        request_id="frozen-native-allocation",
    )
    options.update(kwargs)
    if allocation_first:
        options["allocation_first"] = True
    return dispatch._select_serial_prefix(rig.coordinator, state, tokens, **options)


def restore(rig, hit, tokens, *, allocation_first=True):
    options = dict(extra_hash=7, capacity=64)
    if allocation_first:
        options["allocation_first"] = True
    return rig.coordinator.restore_serial_exact(hit, tokens, **options)


@pytest.mark.parametrize("route", ["stock", "packed"])
def test_stock_and_packed_policy_keep_host_guard(rig, route):
    # Packed callers continue to use the host estimate for admission.
    save(rig, 1, range(8))
    with pytest.raises(apc.APCColdCapacityError):
        select(rig, Slot([90, 91]), list(range(10)))
    assert not rig.clones
    assert not any(
        event[0] == "vm_stat" for event in rig.events if isinstance(event, tuple)
    )


def test_longest_safe_match_gets_one_direct_restore_after_live_release(
    rig, monkeypatch
):
    state = Slot([90, 91])
    short = save(rig, 1, range(4))
    longest = save(rig, 2, range(8))
    save(rig, 3, range(9))
    attempts = []
    original = rig.coordinator.restore_serial_exact

    def tracked(hit, tokens, **kwargs):
        assert state.cache is None
        attempts.append((hit.prefix_len, kwargs.get("allocation_first", False)))
        return original(hit, tokens, **kwargs)

    monkeypatch.setattr(rig.coordinator, "restore_serial_exact", tracked)
    restored, boundary = select(
        rig,
        state,
        list(range(10)),
        allocation_first=True,
        suffix_is_text_only=lambda boundary: boundary != 9,
    )
    assert boundary == 8
    assert restored[0].offset == 8
    assert restored[0].rows == tuple(range(8))
    assert list(range(10))[boundary:] == [8, 9]
    assert attempts == [(8, True)]
    assert rig.clones == [(8, 64, {longest.version})]
    assert short.key in rig.manager._exact_cache
    assert not rig.manager._exact_leases


def test_failed_direct_restore_retains_guarded_shorter_fallback(rig, monkeypatch):
    save(rig, 1, range(4))
    save(rig, 2, range(8))
    attempts = []
    original = rig.coordinator.restore_serial_exact

    def tracked(hit, tokens, **kwargs):
        attempts.append((hit.prefix_len, kwargs.get("allocation_first", False)))
        return original(hit, tokens, **kwargs)

    def fail_longest(layers, **kwargs):
        if layers[0].offset == 8:
            rig.readings.primary = 10000
            raise MemoryError("simulated allocator refusal")
        return rig.clone(layers, **kwargs)

    monkeypatch.setattr(rig.coordinator, "restore_serial_exact", tracked)
    monkeypatch.setattr(apc, "_clone_prompt_cache_for_apc", fail_longest)
    restored, boundary = select(rig, Slot([90]), list(range(10)), allocation_first=True)
    assert boundary == restored[0].offset == 4
    assert attempts == [(8, True), (4, False)]
    assert not rig.manager._exact_leases


def test_failed_direct_restore_does_not_make_second_unconditional_attempt(
    rig, monkeypatch
):
    save(rig, 1, range(4))
    save(rig, 2, range(8))
    clones = []

    def refuse(layers, **kwargs):
        clones.append(layers[0].offset)
        raise MemoryError("simulated allocation failure")

    cold_flags = []
    original = rig.manager.prepare_serial_cold

    def cold(required, **kwargs):
        cold_flags.append(kwargs.get("allocation_first", False))
        return original(required, **kwargs)

    monkeypatch.setattr(apc, "_clone_prompt_cache_for_apc", refuse)
    monkeypatch.setattr(rig.manager, "prepare_serial_cold", cold)
    with pytest.raises(apc.APCColdCapacityError):
        select(rig, Slot([90]), list(range(10)), allocation_first=True)
    assert clones == [8]
    assert cold_flags == [False]
    assert not rig.manager._exact_leases


def test_no_match_known_native_switch_can_admit_cold_with_stale_host(rig):
    assert select(rig, Slot([90]), list(range(10)), allocation_first=True) == (None, 0)
    assert not rig.clones


def test_structural_live_prefix_does_not_become_allocation_first_switch(rig):
    save(rig, 1, range(8))
    with pytest.raises(apc.APCColdCapacityError):
        select(rig, Slot([0, 1, 2]), list(range(10)), allocation_first=True)
    assert not rig.clones


@pytest.mark.parametrize("case", ["initial", "unknown-layout", "unknown-charge"])
def test_no_eligible_native_switch_keeps_stock_cold_guard(rig, case):
    state = Slot([] if case == "initial" else [90])
    if case == "unknown-layout":
        rig.manager.memory_plan.components = []
    elif case == "unknown-charge":
        rig.manager.memory_plan.components = [CacheMemory(source_bytes=20)]
    with pytest.raises((apc.APCAdmissionError, apc.APCColdCapacityError)):
        select(rig, state, list(range(10)), allocation_first=True)
    assert not rig.clones


def test_scope_and_boundary_validation_survive_direct_policy(rig):
    hit = save(rig, 1, range(8))
    assert (
        rig.coordinator.restore_serial_exact(
            hit, list(range(10)), extra_hash=8, capacity=64, allocation_first=True
        )
        is None
    )
    assert restore(rig, hit, [90] * 10) is None
    stale = apc.APCExactCandidate(
        hit.key, hit.version + 1, hit.prefix_len, hit.required_bytes
    )
    assert restore(rig, stale, list(range(10))) is None
    assert not rig.clones
    assert not rig.manager._exact_leases


@pytest.mark.parametrize("failure", ["allocator", "boundary"])
def test_direct_restore_failure_releases_source_lease(rig, monkeypatch, failure):
    hit = save(rig, 1, range(8))

    def bad_clone(layers, **kwargs):
        assert hit.version in rig.manager._exact_leases
        if failure == "allocator":
            raise RuntimeError("simulated allocator refusal")
        return [Payload(7)]

    monkeypatch.setattr(apc, "_clone_prompt_cache_for_apc", bad_clone)
    assert restore(rig, hit, list(range(10))) is None
    assert not rig.manager._exact_leases
    assert rig.manager._exact_cache[hit.key].token_ids == tuple(range(8))
    assert rig.manager.stats.exact_hits == 0


def test_fresh_primary_funds_restore_without_vm_stat_or_eviction(rig):
    rig.readings.primary = 200
    hit = save(rig, 1, range(8), required=100)
    save(rig, 2, [90])
    assert restore(rig, hit, list(range(10))) is not None
    assert rig.manager.stats.memory_evictions == 0
    assert not any(
        event[0] == "vm_stat" for event in rig.events if isinstance(event, tuple)
    )


def test_reclaimable_allocator_bytes_fund_restore_before_eviction(rig):
    rig.readings.cached = 200
    hit = save(rig, 1, range(8), required=100)
    save(rig, 2, [90])
    assert restore(rig, hit, list(range(10))) is not None
    assert rig.manager.stats.memory_evictions == 0


def test_fresh_fallback_prevents_stale_primary_eviction_and_second_veto(rig):
    hit = save(rig, 1, range(8), required=100)
    save(rig, 2, [90])
    assert restore(rig, hit, list(range(10))) is not None
    assert rig.manager.stats.memory_evictions == 0
    assert [
        event
        for event in rig.events
        if isinstance(event, tuple) and event[0] == "vm_stat"
    ] == [("vm_stat", 0)]
    assert len(rig.clones) == 1


def test_each_of_two_individual_evictions_refreshes_primary_and_fallback(
    rig, monkeypatch
):
    hit = save(rig, 1, range(8), required=100)
    first = save(rig, 2, [90], size=20)
    second = save(rig, 3, [91], size=20)
    keep = save(rig, 4, [92], size=20)
    snapshots = []

    def fallback():
        evictions = rig.manager.stats.memory_evictions
        snapshots.append((evictions, tuple(rig.manager._exact_cache)))
        rig.events.append(("vm_stat", evictions))
        return 200 if evictions == 2 else 0

    monkeypatch.setattr(apc, "_vm_stat_available_bytes", fallback)
    assert restore(rig, hit, list(range(10))) is not None
    assert snapshots == [
        (0, (hit.key, first.key, second.key, keep.key)),
        (1, (hit.key, second.key, keep.key)),
        (2, (hit.key, keep.key)),
    ]
    assert rig.manager.stats.memory_evictions == 2
    primary = [
        event
        for event in rig.events
        if isinstance(event, tuple) and event[0] == "primary"
    ]
    assert all(("primary", count) in primary for count in (0, 1, 2))
    assert not rig.manager._exact_leases


def test_exhausted_victims_do_not_veto_direct_restore_or_poll(rig):
    rig.readings.fallback = 0
    hit = save(rig, 1, range(8), required=100)
    victim = save(rig, 2, [90])
    assert restore(rig, hit, list(range(10))) is not None
    assert tuple(rig.manager._exact_cache) == (hit.key,)
    assert victim.key not in rig.manager._exact_cache
    assert [
        event
        for event in rig.events
        if isinstance(event, tuple) and event[0] == "vm_stat"
    ] == [("vm_stat", 0), ("vm_stat", 1)]


def test_missing_host_readings_are_unknown_and_do_not_evict(rig):
    rig.readings.primary = rig.readings.fallback = None
    hit = save(rig, 1, range(8), required=100)
    save(rig, 2, [90])
    assert restore(rig, hit, list(range(10))) is not None
    assert rig.manager.stats.memory_evictions == 0


def test_vm_stat_sample_includes_speculative_pages_and_is_bounded(monkeypatch):
    calls = []
    output = (
        "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
        "Pages free: 2.\nPages inactive: 3.\nPages speculative: 5.\n"
        "Pages active: 99.\nPages wired down: 99.\n"
    )

    def check_output(command, **kwargs):
        calls.append((command, kwargs))
        return output if kwargs.get("text") else output.encode()

    def run(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=check_output(command, **kwargs))

    monkeypatch.setattr(subprocess, "check_output", check_output)
    monkeypatch.setattr(subprocess, "run", run)
    assert apc._vm_stat_available_bytes() == 10 * 4096
    assert len(calls) == 1
    command, options = calls[0]
    assert command == ["/usr/bin/vm_stat"]
    assert options["timeout"] == 0.050


@pytest.mark.parametrize("limit", ["metal", "resident"])
def test_direct_cold_admission_keeps_hard_limits(rig, limit):
    if limit == "metal":
        rig.manager._working_set_bytes = 100
    else:
        leased = save(rig, 1, [90], size=20)
        rig.manager._exact_leases.add(leased.version)
        rig.manager.memory_max_bytes = 10
    assert not rig.manager.prepare_serial_cold(100, allocation_first=True)
    assert not rig.clones


@pytest.mark.parametrize("limit", ["metal", "resident"])
def test_direct_restore_still_refuses_hard_limits_before_clone(rig, limit):
    hit = save(rig, 1, range(8), required=100)
    if limit == "metal":
        rig.manager._working_set_bytes = 100
    else:
        rig.manager.memory_max_bytes = 10
    assert restore(rig, hit, list(range(10))) is None
    assert not rig.clones
    assert hit.key in rig.manager._exact_cache
    assert not rig.manager._exact_leases


def test_lru_eviction_preserves_all_leases_and_block_free_list(rig):
    rig.readings.fallback = 0
    hit = save(rig, 1, range(8), required=100)
    leased = save(rig, 2, [80], size=20)
    rig.manager._exact_leases.add(leased.version)
    save(rig, 3, [90], size=20)
    idle, busy, empty = rig.manager.pool
    rig.manager._free_remove(busy)
    for block, key in ((idle, 100), (busy, 101)):
        block.block_hash = key
        block.token_ids = (key,)
        block.set_kv([SimpleNamespace(nbytes=20)], [])
        rig.manager.hash_table[key] = block
    busy.ref_cnt = 1
    assert restore(rig, hit, list(range(10))) is not None
    assert tuple(rig.manager._exact_cache) == (leased.key, hit.key)
    assert rig.manager._exact_leases == {leased.version}
    assert busy.block_hash == 101 and busy.resident_bytes() == 20
    assert idle.block_hash is None and idle.resident_bytes() == 0
    assert rig.manager.hash_table == {101: busy}
    linked = []
    block = rig.manager._free_head
    while block is not None:
        assert all(block is not old for old in linked)
        linked.append(block)
        block = block.next
    assert len(linked) == 2
    assert any(block is idle for block in linked)
    assert any(block is empty for block in linked)
    assert rig.manager.resident_bytes() == 60


def native_cache(*, key_dtype=mx.float16, value_dtype=mx.float16, floor=256):
    """Populate the real native class using tiny CPU inputs."""
    with mx.stream(mx.cpu):
        layer = PreallocKVCache(prealloc_tokens=floor)
        layer.update_and_fetch(
            mx.zeros((1, 1, 3, 2), dtype=key_dtype),
            mx.zeros((1, 1, 3, 2), dtype=value_dtype),
        )
    return layer


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=["fp16", "bf16"])
def test_native_eligibility_accepts_populated_sixteen_bit_exact_floor(dtype):
    layer = native_cache(key_dtype=dtype, value_dtype=dtype)
    assert type(layer) is PreallocKVCache
    assert layer.keys.dtype == layer.values.dtype == dtype
    assert layer.keys.shape[2] == layer.values.shape[2] == 256
    assert dispatch._has_native_serial_preallocation([layer], 256)


@pytest.mark.parametrize("wide_side", ["keys", "values", "both"])
def test_native_eligibility_rejects_fp32_on_either_side(wide_side):
    layer = native_cache(
        key_dtype=mx.float32 if wide_side in ("keys", "both") else mx.float16,
        value_dtype=mx.float32 if wide_side in ("values", "both") else mx.float16,
    )
    assert not dispatch._has_native_serial_preallocation([layer], 256)


@pytest.mark.parametrize("missing", ["keys", "values", "both"])
def test_native_eligibility_rejects_missing_arrays(missing):
    layer = native_cache()
    if missing in ("keys", "both"):
        layer.keys = None
    if missing in ("values", "both"):
        layer.values = None
    assert not dispatch._has_native_serial_preallocation([layer], 256)


def test_native_eligibility_rejects_empty_arrays():
    layer = PreallocKVCache(prealloc_tokens=256)
    with mx.stream(mx.cpu):
        layer.keys = mx.zeros((1, 1, 0, 2), dtype=mx.float16)
        layer.values = mx.zeros((1, 1, 0, 2), dtype=mx.float16)
    assert not dispatch._has_native_serial_preallocation([layer], 256)


@pytest.mark.parametrize("floor", [0, 128, 512])
def test_native_eligibility_rejects_mismatched_configured_floor(floor):
    layer = native_cache()
    layer.prealloc_tokens = floor
    assert not dispatch._has_native_serial_preallocation([layer], 256)


def test_native_eligibility_rejects_recurrent_only_cache():
    assert not dispatch._has_native_serial_preallocation([ArraysCache(2)], 256)


def test_native_eligibility_rejects_unsupported_mixed_cache():
    unsupported = SimpleNamespace(offset=3, prealloc_tokens=256)
    assert not dispatch._has_native_serial_preallocation(
        [native_cache(), unsupported], 256
    )
