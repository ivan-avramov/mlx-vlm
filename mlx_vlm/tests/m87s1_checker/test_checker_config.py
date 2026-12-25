"""Checker (M87 s1): scope 6 and 8 refusal paths and telemetry accounting the implementer's tests skip.

Classes in each docstring: DEFECT / INVARIANT / NEW.
"""

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.models import cache as lm


@pytest.fixture
def serial_env(monkeypatch):
    for name in list(__import__("os").environ):
        if name.startswith("APC_") or name.startswith("MLX_VLM_APC"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APC_ENABLED", "1")
    monkeypatch.setenv("MLX_VLM_SERIAL_TEXT_APC", "1")
    monkeypatch.setenv("APC_DEFAULT_TENANT", "t")
    monkeypatch.setenv("APC_DISK_ENABLED", "0")
    return monkeypatch


@pytest.mark.parametrize(
    "name,value",
    [
        (
            "APC_CHECKPOINT_ENTRIES",
            "2",
        ),  # a value equal to today's default is still "set"
        ("APC_CHECKPOINT_ENTRIES", "9"),
        ("APC_EXACT_CACHE_ENTRIES", "3"),
        ("APC_MEMORY_MAX_GB", "8"),
        ("APC_MEMORY_RESERVE_GB", "1"),
        ("APC_MEMORY_RESERVE_GB", ""),  # set but empty
    ],
)
def test_every_capacity_env_refuses_naming_the_input(serial_env, name, value):
    """NEW (scope 6): each APC_* capacity input from the environment refuses at load, by name."""
    serial_env.setenv(name, value)
    with pytest.raises(Exception) as err:
        apc.from_env()
    assert name in str(err.value)


def test_batched_only_inputs_are_left_alone(serial_env):
    """INVARIANT (scope 6): inputs that shape only the batched block pool do not refuse."""
    serial_env.setenv("APC_NUM_BLOCKS", "64")
    assert apc.from_env() is not None


def test_runtime_override_equal_to_its_default_counts_as_unset(serial_env):
    """AMENDED in delivery 2 to spec v0.3.1 scope 6 (was: refuse even when equal to the default,
    which the designer declined as D3). INVARIANT: an override equal to its default does not refuse.
    """
    mgr = apc.from_env(overrides={"enabled": True, "checkpoint_entries": 2})
    assert mgr is not None
    mgr.clear()


@pytest.mark.parametrize(
    "key,value",
    [("checkpoint_entries", 3), ("memory_max_gb", 8.0), ("memory_reserve_gb", 1.0)],
)
def test_runtime_override_that_differs_from_its_default_refuses(serial_env, key, value):
    """NEW (amended rule, other side): a non-default runtime override still refuses, naming the input."""
    with pytest.raises(Exception) as err:
        apc.from_env(overrides={"enabled": True, key: value})
    assert key in str(err.value)


@pytest.mark.parametrize("raw", ["0", "-1", "1.5", "two", "", "True", " "])
def test_max_hot_malformed_refuses_naming_the_input(serial_env, raw):
    """NEW (scope 6/interfaces): a malformed max_hot refuses and names the input."""
    with pytest.raises(serial.APCSerialConfigError) as err:
        serial.parse_max_hot(raw, "apc_max_hot")
    assert "apc_max_hot" in str(err.value)


@pytest.mark.parametrize("raw", ["0", "-3", "nan", "inf", "x", "", "False"])
def test_memory_limit_malformed_refuses(raw):
    """NEW (scope 6): non-positive, non-finite or non-numeric thresholds refuse."""
    with pytest.raises(serial.APCSerialConfigError):
        serial.parse_memory_limit_gb(raw)


def test_from_env_refuses_a_malformed_env_knob_even_with_apc_disabled_path_off(
    serial_env,
):
    """INVARIANT: MLX_VLM_APC_MAX_HOT=0 refuses at load (from_env), not at first request."""
    serial_env.setenv("MLX_VLM_APC_MAX_HOT", "0")
    with pytest.raises(serial.APCSerialConfigError):
        apc.from_env()


def test_disk_refuses_for_turboquant_scheme_and_not_for_fp16(serial_env, tmp_path):
    """NEW (scope 8): the disk tier refuses when the resolved KV scheme is turboquant."""
    serial_env.setenv("APC_DISK_ENABLED", "1")
    serial_env.setenv("APC_DISK_PATH", str(tmp_path / "d"))
    serial_env.delenv("MLX_VLM_SERIAL_TEXT_APC")
    with pytest.raises(serial.APCDiskRefused):
        apc.from_env(
            kv_scheme={
                "kv_bits": 4,
                "kv_quant_scheme": "turboquant",
                "kv_group_size": 64,
            }
        )
    mgr = apc.from_env(kv_scheme={"kv_bits": None})
    assert mgr is not None
    mgr.clear()


@pytest.mark.parametrize(
    "name,value",
    [("MLX_VLM_TQ4_ATTENTION", "m72_v1"), ("MLX_VLM_TQ4_EXACT_VERIFY_BELOW", "65536")],
)
def test_disk_refuses_for_tq4_settings(serial_env, tmp_path, name, value):
    """NEW (scope 8, T5): a TQ4 attention mode or tq4_exact_verify_below refuses the disk tier."""
    serial_env.setenv("APC_DISK_ENABLED", "1")
    serial_env.setenv("APC_DISK_PATH", str(tmp_path / "d"))
    serial_env.delenv("MLX_VLM_SERIAL_TEXT_APC")
    serial_env.setenv(name, value)
    with pytest.raises(serial.APCDiskRefused):
        apc.from_env(kv_scheme={"kv_bits": None})


def test_neutral_tq4_values_do_not_refuse_disk(serial_env, tmp_path):
    """INVARIANT (scope 8): the CLI's neutral 'off' values (always written) do not refuse the disk."""
    serial_env.setenv("APC_DISK_ENABLED", "1")
    serial_env.setenv("APC_DISK_PATH", str(tmp_path / "d"))
    serial_env.delenv("MLX_VLM_SERIAL_TEXT_APC")
    serial_env.setenv("MLX_VLM_TQ4_ATTENTION", "off")
    serial_env.setenv("MLX_VLM_TQ4_EXACT_VERIFY_BELOW", "off")
    mgr = apc.from_env(kv_scheme={"kv_bits": None})
    assert mgr is not None
    mgr.clear()


def test_after_load_feasibility_refuses_a_threshold_below_weights_plus_floor_plus_reserve():
    """NEW (scope 6, interfaces: '20 GB with 20 GB weights refused after load')."""
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    gib = 1 << 30
    pool = serial.SerialSlotPool(
        manager,
        max_hot=2,
        limit_bytes=20 * gib,
        state_factory=PromptCacheState,
        baseline_bytes=20 * gib,
        floor_bytes=5 * gib,
        reserve_bytes=gib,
        reader=lambda: 0,
    )
    with pytest.raises(serial.APCSerialFeasibilityError):
        pool.check_feasible()
    ok = serial.SerialSlotPool(
        apc.APCManager(num_blocks=2, block_size=16),
        max_hot=2,
        limit_bytes=45 * gib,
        state_factory=PromptCacheState,
        baseline_bytes=20 * gib,
        floor_bytes=5 * gib,
        reserve_bytes=gib,
        reader=lambda: 0,
    )
    ok.check_feasible()
    assert ok.health()["warm_budget_bytes"] == 45 * gib - 20 * gib - 5 * gib - gib


@pytest.mark.parametrize(
    "scheme",
    [{"kv_bits": None}, {"kv_bits": 8}, {"kv_bits": 4, "kv_quant_scheme": "uniform"}],
    ids=["fp16", "uniform8", "uniform4"],
)
def test_disk_is_refused_whenever_the_serial_path_is_requested_on_any_layout(
    serial_env, tmp_path, scheme
):
    """NEW (delivery 3, spec v0.3.2 scope 8): serial path requested + disk enabled refuses for every layout."""
    serial_env.setenv("APC_DISK_ENABLED", "1")
    serial_env.setenv("APC_DISK_PATH", str(tmp_path / "d"))
    with pytest.raises(serial.APCDiskRefused):
        apc.from_env(kv_scheme=scheme)


def test_duplicate_bytes_counts_interior_prefixes_of_hot_chats_not_parked_entries():
    """NEW (scope 7): duplicate_bytes = interior checkpoints whose tokens prefix a hot slot; a
    parked entry is never a duplicate; hot/warm bytes are disjoint.

    Changed (M87 s2, scope 1: "a chat holds its KV once"; captures are rewind points): the
    capture at 32 is a point on the hot record, so nothing duplicates; one KV backing per record.
    """
    mx_stream = mx.cpu
    with mx.stream(mx_stream):
        manager = apc.APCManager(num_blocks=2, block_size=16)
        manager._working_set_bytes = None
        pool = serial.SerialSlotPool(
            manager,
            max_hot=2,
            limit_bytes=1 << 40,
            state_factory=PromptCacheState,
            baseline_bytes=0,
            reserve_bytes=0,
            floor_bytes=0,
            reader=lambda: 0,
        )

        def layers(n):
            kv = lm.PreallocKVCache(2048)
            x = mx.ones((1, 1, n, 32), dtype=mx.float16)
            kv.update_and_fetch(x, x)
            mx.eval(kv.state)
            return [kv]

        tokens = list(range(1000, 1064))
        state = PromptCacheState(rewind_enabled=True)
        state.update(tokens, layers(64))
        state.serial_apc_hash = 11
        pool.begin_request(None)
        pool.lease = serial.SerialLease(
            slot=serial.ChatRecord(state), route="live", written=True, extra_hash=11
        )
        pool.end_request(True)
        (hot,) = pool.records
        pool.lease = serial.SerialLease(slot=hot, route="live", written=True)
        assert pool.capture(32, layers(32), "interval")
        pool.lease = None
        other = PromptCacheState(rewind_enabled=True)
        other.update(list(range(2000, 2040)), layers(40))
        parked = serial.ChatRecord(other, extra_hash=11, last_used=pool._next_tick())
        pool.records.append(parked)
        assert pool._compacted(parked, release=True)
        snap = pool.snapshot()
        assert sorted(hot.points) == [32, 64]  # points, no KV of their own
        assert snap["duplicate_bytes"] == snap["warm_interior_bytes"] == 0
        assert snap["warm_parked_bytes"] > 0 and snap["hot_count"] == 1
        assert snap["kv_backings"] == snap["record_count"] == 2
