"""M87 stage 1, scopes 6 and 8: knobs, refusals, feasibility, disk; health and reset."""

import asyncio
import importlib
import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.server import generation
from mlx_vlm.server.runtime_config import RuntimeConfig

SERIAL_ENV = {
    "APC_ENABLED": "1",
    "MLX_VLM_SERIAL_TEXT_APC": "1",
    "APC_DEFAULT_TENANT": "owner",
    "APC_DISK_ENABLED": "0",
}
CAPACITY = (
    "APC_CHECKPOINT_ENTRIES",
    "APC_EXACT_CACHE_ENTRIES",
    "APC_MEMORY_MAX_GB",
    "APC_MEMORY_RESERVE_GB",
)


@pytest.fixture
def env(monkeypatch):
    for name in CAPACITY + (serial.MAX_HOT_ENV, serial.MEMORY_LIMIT_ENV):
        monkeypatch.delenv(name, raising=False)
    for name in ("MLX_VLM_TQ4_ATTENTION", "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"):
        monkeypatch.delenv(name, raising=False)
    for name, value in SERIAL_ENV.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


# ---------------------------------------------------------------------------
# Scope 6: the two knobs
# ---------------------------------------------------------------------------


def test_knob_defaults_and_values(env):
    assert serial.read_serial_inputs() == serial.SerialInputs(2, None)
    env.setenv(serial.MAX_HOT_ENV, "3")
    env.setenv(serial.MEMORY_LIMIT_ENV, "45")
    assert serial.read_serial_inputs() == serial.SerialInputs(3, 45.0)
    env.setenv(serial.MAX_HOT_ENV, "1")  # a one-slot shape is valid
    assert serial.read_serial_inputs().max_hot == 1


@pytest.mark.parametrize("raw", ["0", "-1", "x", "1.5", "", "2 hot"])
def test_malformed_max_hot_refuses_at_load_naming_the_input(env, raw):
    env.setenv(serial.MAX_HOT_ENV, raw)
    with pytest.raises(serial.APCSerialConfigError) as error:
        apc.from_env()
    assert "apc_max_hot" in str(error.value)
    assert serial.MAX_HOT_ENV in error.value.input_name


@pytest.mark.parametrize("raw", ["0", "-2", "nan", "inf", "abc", ""])
def test_malformed_memory_limit_refuses_at_load_naming_the_input(env, raw):
    env.setenv(serial.MEMORY_LIMIT_ENV, raw)
    with pytest.raises(serial.APCSerialConfigError) as error:
        apc.from_env()
    assert "apc_memory_limit_gb" in str(error.value)


@pytest.mark.parametrize("value", [True, 0, -3, 2.5])
def test_parse_max_hot_rejects_non_integers(value):
    with pytest.raises(serial.APCSerialConfigError):
        serial.parse_max_hot(value)


@pytest.mark.parametrize("name", CAPACITY)
def test_capacity_inputs_from_the_environment_refuse(env, name):
    env.setenv(name, "4")
    with pytest.raises(serial.APCSerialConfigError) as error:
        apc.from_env()
    assert error.value.input_name == name and name in str(error.value)


@pytest.mark.parametrize(
    "key,value",
    [("checkpoint_entries", 4), ("memory_max_gb", 2.0), ("memory_reserve_gb", 1.0)],
)
def test_capacity_runtime_overrides_refuse(env, key, value):
    overrides = RuntimeConfig.from_env().apc_overrides()
    overrides[key] = value
    with pytest.raises(serial.APCSerialConfigError) as error:
        apc.from_env(overrides=overrides)
    assert error.value.input_name == f"apc_{key}"


def test_default_overrides_and_the_serial_path_off_do_not_refuse(env):
    manager = apc.from_env(overrides=RuntimeConfig.from_env().apc_overrides())
    assert manager is not None
    env.setenv("MLX_VLM_SERIAL_TEXT_APC", "0")
    env.setenv("APC_CHECKPOINT_ENTRIES", "4")
    assert apc.from_env() is not None  # batched / legacy APC unchanged


def test_batched_only_inputs_are_listed_and_left_alone(env):
    assert set(serial.APC_BATCHED_ONLY_INPUTS) >= {"APC_NUM_BLOCKS"}
    assert not set(serial.APC_BATCHED_ONLY_INPUTS) & set(CAPACITY)
    env.setenv("APC_NUM_BLOCKS", "64")
    assert apc.from_env() is not None


def _run_cli(monkeypatch, *extra, environ=None):
    from mlx_vlm.server import cli

    monkeypatch.setattr(sys, "argv", ["mlx_vlm.server", "--port", "8080", *extra])
    with (
        patch.dict(os.environ),
        patch.object(cli.uvicorn, "run"),
        patch.object(cli, "_configure_session_manager"),
    ):
        for key in (serial.MAX_HOT_ENV, serial.MEMORY_LIMIT_ENV):
            os.environ.pop(key, None)
        for key in ("APC_ENABLED", "MLX_VLM_SERIAL_TEXT_APC"):
            os.environ.pop(key, None)
        os.environ.update(environ or {})
        cli.main()
        return dict(os.environ)


def test_cli_flags_write_the_environment(monkeypatch):
    env = _run_cli(monkeypatch, "--apc-max-hot", "3", "--apc-memory-limit-gb", "45")
    assert env[serial.MAX_HOT_ENV] == "3"
    assert env[serial.MEMORY_LIMIT_ENV] == "45"
    env = _run_cli(monkeypatch)
    assert serial.MAX_HOT_ENV not in env and serial.MEMORY_LIMIT_ENV not in env


@pytest.mark.parametrize(
    "flag,value", [("--apc-max-hot", "0"), ("--apc-memory-limit-gb", "x")]
)
def test_cli_malformed_flags_refuse_naming_the_flag(monkeypatch, capsys, flag, value):
    # Scope 6 (v0.3.2): validated when the serial path is requested.
    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, flag, value, environ=SERIAL_ENV)
    assert flag in capsys.readouterr().err


# Scope 6 (v0.3.2, Sol 12): other serving modes ignore the two knobs.  This
# replaces the candidate's CLI test above, which asserted a refusal with no
# serial path requested (the old, superseded behaviour).
OFF_PATH_ENVS = {
    "apc_off": {"APC_ENABLED": "0", "MLX_VLM_SERIAL_TEXT_APC": "1"},
    "batched_only": {"APC_ENABLED": "1", "MLX_VLM_SERIAL_TEXT_APC": "0"},
    "apc_off_serial_unset": {},
}


@pytest.mark.parametrize("mode", sorted(OFF_PATH_ENVS))
@pytest.mark.parametrize(
    "flag,value", [("--apc-max-hot", "0"), ("--apc-memory-limit-gb", "x")]
)
def test_cli_off_the_serial_path_starts_with_a_malformed_knob(
    monkeypatch, mode, flag, value
):
    # cli.main() returns (uvicorn.run is patched): the worker starts.
    env = _run_cli(monkeypatch, flag, value, environ=OFF_PATH_ENVS[mode])
    knob = serial.MAX_HOT_ENV if flag == "--apc-max-hot" else serial.MEMORY_LIMIT_ENV
    assert env[knob] == value  # passed through, ignored off the serial path


@pytest.mark.parametrize("mode", sorted(OFF_PATH_ENVS))
@pytest.mark.parametrize(
    "name,raw", [(serial.MAX_HOT_ENV, "0"), (serial.MEMORY_LIMIT_ENV, "abc")]
)
def test_from_env_off_the_serial_path_ignores_a_malformed_knob(
    env, tmp_path, mode, name, raw
):
    for key in ("APC_ENABLED", "MLX_VLM_SERIAL_TEXT_APC"):
        env.delenv(key, raising=False)
    for key, value in OFF_PATH_ENVS[mode].items():
        env.setenv(key, value)
    env.setenv(name, raw)
    manager = apc.from_env()  # does not raise
    assert (manager is None) == (os.environ.get("APC_ENABLED") != "1")


# ---------------------------------------------------------------------------
# Scope 6: after-load feasibility and the derived budget
# ---------------------------------------------------------------------------


FAKE_FLOOR = 3 << 30


#: A text config the step workspace bound can be derived from (C462).
TEXT_DIMS = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4)


def _dims_model(**dims):
    text = SimpleNamespace(**dims)
    return SimpleNamespace(config=SimpleNamespace(text_config=text))


def _host(manager, kv_bits=None, model=None):
    return SimpleNamespace(
        serial_prefix_policy=lambda: True,
        _serial_text_apc=lambda request=None: manager,
        model=_dims_model(**TEXT_DIMS) if model is None else model,
        kv_bits=kv_bits,
    )


@pytest.fixture
def fake_floor(monkeypatch):
    """A sized floor for hosts without a real model (the sizing is tested below)."""
    monkeypatch.setattr(
        serial, "measure_floor_bytes", lambda model, capacity, **kw: FAKE_FLOOR
    )


def test_threshold_below_weights_floor_and_reserve_refuses_after_load(env, fake_floor):
    manager = apc.from_env()
    env.setenv(serial.MEMORY_LIMIT_ENV, "20")
    env.setattr(mx, "get_active_memory", lambda: 20 << 30)  # weights ~ 20 GiB
    with pytest.raises(serial.APCSerialFeasibilityError) as error:
        generation.ResponseGenerator._build_serial_pool(_host(manager))
    assert "apc_memory_limit_gb" in str(error.value)
    assert manager.serial_pool is None


def test_feasible_threshold_builds_the_pool_and_replaces_capacity(env, fake_floor):
    manager = apc.from_env()
    env.setenv(serial.MAX_HOT_ENV, "3")
    env.setenv(serial.MEMORY_LIMIT_ENV, "45")
    env.setattr(mx, "get_active_memory", lambda: 20 << 30)
    env.setattr(mx, "get_cache_memory", lambda: 0)
    pool = generation.ResponseGenerator._build_serial_pool(_host(manager))
    assert manager.serial_pool is pool and pool.max_hot == 3
    assert pool.limit_bytes == 45 << 30 and pool.baseline_bytes == 20 << 30
    assert manager.memory_max_bytes == pool.warm_budget  # derived, not 8 GiB
    assert pool.floor_bytes == FAKE_FLOOR
    assert pool.load_workspace_bytes > 0  # derived from the text config (C462)
    # C464: the warm budget reserves no step workspace (load feasibility does).
    reserve = serial.SERIAL_WORKING_SET_RESERVE_BYTES
    assert pool.warm_budget == ((45 << 30) - (20 << 30) - pool.floor_bytes - reserve)
    assert manager._exact_cache_max > 2  # the count cap no longer bounds residency
    health = manager.stats_snapshot()["serial"]
    assert health["max_hot"] == 3 and health["memory_limit_bytes"] == 45 << 30
    assert health["warm_budget_bytes"] == pool.warm_budget


@pytest.mark.parametrize("missing", serial.WORKSPACE_TEXT_DIMENSIONS)
def test_served_pool_refuses_a_model_whose_text_dimensions_are_not_derivable(
    env, fake_floor, missing
):
    """C462 follow-up: the served path never builds a pool with a zero step
    workspace; the refusal names the missing text dimension."""
    manager = apc.from_env()
    env.setenv(serial.MEMORY_LIMIT_ENV, "45")
    env.setattr(mx, "get_active_memory", lambda: 20 << 30)
    env.setattr(mx, "get_cache_memory", lambda: 0)
    dims = {k: v for k, v in TEXT_DIMS.items() if k != missing}
    with pytest.raises(serial.APCSerialFeasibilityError, match=missing) as error:
        generation.ResponseGenerator._build_serial_pool(
            _host(manager, model=_dims_model(**dims))
        )
    assert "serial APC is requested" in str(error.value)
    assert manager.serial_pool is None
    # A config-less model refuses too, naming every dimension.
    with pytest.raises(serial.APCSerialFeasibilityError) as error:
        generation.ResponseGenerator._build_serial_pool(
            _host(manager, model=SimpleNamespace())
        )
    assert all(name in str(error.value) for name in serial.WORKSPACE_TEXT_DIMENSIONS)


#: Gated-delta dimensions without a layer pattern (C462 follow-up 2).
GATED_DELTA_DIMS = dict(
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_conv_kernel_dim=4,
)


def _serving(env):
    env.setenv(serial.MEMORY_LIMIT_ENV, "45")
    env.setattr(mx, "get_active_memory", lambda: 20 << 30)
    env.setattr(mx, "get_cache_memory", lambda: 0)


def test_served_pool_refuses_a_gated_delta_model_without_a_layer_pattern(
    env, fake_floor
):
    """W1: the recurrent layers come from the layer pattern, never from
    ``num_hidden_layers``; a gated-delta model whose pattern cannot be derived
    refuses at load, naming it.  With ``full_attention_interval`` it loads."""
    manager = apc.from_env()
    _serving(env)
    dims = dict(TEXT_DIMS, **GATED_DELTA_DIMS)
    with pytest.raises(serial.APCSerialFeasibilityError) as error:
        generation.ResponseGenerator._build_serial_pool(
            _host(manager, model=_dims_model(**dims))
        )
    assert serial.LAYER_PATTERN_DIMENSION in str(error.value)
    assert manager.serial_pool is None
    model = _dims_model(**dims, full_attention_interval=2)
    pool = generation.ResponseGenerator._build_serial_pool(_host(manager, model=model))
    assert pool.workspace.recurrent_layers == 1  # 2 layers, every 2nd attention


def _drafter(**dims):
    text = SimpleNamespace(**dims)
    return SimpleNamespace(
        config=SimpleNamespace(text_config=text, block_size=3),
        layers=[object()],
        norm=SimpleNamespace(weight=mx.zeros((4,), mx.bfloat16)),
    )


def test_served_pool_charges_the_mtp_drafters_cache(env, fake_floor):
    manager = apc.from_env()
    _serving(env)
    host = _host(manager)
    host.draft_model = _drafter(**TEXT_DIMS, num_key_value_heads=2, head_dim=16)
    host.draft_kind = "mtp"
    pool = generation.ResponseGenerator._build_serial_pool(host)
    assert pool.drafter is not None
    assert pool.drafter.token_bytes == 1 * 2 * 2 * 16 * 2  # one layer, bf16
    # No MTP drafter: no drafter bound.
    host.draft_kind = "suffix"
    assert generation.ResponseGenerator._build_serial_pool(host).drafter is None


def test_served_pool_refuses_an_mtp_drafter_whose_dimensions_are_not_derivable(
    env, fake_floor
):
    manager = apc.from_env()
    _serving(env)
    host = _host(manager)
    host.draft_model, host.draft_kind = _drafter(num_hidden_layers=1), "mtp"
    with pytest.raises(serial.APCSerialFeasibilityError, match="hidden_size") as error:
        generation.ResponseGenerator._build_serial_pool(host)
    assert "MTP drafter" in str(error.value)
    assert manager.serial_pool is None


def test_default_threshold_is_the_device_working_set(env, fake_floor):
    manager = apc.from_env()
    manager._working_set_bytes = 64 << 30
    env.setattr(mx, "get_active_memory", lambda: 1 << 30)
    pool = generation.ResponseGenerator._build_serial_pool(_host(manager))
    assert pool.limit_bytes == 64 << 30


TQ4 = dict(kv_bits=4, kv_quant_scheme="turboquant", quantized_kv_start=0)
CAPACITY_TOKENS = 512


def _nominal_floor(model, capacity, kv_bits):
    """The candidate's former estimate: KV layers x 2 x heads x head_dim x bits."""
    from mlx_vlm.models import cache as lm

    text = model.config.text_config
    layers = [
        c
        for c in lm.make_prompt_cache(model.language_model)
        if isinstance(c, lm.KVCache)
    ]
    element = 2.0 if kv_bits is None else kv_bits / 8.0
    return int(
        len(layers) * 2 * text.num_key_value_heads * text.head_dim * capacity * element
    )


def _actual_floor(model, capacity, **options):
    """Bytes of one real slot floor: the served cache preallocated to capacity."""
    from mlx_vlm.generate.ar import generate_step
    from mlx_vlm.models import cache as lm

    prompt_cache = lm.make_prompt_cache(model.language_model)
    for _ in generate_step(
        mx.array([[5, 6, 7]], dtype=mx.int32),
        model,
        None,
        None,
        prompt_cache=prompt_cache,
        max_tokens=0,
        temperature=0.0,
        kv_prealloc_tokens=capacity,
        **options,
    ):
        pass
    mx.eval([c.state for c in prompt_cache])
    # The allocated backing (a packed cache's ``nbytes`` / ``state`` report the
    # used rows only): K / V buffers where a layer has them, else its state.
    return sum(
        (
            lm.cache_nbytes((c.keys, c.values))
            if getattr(c, "keys", None) is not None
            else lm.cache_nbytes(c.state)
        )
        for c in prompt_cache
    )


@pytest.fixture
def tiny():
    from mlx_vlm.tests.test_native_retention_capacity import tiny_model

    with mx.stream(mx.cpu):
        yield tiny_model()


@pytest.mark.parametrize("options", [{}, TQ4], ids=["fp16", "tq4"])
def test_one_floor_is_sized_from_the_resolved_layout_and_codec(tiny, options):
    """Sol 7: never 0, at least the real preallocated floor, and above the
    nominal bits-per-element estimate (packed overhead, recurrent state)."""
    measured = serial.measure_floor_bytes(tiny, CAPACITY_TOKENS, **options)
    actual = _actual_floor(tiny, CAPACITY_TOKENS, **options)
    nominal = _nominal_floor(tiny, CAPACITY_TOKENS, options.get("kv_bits"))
    assert measured > 0
    assert measured >= actual > nominal


def test_floor_sizing_refuses_an_unmeasurable_layout():
    with pytest.raises(serial.APCSerialFeasibilityError):
        serial.measure_floor_bytes(SimpleNamespace(), CAPACITY_TOKENS)
    with pytest.raises(serial.APCSerialFeasibilityError):
        serial.floor_bytes_from_cache([], 1, CAPACITY_TOKENS)


def test_a_limit_between_the_nominal_and_the_actual_floor_refuses_after_load(env, tiny):
    """Sol 7: weights + nominal floor + reserve fits the limit, weights + one
    actual floor + reserve does not: the after-load check must refuse."""
    env.setenv("KV_PREALLOC_TOKENS", str(CAPACITY_TOKENS))
    env.setenv("MAX_KV_SIZE", str(CAPACITY_TOKENS))
    baseline = 2 << 30
    nominal = _nominal_floor(tiny, CAPACITY_TOKENS, 4)
    actual = _actual_floor(tiny, CAPACITY_TOKENS, **TQ4)
    assert actual > nominal
    reserve = serial.SERIAL_WORKING_SET_RESERVE_BYTES
    limit = baseline + reserve + (nominal + actual) // 2
    env.setenv(serial.MEMORY_LIMIT_ENV, repr(limit / (1 << 30)))
    env.setattr(mx, "get_active_memory", lambda: baseline)
    env.setattr(mx, "get_cache_memory", lambda: 0)
    manager = apc.from_env()
    host = _host(manager, model=tiny)
    host.__dict__.update(TQ4, kv_group_size=64)
    with pytest.raises(serial.APCSerialFeasibilityError) as error:
        generation.ResponseGenerator._build_serial_pool(host)
    assert "apc_memory_limit_gb" in str(error.value)
    assert manager.serial_pool is None
    # One floor and one prefill chunk's workspace (C462) of headroom more and
    # the same layout loads.
    workspace = serial.serial_step_workspace(
        tiny,
        CAPACITY_TOKENS,
        generation.get_prefill_step_size(),
        kv_bits=4,
        kv_quant_scheme="turboquant",
        packed_tile=serial.measure_packed_tile(tiny, CAPACITY_TOKENS, **TQ4),
    ).load_bytes()
    assert workspace > 0
    raised = limit + actual + workspace
    env.setenv(serial.MEMORY_LIMIT_ENV, repr(raised / (1 << 30)))
    pool = generation.ResponseGenerator._build_serial_pool(host)
    assert pool.floor_bytes >= actual
    assert pool.load_workspace_bytes == workspace


def test_capture_schedule_keeps_its_budget_under_the_pool(env):
    manager = apc.from_env()
    manager.checkpoint_interval_tokens = 64
    plain = apc.APCCoordinator(manager, SimpleNamespace()).checkpoint_lengths(
        list(range(1000)), set()
    )
    serial.SerialSlotPool(
        manager,
        max_hot=2,
        limit_bytes=64 << 30,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reader=lambda: 0,
    )
    pooled = apc.APCCoordinator(manager, SimpleNamespace()).checkpoint_lengths(
        list(range(1000)), set()
    )
    assert pooled == plain and len(pooled) <= serial.SERIAL_CAPTURE_BUDGET


# ---------------------------------------------------------------------------
# Scope 8: the disk tier refuses settings its namespace cannot describe
# ---------------------------------------------------------------------------


def _disk_env(env, tmp_path):
    env.setenv("APC_DISK_ENABLED", "1")
    env.setenv("APC_DISK_PATH", str(tmp_path / "apc"))
    env.setenv("MLX_VLM_SERIAL_TEXT_APC", "0")


def test_disk_refuses_a_turboquant_kv_scheme(env, tmp_path):
    _disk_env(env, tmp_path)
    with pytest.raises(serial.APCDiskRefused):
        apc.from_env(kv_scheme={"kv_bits": 4, "kv_quant_scheme": "turboquant"})
    with pytest.raises(serial.APCDiskRefused):
        apc.from_env(
            kv_scheme={"kv_bits": 8, "kv_key_bits": 4, "kv_key_scheme": "turboquant"}
        )


@pytest.mark.parametrize(
    "name,value",
    [("MLX_VLM_TQ4_ATTENTION", "m72_v1"), ("MLX_VLM_TQ4_EXACT_VERIFY_BELOW", "65536")],
)
def test_disk_refuses_tq4_attention_settings(env, tmp_path, name, value):
    _disk_env(env, tmp_path)
    env.setenv(name, value)
    with pytest.raises(serial.APCDiskRefused) as error:
        apc.from_env()
    assert name in str(error.value)


@pytest.mark.parametrize(
    "kv_scheme",
    [None, {"kv_bits": None}, {"kv_bits": 8, "kv_quant_scheme": "uniform"}],
    ids=["unset", "native_fp16", "uniform8"],
)
def test_disk_refuses_with_the_serial_path_on_any_layout(env, tmp_path, kv_scheme):
    """Scope 8 (v0.3.2, Sol 10): a serial worker with disk enabled refuses at
    startup by name instead of serving every request as ``bypass``."""
    env.setenv("APC_DISK_ENABLED", "1")
    env.setenv("APC_DISK_PATH", str(tmp_path / "apc"))
    env.setenv("MLX_VLM_TQ4_ATTENTION", "off")
    with pytest.raises(serial.APCDiskRefused) as error:
        apc.from_env(kv_scheme=kv_scheme)
    assert "MLX_VLM_SERIAL_TEXT_APC" in str(error.value)
    assert not (tmp_path / "apc").exists()  # refused before the disk opens
    # The runtime override that enables disk refuses the same way.
    env.setenv("APC_DISK_ENABLED", "0")
    with pytest.raises(serial.APCDiskRefused):
        apc.from_env(
            overrides={"disk_enabled": True, "disk_path": str(tmp_path / "o")},
            kv_scheme=kv_scheme,
        )


def test_disk_starts_for_other_settings(env, tmp_path):
    _disk_env(env, tmp_path)
    env.setenv("MLX_VLM_TQ4_ATTENTION", "off")
    manager = apc.from_env(kv_scheme={"kv_bits": 8, "kv_quant_scheme": "uniform"})
    assert manager is not None and manager.disk is not None
    manager.close()
    env.setenv("APC_DISK_ENABLED", "0")
    env.setenv("MLX_VLM_TQ4_ATTENTION", "m72_v1")
    assert apc.from_env(kv_scheme={"kv_bits": 4, "kv_quant_scheme": "turboquant"})


# ---------------------------------------------------------------------------
# Reset and unload clear every slot and entry on the GPU thread
# ---------------------------------------------------------------------------


def _attached_pool(manager):
    return serial.SerialSlotPool(
        manager,
        max_hot=2,
        limit_bytes=64 << 30,
        state_factory=PromptCacheState,
        baseline_bytes=0,
        reader=lambda: 0,
    )


def test_reset_control_item_clears_the_pool_on_the_worker(env):
    manager = apc.from_env()
    pool = _attached_pool(manager)
    host = generation.ResponseGenerator.__new__(generation.ResponseGenerator)
    host.__dict__["serial_pool"] = pool
    cleared = []
    pool.clear = lambda reason="reset": cleared.append(
        (reason, threading.current_thread().name)
    )
    from queue import Queue

    host.requests = Queue()
    host._stop = False

    def worker():
        item = host.requests.get()
        item.run(host)

    host._thread = threading.Thread(target=worker, name="gpu-worker")
    host._thread.start()
    assert host.reset_serial_pool(timeout=5)
    host._thread.join(5)
    assert cleared == [("reset", "gpu-worker")]


def test_cache_reset_endpoint_routes_to_the_worker(env):
    app_module = importlib.import_module("mlx_vlm.server.app")
    manager = apc.from_env()
    _attached_pool(manager)
    calls = []
    fake = SimpleNamespace(
        reset_serial_pool=lambda: calls.append(1) or {"status": "cleared", "losses": []}
    )
    env.setattr(app_module.runtime, "apc_manager", manager)
    env.setattr(app_module.runtime, "response_generator", fake)
    manager.clear = lambda: pytest.fail("cleared on the HTTP thread")

    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_module.app), base_url="http://t"
        ) as client:
            return await client.post("/v1/cache/reset")

    response = asyncio.run(send())
    assert response.status_code == 200 and response.json()["status"] == "cleared"
    assert calls == [1]


def test_the_allocator_allowance_holds_what_one_prefill_chunk_frees():
    """M87 stage 3 part B: at 1 GiB a cold 16K prompt of the first pick was
    read about 6 % slower than under MLX's own limit; 2 GiB is the smallest
    measured value that was not.  Lowering it again needs that measurement."""
    assert serial.SERIAL_WORKING_SET_RESERVE_BYTES >= 2 << 30
