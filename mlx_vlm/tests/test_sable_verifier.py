"""CPU policy tests. SABLE_VLM_ROOT optionally selects another mlx-vlm checkout."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def runtime(monkeypatch):
    root = Path(os.environ.get("SABLE_VLM_ROOT", Path(__file__).resolve().parents[2]))

    def package(name):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, attribute = name.rsplit(".", 1)
            setattr(sys.modules[parent], attribute, module)
        return module

    package("mlx")
    mx = package("mlx.core")
    mx.array = type("Array", (), {})
    mx.bfloat16 = object()
    mx.gpu = object()
    mx.default_device = lambda: mx.gpu
    package("mlx_vlm")
    package("mlx_vlm.models")
    base = package("mlx_vlm.models.base")
    for name in (
        "BatchTurboQuantKVCache",
        "TurboQuantKVCache",
        "kv_sequence_length",
        "scaled_dot_product_attention",
        "slice_kv_sequence",
    ):
        setattr(base, name, type(name, (), {}))
    package("mlx_vlm.models.qwen3_5")
    language = package("mlx_vlm.models.qwen3_5.language")
    language.Qwen3_5Attention = type("Qwen3_5Attention", (), {})
    language._qwen3_5_device_arch_suffix = lambda: "g"
    mx.device_info = lambda: {"architecture": "applegpu_g15g"}
    name = "mlx_vlm.mtp_verify_scan"
    spec = importlib.util.spec_from_file_location(
        name, root / "mlx_vlm/mtp_verify_scan.py"
    )
    mv = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mv)
    spec.loader.exec_module(mv)
    for key in ("MLX_SDPA_BLOCKS", "SABLE_MTP_VERIFY_RETRY", "MLX_VLM_MTP_VERIFY_AB"):
        monkeypatch.delenv(key, raising=False)
    return mv, language, mx


@pytest.mark.parametrize(
    ("arch", "boundary"), [("applegpu_g15g", 4096), ("applegpu_g17s", 1024)]
)
def test_probe_uses_live_dispatch_and_checks_cells_on_either_side(
    runtime, arch, boundary
):
    mv, language, mx = runtime
    language._qwen3_5_device_arch_suffix = lambda: arch[-1]
    mx.device_info = lambda: {"architecture": arch}

    def mirror(keys, heads, kv_heads):
        assert (heads, kv_heads) == (24, 4)
        if keys < boundary:
            return ("one_pass", 0)
        return ("two_pass", 128 if arch.endswith("s") and keys > 1024 else 64)

    language._qwen3_5_sdpa_vector_plan = mirror
    cells = list(mv._sable_probe_cells(24, 4))
    assert {length for length, _, route in cells if route == "joint"} == {2, 3, 4, 5}
    assert any(
        route == "straddle" and keys - length + 1 < boundary <= keys
        for length, keys, route in cells
    )
    for length, keys, route in cells:
        assert (route == "straddle") == (
            mirror(keys - length + 1, 24, 4) != mirror(keys, 24, 4)
        )


def loaded_model(language):
    layer = language.Qwen3_5Attention()
    layer.num_attention_heads, layer.num_key_value_heads, layer.head_dim = 24, 4, 256
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5"),
        named_modules=lambda: [("layer", layer)],
    )
    return model, layer


def call(mv, model, pref, *, drafter, kv_bits=0):
    return mv.apply_sable_preference(
        model, preference=pref, draft_model=drafter, draft_kind="mtp", kv_bits=kv_bits
    )


@pytest.mark.parametrize("reason", ["probe_mismatch", "probe_invalid"])
def test_failed_optional_comparison_serves_reference_without_stamping_model_or_layer(
    runtime, monkeypatch, capsys, reason
):
    mv, language, _ = runtime
    model, layer = loaded_model(language)
    drafter = SimpleNamespace(weights=object())
    weights = drafter.weights
    calls = []

    def reject(target, candidate):
        calls.append(target)
        assert getattr(target, "mtp_verify_policy", None) is None
        assert getattr(layer, "mtp_verify_policy", None) is None
        raise mv._SableProbeRejected(reason)

    monkeypatch.setattr(mv, "_run_sable_probe", reject)
    assert call(mv, model, "joint-first", drafter=drafter) is None
    assert calls == [model]
    assert getattr(model, "mtp_verify_policy", None) is None
    assert getattr(layer, "mtp_verify_policy", None) is None
    assert drafter.weights is weights
    assert f"effective=per_query reason={reason}" in capsys.readouterr().err


def test_switch_off_and_timeout_retry_skip_joint_work(runtime, monkeypatch, capsys):
    mv, language, _ = runtime
    model, layer = loaded_model(language)
    monkeypatch.setattr(
        mv, "_run_sable_probe", lambda *args: pytest.fail("unexpected optional probe")
    )
    for preference, retry, reason in [
        ("per-query", "", "disabled"),
        ("joint-first", "probe_timeout", "probe_timeout"),
    ]:
        monkeypatch.setenv("SABLE_MTP_VERIFY_RETRY", retry)
        assert call(mv, model, preference, drafter=object()) is None
        assert getattr(layer, "mtp_verify_policy", None) is None
        assert f"effective=per_query reason={reason}" in capsys.readouterr().err


@pytest.mark.parametrize(
    "failure", [MemoryError("allocation failed"), FileNotFoundError("missing weights")]
)
def test_unrelated_error_propagates_without_optional_fallback(
    runtime, monkeypatch, capsys, failure
):
    mv, language, _ = runtime
    model, layer = loaded_model(language)

    def raise_error(*_):
        raise failure

    monkeypatch.setattr(mv, "_run_sable_probe", raise_error)
    with pytest.raises(type(failure)) as caught:
        call(mv, model, "joint-first", drafter=object())
    assert caught.value is failure
    assert getattr(layer, "mtp_verify_policy", None) is None
    assert "effective=per_query" not in capsys.readouterr().err


def test_explicit_mode_retains_strict_geometry_and_environment(runtime):
    mv, _, _ = runtime
    strict = mv.resolve_policy("joint_v1")
    assert strict.name == "joint_v1"
    assert "applegpu_g17s" in mv.QUALIFIED_DOMAIN.device_classes
    assert "applegpu_g15g" not in mv.QUALIFIED_DOMAIN.device_classes
    assert mv.resolve_policy("per_query") is None
    with pytest.raises(mv.VerifyScanError):
        mv.require_environment(draft_kind="mtp", kv_bits=4)


@pytest.mark.parametrize(("stall_at", "exit_code"), [("dtype", 75), ("reference", 76)])
def test_watchdog_attributes_only_optional_sweep_timeouts(
    runtime, monkeypatch, capsys, stall_at, exit_code
):
    mv, language, mx = runtime
    model, layer = loaded_model(language)
    active_timers = []
    reached = []

    class Timer:
        def __init__(self, delay, callback):
            self.callback = callback

        def start(self):
            active_timers.append(self)

        def cancel(self):
            active_timers.remove(self)

    def hard_exit(code):
        raise SystemExit(code)

    def reach(stage):
        reached.append(stage)
        if stall_at == stage:
            active_timers[-1].callback()

    def observe_dtype(*_):
        reach("dtype")
        return [mx.bfloat16]

    def reference(*_, **kwargs):
        reach("reference")
        pytest.fail("watchdog did not terminate the synthetic reference call")

    # Enough array surface to reach the real comparison loop. Expiry is injected
    # inside the reference call, before the candidate joint kernel would run.
    class Array:
        def astype(self, _dtype):
            return self

        def __ge__(self, _rhs):
            return self

        def __and__(self, _rhs):
            return self

    ap = ModuleType("mlx_vlm.attention_policy")
    ap._observe_query_dtypes = observe_dtype
    monkeypatch.setattr(sys.modules["mlx_vlm"], "attention_policy", ap, raising=False)
    monkeypatch.setattr(mv.threading, "Timer", Timer)
    monkeypatch.setattr(mv, "_hard_exit", hard_exit)
    monkeypatch.setattr(mv, "per_query_attention", reference)
    monkeypatch.setattr(mv, "step_mask", lambda *_: Array())
    monkeypatch.setattr(mv, "_sable_probe_cells", lambda *_: [(2, 32, "joint")])
    mx.random = SimpleNamespace(
        split=lambda *_: (1, 2, 3), key=lambda n: n, normal=lambda *_, **kw: Array()
    )
    mx.arange = lambda *_: Array()
    with pytest.raises(SystemExit) as stopped:
        call(mv, model, "joint-first", drafter=object())
    assert stopped.value.code == exit_code
    assert reached == (["dtype"] if stall_at == "dtype" else ["dtype", "reference"])
    assert (
        "SABLE_MTP_VERIFY_PROBE_TIMEOUT" in capsys.readouterr().err.splitlines()
    ) == (exit_code == 76)
    assert not active_timers
    assert getattr(layer, "mtp_verify_policy", None) is None
