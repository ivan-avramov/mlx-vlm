"""M86 W4: the verify gate's configuration at the worker — the threshold parse, every refusal of the specification's
Design 2 (I5), the CLI flag and its always-written environment variable, the load-time wiring in
``ResponseGenerator._initialize_model``, the runtime report (Design 3) and the on-disk APC namespace (Design 4).
"""

from __future__ import annotations

import importlib
import os
from types import SimpleNamespace

import pytest
from test_tq4_m72_mode import clean_env, cli_run, loader, ta  # noqa: F401 - fixtures
from test_tq4_m72_support import mode_module

from mlx_vlm.server import generation as generation_module

GATE = "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"


@pytest.fixture(autouse=True)
def clean_gate(monkeypatch):
    monkeypatch.delenv(GATE, raising=False)
    yield


def err():
    return mode_module().Tq4AttentionError


# =============================================================================== the parse
@pytest.mark.parametrize("value", [None, "", "off"])
def test_absent_values_resolve_to_none(value):
    assert mode_module().resolve_exact_verify_below(value) is None


@pytest.mark.parametrize(
    "value,want", [("65536", 65536), ("1", 1), (65536, 65536), ("262143", 262143)]
)
def test_positive_integers_resolve(value, want):
    got = mode_module().resolve_exact_verify_below(value)
    assert got == want and type(got) is int


# I5: bool, float, string, non-positive
@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        65536.0,
        1.5,
        "65536.0",
        "6.5e4",
        "true",
        "True",
        "false",
        "abc",
        " 65536",
        "65536 ",
        "+65536",
        "0x10000",
        "١٢",  # non-ASCII digits
        "OFF",
        "0",
        "-1",
        "-65536",
        0,
        -1,
        [65536],
    ],
    ids=repr,
)
def test_invalid_values_refused(value):
    with pytest.raises(
        err(), match="tq4_exact_verify_below must be a positive integer"
    ):
        mode_module().resolve_exact_verify_below(value)


# =============================================================================== the combination
def test_valid_combination_accepted():
    t4 = mode_module()
    t4.require_exact_verify_below(
        65536, mode="m72_v1", draft_kind="mtp", mtp_verify_ab=False, max_kv_size=262144
    )
    t4.require_exact_verify_below(65536, mode="m72_v1")  # draft_kind omitted = MTP ON
    t4.require_exact_verify_below(65536, mode="m72_v1", max_kv_size=None)  # no cap
    t4.require_exact_verify_below(None, mode=None)  # absent: a no-op whatever the rest


@pytest.mark.parametrize(
    "kw,needle",
    [
        (dict(mode=None), "the mode is absent"),
        (dict(mode="m72_exact"), "requires tq4_attention m72_v1"),
        (dict(mode="m72_v1", draft_kind=None), "requires MTP ON"),
        (dict(mode="m72_v1", draft_kind=""), "requires MTP ON"),
        (dict(mode="m72_v1", draft_kind="suffix"), "requires MTP ON"),
        (dict(mode="m72_v1", mtp_verify_ab=True), "mtp_verify_ab"),
        (dict(mode="m72_v1", max_kv_size=65536), "below max_kv_size 65536"),
        (dict(mode="m72_v1", max_kv_size=4096), "below max_kv_size 4096"),
    ],
    ids=[
        "mode_absent",
        "m72_exact",
        "mtp_off_none",
        "mtp_off_empty",
        "suffix",
        "ab",
        "T_eq_cap",
        "T_gt_cap",
    ],
)
def test_combination_refused(kw, needle):
    with pytest.raises(err(), match=needle):
        mode_module().require_exact_verify_below(65536, **kw)


def test_mode_object_refuses_a_gate_on_exact_and_an_invalid_value():
    t4 = mode_module()
    with pytest.raises(err(), match="requires tq4_attention m72_v1"):
        t4.Tq4Mode("m72_exact", exact_verify_below=65536)
    for bad in (True, 0, -3, 2.5, "x"):
        with pytest.raises(err()):
            t4.Tq4Mode("m72_v1", exact_verify_below=bad)
    assert t4.Tq4Mode("m72_v1").exact_verify_below is None
    assert t4.Tq4Mode("m72_v1", exact_verify_below="65536").exact_verify_below == 65536


# =============================================================================== the environment resolution (generation.py)
def resolve_env(
    monkeypatch, value, *, mode="m72_v1", draft_kind="mtp", ab=None, cap=None
):
    if value is not None:
        monkeypatch.setenv(GATE, value)
    if ab is not None:
        monkeypatch.setenv("MLX_VLM_MTP_VERIFY_AB", ab)
    monkeypatch.setattr(generation_module, "get_configured_context_limit", lambda: cap)
    return generation_module._resolve_tq4_exact_verify_below_from_env(
        mode, draft_kind=draft_kind
    )


@pytest.mark.parametrize("value", [None, "", "off"])
@pytest.mark.parametrize("mode", [None, "m72_v1", "m72_exact"])
def test_env_absent_or_neutral_is_none_whatever_the_mode(monkeypatch, value, mode):
    assert (
        resolve_env(monkeypatch, value, mode=mode, draft_kind=None, ab="1", cap=1)
        is None
    )


def test_env_value_resolves(monkeypatch):
    assert resolve_env(monkeypatch, "65536", cap=262144) == 65536


@pytest.mark.parametrize("value", ["true", "65536.0", "abc", "0", "-1"])
def test_env_invalid_value_refused(monkeypatch, value):
    with pytest.raises(err(), match="positive integer"):
        resolve_env(monkeypatch, value, cap=262144)


@pytest.mark.parametrize(
    "kw,needle",
    [
        (dict(mode=None), "the mode is absent"),
        (dict(mode="m72_exact"), "requires tq4_attention m72_v1"),
        (dict(draft_kind=None), "requires MTP ON"),
        (dict(draft_kind=""), "requires MTP ON"),
        (dict(ab="1"), "mtp_verify_ab"),
        (dict(cap=65536), "below max_kv_size 65536"),
        (dict(cap=32768), "below max_kv_size 32768"),
    ],
    ids=[
        "mode_absent",
        "m72_exact",
        "mtp_off_none",
        "mtp_off_empty",
        "ab",
        "T_eq_cap",
        "T_gt_cap",
    ],
)
def test_env_combination_refused(monkeypatch, kw, needle):
    with pytest.raises(err(), match=needle):
        resolve_env(monkeypatch, "65536", **kw)


def test_env_cap_is_the_configured_context_limit(monkeypatch):
    from mlx_vlm.server.runtime import runtime

    monkeypatch.setattr(runtime.config, "max_kv_size", 65536, raising=False)
    monkeypatch.setenv(GATE, "65536")
    with pytest.raises(err(), match="below max_kv_size 65536"):
        generation_module._resolve_tq4_exact_verify_below_from_env(
            "m72_v1", draft_kind="mtp"
        )
    monkeypatch.setattr(runtime.config, "max_kv_size", 65537, raising=False)
    assert (
        generation_module._resolve_tq4_exact_verify_below_from_env(
            "m72_v1", draft_kind="mtp"
        )
        == 65536
    )


# =============================================================================== the CLI flag / env
def test_cli_flag_reaches_the_environment_and_is_always_written(monkeypatch, cli_run):
    monkeypatch.setenv(
        GATE, "stale"
    )  # monkeypatch restores the pre-test value after main() overwrote it
    cli_run("--tq4-attention", "m72_v1", "--tq4-exact-verify-below", "65536")
    assert os.environ[GATE] == "65536"
    cli_run("--tq4-attention", "m72_v1")
    assert os.environ[GATE] == "off"
    monkeypatch.setenv(GATE, "4096")  # a stale export is overwritten by the next start
    cli_run()
    assert os.environ[GATE] == "off"


# =============================================================================== the load path (_initialize_model)
REAL = ("ta.require_environment", "ta.apply_to_model")


@pytest.fixture
def stamped(monkeypatch):
    """What ``_apply_tq4_attention_from_env`` was called with and the hook it stamped on the model (the loader
    fixture's stubbed self-test makes the log line raise afterwards, as in the M72 tests).
    """
    seen = {}
    real = generation_module._apply_tq4_attention_from_env

    def spy(model, mode, **kw):
        seen["kw"] = dict(kw)
        try:
            return real(model, mode, **kw)
        finally:
            seen["hook"] = getattr(model, "tq4_attention", None)

    monkeypatch.setattr(generation_module, "_apply_tq4_attention_from_env", spy)
    return seen


def test_load_stamps_the_gated_hook(loader, stamped):
    loader("m72_v1", real=REAL, env={GATE: "65536"})
    hook = stamped["hook"]
    assert hook is not None and hook.name == "m72_v1"
    assert hook.exact_verify_below == 65536
    assert stamped["kw"] == {"exact_verify_below": 65536}


@pytest.mark.parametrize("value", [None, "", "off"])
def test_load_absent_key_stamps_todays_hook(loader, stamped, value):
    env = {} if value is None else {GATE: value}
    loader("m72_v1", real=REAL, env=env)
    hook = stamped["hook"]
    assert hook is not None and hook.name == "m72_v1"
    assert hook.exact_verify_below is None
    assert stamped["kw"] == {}  # today's call, byte for byte


@pytest.mark.parametrize(
    "mode,env",
    [
        ("m72_v1", {GATE: "true"}),
        ("m72_v1", {GATE: "65536.0"}),
        ("m72_v1", {GATE: "abc"}),
        ("m72_v1", {GATE: "0"}),
        ("m72_v1", {GATE: "-4"}),
        ("m72_exact", {GATE: "65536"}),
        (None, {GATE: "65536"}),
        ("m72_v1", {GATE: "65536", "MLX_VLM_MTP_VERIFY_AB": "1"}),
    ],
    ids=[
        "bool",
        "float",
        "string",
        "zero",
        "negative",
        "m72_exact",
        "mode_absent",
        "ab",
    ],
)
def test_load_refuses_before_any_policy_stage(loader, mode, env):
    res = loader(mode, real=REAL, env=env)
    assert isinstance(res.exc, err()), res.exc
    assert "tq4_exact_verify_below" in str(res.exc)
    assert (
        "ap.apply_to_model" not in res.events and "ta.apply_to_model" not in res.events
    )


def test_load_refuses_with_mtp_off(loader):
    # m72_v1 configured with no drafter (M77): the mode alone is valid, the gate on it is not
    res = loader(
        "m72_v1",
        real=REAL,
        env={
            GATE: "65536",
            "MLX_VLM_DRAFT_KIND": "",
            "MLX_VLM_MTP_VERIFY_SCAN": "per_query",
        },
    )
    assert isinstance(res.exc, err()) and "requires MTP ON" in str(res.exc), res.exc


def test_load_refuses_at_or_above_the_kv_cap(loader, monkeypatch):
    monkeypatch.setattr(
        generation_module, "get_configured_context_limit", lambda: 65536
    )
    res = loader("m72_v1", real=REAL, env={GATE: "65536"})
    assert isinstance(res.exc, err()) and "below max_kv_size" in str(res.exc), res.exc
    assert "ap.apply_to_model" not in res.events


# =============================================================================== the runtime report (Design 3, I4)
def health(monkeypatch, generator):
    from fastapi.testclient import TestClient

    import mlx_vlm.server as server
    from mlx_vlm.server.runtime import runtime

    monkeypatch.setattr(runtime, "response_generator", generator, raising=False)
    r = TestClient(server.app).get("/health")
    assert r.status_code == 200, r.text
    return r.json()


def test_report_carries_T_beside_the_mode(monkeypatch):
    hook = mode_module().Tq4Mode("m72_v1", exact_verify_below=65536)
    body = health(
        monkeypatch, SimpleNamespace(tq4_attention=hook, mtp_verify_policy=None)
    )
    tq4 = body["tq4_attention"]
    assert tq4["mode"] == "m72_v1" and tq4["exact_verify_below"] == 65536
    assert isinstance(tq4["route_counts"], dict)


def test_report_without_the_key_is_todays(monkeypatch):
    hook = mode_module().Tq4Mode("m72_v1")
    body = health(
        monkeypatch, SimpleNamespace(tq4_attention=hook, mtp_verify_policy=None)
    )
    assert set(body["tq4_attention"]) == {"mode", "route_counts"}
    assert body["tq4_attention"]["mode"] == "m72_v1"
    body = health(
        monkeypatch, SimpleNamespace(tq4_attention=None, mtp_verify_policy=None)
    )
    assert "tq4_attention" not in body


# =============================================================================== persistence (Design 4): the on-disk APC namespace
BASE_NS = (
    "/Users/user/.cache/huggingface/hub/models--org--" + "m" * 120 + "#s3-0123abcd"
)


def apc_namespace(monkeypatch, env):
    app_module = importlib.import_module("mlx_vlm.server.app")

    for name in (GATE, "MLX_VLM_TQ4_ATTENTION"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return app_module._tq4_gate_apc_namespace(BASE_NS)


def test_the_loader_namespaces_the_apc_through_the_gate_helper():
    import inspect

    app_module = importlib.import_module("mlx_vlm.server.app")

    src = inspect.getsource(app_module._get_cached_model)
    assert "model_namespace=_tq4_gate_apc_namespace(" in src


def test_apc_namespace_unchanged_without_the_key(monkeypatch):
    assert apc_namespace(monkeypatch, {}) == BASE_NS
    base = apc_namespace(monkeypatch, {})
    assert apc_namespace(monkeypatch, {"MLX_VLM_TQ4_ATTENTION": "m72_v1"}) == base
    assert (
        apc_namespace(monkeypatch, {"MLX_VLM_TQ4_ATTENTION": "m72_v1", GATE: "off"})
        == base
    )
    assert (
        apc_namespace(monkeypatch, {"MLX_VLM_TQ4_ATTENTION": "m72_v1", GATE: ""})
        == base
    )


def test_apc_namespace_is_per_policy_with_the_key(monkeypatch):
    base = apc_namespace(monkeypatch, {"MLX_VLM_TQ4_ATTENTION": "m72_v1"})
    a = apc_namespace(monkeypatch, {"MLX_VLM_TQ4_ATTENTION": "m72_v1", GATE: "65536"})
    b = apc_namespace(monkeypatch, {"MLX_VLM_TQ4_ATTENTION": "m72_v1", GATE: "32768"})
    assert len({base, a, b}) == 3
    assert a.startswith("tq4gate-") and a.endswith("-m72_v1-below65536")
    # the store truncates names at 128 characters: the gated name is bounded and survives whole
    from mlx_vlm import apc as apc_module

    for name in (a, b):
        assert len(name) <= 128 and apc_module._safe_namespace(name) == name
    assert apc_module._safe_namespace(a) != apc_module._safe_namespace(b)


def _gated_store_name(monkeypatch, namespace, env):
    from mlx_vlm import apc as apc_module

    app_module = importlib.import_module("mlx_vlm.server.app")
    for name in (GATE, "MLX_VLM_TQ4_ATTENTION"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return apc_module._safe_namespace(app_module._tq4_gate_apc_namespace(namespace))


LONG_MODEL_PATH = "/Users/user/.cache/huggingface/hub/models--org--" + "m" * 140


def test_gated_store_names_differ_for_kv_settings_on_a_long_model_path(monkeypatch):
    from mlx_vlm import apc as apc_module

    env = {"MLX_VLM_TQ4_ATTENTION": "m72_v1", GATE: "65536"}
    common = dict(kv_bits=4, kv_quant_scheme="turboquant")
    # two TQ4 configurations differing only in one fingerprinted KV setting each
    for left, right in (
        (dict(quantized_kv_start=0), dict(quantized_kv_start=512)),
        (dict(kv_group_size=64), dict(kv_group_size=32)),
        (dict(kv_key_bits=4, kv_value_bits=4), dict(kv_key_bits=4, kv_value_bits=3)),
    ):
        na = apc_module.apc_disk_namespace(LONG_MODEL_PATH, **common, **left)
        nb = apc_module.apc_disk_namespace(LONG_MODEL_PATH, **common, **right)
        assert na != nb
        # the long path alone fills the store name today: the fingerprint is cut off ungated
        assert apc_module._safe_namespace(na) == apc_module._safe_namespace(nb)
        ga = _gated_store_name(monkeypatch, na, env)
        gb = _gated_store_name(monkeypatch, nb, env)
        assert ga != gb and len(ga) <= 128 and len(gb) <= 128


def test_gated_store_name_distinguishes_mode_and_threshold(monkeypatch):
    from mlx_vlm import apc as apc_module

    ns = apc_module.apc_disk_namespace(
        LONG_MODEL_PATH, kv_bits=4, kv_quant_scheme="turboquant", quantized_kv_start=0
    )
    names = {
        _gated_store_name(monkeypatch, ns, {"MLX_VLM_TQ4_ATTENTION": m, GATE: t})
        for m in ("m72_v1", "m72_exact")
        for t in ("65536", "32768")
    }
    assert len(names) == 4


def test_long_namespace_unchanged_without_the_key(monkeypatch):
    from mlx_vlm import apc as apc_module

    ns = apc_module.apc_disk_namespace(
        LONG_MODEL_PATH, kv_bits=4, kv_quant_scheme="turboquant", quantized_kv_start=0
    )
    app_module = importlib.import_module("mlx_vlm.server.app")
    for env in ({}, {"MLX_VLM_TQ4_ATTENTION": "m72_v1"}):
        for value in (None, "", "off"):
            for name in (GATE, "MLX_VLM_TQ4_ATTENTION"):
                monkeypatch.delenv(name, raising=False)
            for name, v in env.items():
                monkeypatch.setenv(name, v)
            if value is not None:
                monkeypatch.setenv(GATE, value)
            assert app_module._tq4_gate_apc_namespace(ns) == ns
