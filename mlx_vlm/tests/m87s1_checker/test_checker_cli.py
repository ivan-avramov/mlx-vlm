"""Checker (M87 s1): the worker CLI surface (scope 6, interfaces). Subprocess, no model weights.

Delivery 3: amended to spec v0.3.2 scope 6 - the two knobs are validated only when the serial
path is requested (APC enabled + MLX_VLM_SERIAL_TEXT_APC=1).
"""

import os
import subprocess
import sys

import pytest

import mlx_vlm.apc as apc


def _run(*args, serial=False):
    env = dict(os.environ)
    for name in (
        "APC_ENABLED",
        "MLX_VLM_SERIAL_TEXT_APC",
        "MLX_VLM_APC_MAX_HOT",
        "MLX_VLM_APC_MEMORY_LIMIT_GB",
    ):
        env.pop(name, None)
    if serial:
        env["APC_ENABLED"] = "1"
        env["MLX_VLM_SERIAL_TEXT_APC"] = "1"
    return subprocess.run(
        [sys.executable, "-I", "-m", "mlx_vlm.server", *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def test_help_lists_both_knobs_with_the_registry_flag_spelling():
    """NEW: mlx-serve passes `--apc-max-hot` / `--apc-memory-limit-gb`; the worker accepts both."""
    out = _run("--help")
    assert out.returncode == 0
    assert "--apc-max-hot" in out.stdout and "--apc-memory-limit-gb" in out.stdout


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--apc-max-hot", "0"),
        ("--apc-max-hot", "1.5"),
        ("--apc-max-hot", "two"),
        ("--apc-memory-limit-gb", "0"),
        ("--apc-memory-limit-gb", "nan"),
        ("--apc-memory-limit-gb", "abc"),
    ],
)
def test_malformed_knob_refuses_naming_the_flag_when_the_serial_path_is_requested(
    flag, value
):
    """AMENDED (v0.3.2): with the serial path requested, a malformed knob exits non-zero and names the flag."""
    out = _run(flag, value, serial=True)
    assert out.returncode != 0
    assert flag in out.stderr


@pytest.mark.parametrize("name", ["MLX_VLM_APC_MAX_HOT", "MLX_VLM_APC_MEMORY_LIMIT_GB"])
def test_a_malformed_knob_is_ignored_off_the_serial_path(monkeypatch, name):
    """NEW (v0.3.2, other side): off the serial path a malformed knob refuses nothing at load
    (in-process stand-in for 'the off-path worker is not refused': a subprocess would start a server).
    """
    for var in list(os.environ):
        if var.startswith("APC_") or var.startswith("MLX_VLM_APC"):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("MLX_VLM_SERIAL_TEXT_APC", raising=False)
    monkeypatch.setenv("APC_ENABLED", "1")
    monkeypatch.setenv(name, "zero")
    mgr = apc.from_env()
    assert mgr is not None
    mgr.clear()
