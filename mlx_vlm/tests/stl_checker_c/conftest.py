"""Fixtures of the track-C checker tests: one real tokenizer / template stack per
model, from the Hugging Face cache at the pinned revision (a missing model fails
naming it, never a skip)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stl_c_helpers as H  # noqa: E402


@pytest.fixture(scope="session", params=H.TEXT_ONLY_MODELS)
def stack(request):
    return H.load_stack(request.param)


@pytest.fixture(scope="session")
def thinking_stack():
    return H.load_stack(H.THINKING_MODEL)


@pytest.fixture(scope="session")
def task_stack():
    return H.load_stack(H.TASK_MODEL)


@pytest.fixture(scope="session")
def v_stack():
    return H.load_stack(H.V_MODEL)
