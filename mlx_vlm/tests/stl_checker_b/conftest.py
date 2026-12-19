import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import stlb_helpers as H  # noqa: E402


@pytest.fixture(scope="session", params=H.TARGETS)
def v(request) -> "H.V":
    """Each model of track B in turn; a missing model FAILS naming it (never skips)."""
    return H.load(request.param)


@pytest.fixture(scope="session")
def vctl() -> "H.V":
    """The control: V (delivery 1's profile) must stay unchanged."""
    return H.load("v")
