import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import stl_helpers as H  # noqa: E402


@pytest.fixture(scope="session")
def v() -> "H.V":
    """V's real tokenizer / template / processor; a missing model FAILS, naming it."""
    return H.load_v()
