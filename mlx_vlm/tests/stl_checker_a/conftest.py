import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import stla_helpers as H  # noqa: E402


@pytest.fixture(scope="session")
def v() -> "H.V":
    """The real tokenizer / template / processor of Qwen3.8-27B-mlx-uniform-4bit @ 6302ea42
    (the model of this track); a missing model FAILS, naming it."""
    return H.load_v()
