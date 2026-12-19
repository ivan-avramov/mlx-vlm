"""Run pytest under the SERVING interpreter (transformers 5.15.0) without installing anything into it:
pytest and its pure-python dependencies are found on a path APPENDED after the serving environment's own
site-packages (the fork venv's), so every real dependency (transformers, tokenizers, mlx ...) comes from the
serving interpreter.  Usage (from the copy root):

  PYTHONPATH=<copy>/mlx-vlm <serving python> mlx-vlm/mlx_vlm/tests/stl_checker/run_serving.py <pytest args>
"""

import sys
from pathlib import Path

fork_sp = (
    Path(__file__).resolve().parents[3]
    / ".venv"
    / "lib"
    / "python3.12"
    / "site-packages"
)
sys.path.append(str(fork_sp))
import pytest  # noqa: E402
import transformers  # noqa: E402

import mlx_vlm  # noqa: E402

print(
    "transformers",
    transformers.__version__,
    "| mlx_vlm from",
    Path(mlx_vlm.__file__).parent,
)
sys.exit(pytest.main(sys.argv[1:]))
