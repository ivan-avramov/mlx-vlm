"""Delivery 4: does the candidate's identity test really compare against 4cd6fd40's code?

The candidate's test exports the base revision with `git archive 4cd6fd40 mlx_vlm` and serves complete
requests from it in a child interpreter.  Here the same export is checked for being the base revision
(no candidate module, the registry-wide strip of 4cd6fd40) and a clean request is served by the exported
tree and compared with this suite's own frozen "today" ids (computed on the unmodified tree, delivery 1).
"""

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import stl_helpers as H

TREE = Path(__file__).resolve().parents[3]  # .../mlx-vlm


@pytest.fixture(scope="module")
def base_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("base")
    proc = subprocess.run(
        ["git", "-C", str(TREE), "archive", "4cd6fd40", "mlx_vlm"], capture_output=True
    )
    if proc.returncode != 0:
        raise H.HarnessError(
            "git archive of the base revision failed: " + proc.stderr.decode()[:200]
        )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        tar.extractall(root, filter="data")
    return root


def test_the_exported_base_tree_is_the_unmodified_revision(base_root):
    assert not (
        base_root / "mlx_vlm" / "prompt_provenance.py"
    ).exists(), "the export holds candidate code"
    src = (base_root / "mlx_vlm" / "server" / "request_normalization.py").read_text()
    assert (
        're.escape(op) + r".*?" + re.escape(cl)' in src
    ), "the export lacks 4cd6fd40's registry-wide strip"
    assert "strip_prior_assistant_thinking" not in src


def test_a_clean_request_served_from_the_export_has_the_frozen_today_ids(
    v, base_root, tmp_path
):
    """The export, served by its own interpreter process, reproduces the ids frozen on the unmodified
    tree (fixtures/today_v.json), for a request the candidate must keep identical."""
    import stl_matrix as M

    frozen = json.loads(M.FROZEN.read_text())["records"]
    key = "served|chat|legacy|multi_turn|thinking_on"
    body = M.all_bodies()["chat|multi_turn|thinking_on"][2]
    script = tmp_path / "serve_base.py"
    script.write_text(
        "import json, sys\n"
        f"sys.path.insert(0, {str(Path(H.__file__).parent)!r})\n"
        "import stl_helpers as H\n"
        "import mlx_vlm\n"
        "body = json.loads(open(sys.argv[1]).read())\n"
        "v = H.load_v()\n"
        "s = H.serve(v, 'chat', body)\n"
        "print(json.dumps({'file': mlx_vlm.__file__, 'ids': s.ids}))\n"
    )
    (tmp_path / "body.json").write_text(json.dumps(body))
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(base_root)
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "body.json")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert (
        Path(out["file"]).resolve().is_relative_to((base_root / "mlx_vlm").resolve())
    ), out["file"]
    assert (
        out["ids"] == frozen[key]["ids"]
    ), "the exported base does not reproduce the frozen today ids"
