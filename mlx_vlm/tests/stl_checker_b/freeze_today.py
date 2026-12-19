"""Freeze "today" (the unmodified tree) for the clean-request identity tests of track B.

Run ONCE per model on the unmodified tree (from the repository root):

    .venv/bin/python -I mlx_vlm/tests/stl_checker_b/freeze_today.py [qwen36 ornith v]  # allow-shorthand

It writes fixtures/today_<key>.json (and the two test videos if absent).  The fixture is
never regenerated on a candidate (that would freeze the candidate): an existing file is
refused without ``--force``.  ``v`` is the control, V, whose profile exists since
delivery 1: its "today" is the delivery-1 behaviour that must stay unchanged.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stlb_helpers as H
import stlb_matrix as M

M.FIXTURES.mkdir(exist_ok=True)
if not M.VIDEO_A.exists():
    H.make_video(M.VIDEO_A, 11, frames=8, size=(64, 64))
if not M.VIDEO_B.exists():
    H.make_video(M.VIDEO_B, 12, frames=12, size=(96, 64))
keys = [a for a in sys.argv[1:] if not a.startswith("--")] or list(H.MODELS)
for key in keys:
    path = M.frozen_path(key)
    if path.exists() and "--force" not in sys.argv:
        print(
            f"{path} exists; refusing to overwrite (pass --force on the unmodified tree)"
        )
        continue
    v = H.load(key)
    data = M.freeze(v)
    path.write_text(json.dumps(data, indent=0, sort_keys=True))
    print(
        "frozen", len(data["records"]), "records for", key, "revision", data["revision"]
    )
