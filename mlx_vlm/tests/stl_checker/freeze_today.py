"""Freeze "today" (the unmodified tree) for the clean-request identity tests.

Run ONCE on the unmodified tree:

    .venv/bin/python -I mlx_vlm/tests/stl_checker/freeze_today.py

It writes fixtures/video_{a,b}.mp4 (if absent) and fixtures/today_v.json.  The
fixture is never regenerated on a candidate (that would freeze the candidate).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stl_helpers as H
import stl_matrix as M

M.FIXTURES.mkdir(exist_ok=True)
if not M.VIDEO_A.exists():
    H.make_video(M.VIDEO_A, 11, frames=8, size=(64, 64))
if not M.VIDEO_B.exists():
    H.make_video(M.VIDEO_B, 12, frames=12, size=(96, 64))
if M.FROZEN.exists() and "--force" not in sys.argv:
    sys.exit(
        f"{M.FROZEN} exists; refusing to overwrite (pass --force on the unmodified tree)"
    )
v = H.load_v()
data = M.freeze(v)
M.FROZEN.write_text(json.dumps(data, indent=0, sort_keys=True))
print("frozen", len(data["records"]), "records for revision", data["revision"])
