"""Freeze "today" (the unmodified tree) for the identity tests of this track.

Run ONCE on the unmodified tree (release candidate, mlx-vlm 91c32f4b):

    .venv/bin/python -I mlx_vlm/tests/stl_checker_a/freeze_today.py

It writes fixtures/video_{a,b}.mp4 (if absent), fixtures/today_u.json (the clean request
matrix of Qwen3.8-27B-mlx-uniform-4bit) and fixtures/today_vcontrol.json (the control
requests of Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed, whose profile must stay
unchanged).  The fixtures are never regenerated on a candidate (that would freeze the
candidate); ``--force`` is for the unmodified tree only.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stla_helpers as H
import stla_matrix as M
import stla_vcontrol as VC

M.FIXTURES.mkdir(exist_ok=True)
if not M.VIDEO_A.exists():
    H.make_video(M.VIDEO_A, 11, frames=8, size=(64, 64))
if not M.VIDEO_B.exists():
    H.make_video(M.VIDEO_B, 12, frames=12, size=(96, 64))
force = "--force" in sys.argv
for target in (M.FROZEN, VC.FROZEN):
    if target.exists() and not force:
        sys.exit(
            f"{target} exists; refusing to overwrite (pass --force on the unmodified tree)"
        )

data = M.freeze(H.load_v())
M.FROZEN.write_text(json.dumps(data, indent=0, sort_keys=True))
print("frozen", len(data["records"]), "records for revision", data["revision"])

vdata = VC.freeze(H.load_control_v())
VC.FROZEN.write_text(json.dumps(vdata, indent=0, sort_keys=True))
print("frozen", len(vdata["records"]), "V control records for", vdata["revision"])
