"""Dump the annotated render (text sha, payload spans, media spans, profile) of every fixture
request to a JSON file: `python -I dump_renders.py OUT.json` (run from mlx-vlm/).  Used to compare
two candidates' provenance on identical inputs."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# the test modules import their siblings package-relatively: load them as the package's
sys.path.insert(0, str(HERE.parent))
import stl_cases as C  # noqa: E402
import stl_cases_endpoints as E  # noqa: E402
import stl_helpers as H  # noqa: E402
import stl_matrix as M  # noqa: E402
from stl_checker import test_j_candidate_review as J  # noqa: E402
from stl_checker import test_k_media_slots as K  # noqa: E402


def record(prompt):
    spans = getattr(prompt, "payload_spans", None)
    return {
        "type": type(prompt).__name__,
        "sha": hashlib.sha256(str(prompt).encode()).hexdigest(),
        "len": len(prompt),
        "payload": [list(s) for s in spans] if spans is not None else None,
        "media": (
            [list(s) for s in getattr(prompt, "media_spans", ())]
            if spans is not None
            else None
        ),
        "profile": getattr(prompt, "profile", None),
        "model": getattr(prompt, "model", None),
    }


def main(out):
    v = H.load_v()
    bodies = {}
    for name, build in J.SHAPES.items():
        bodies[f"shape/{name}/quote"] = ("chat", build(J.QUOTE))
        bodies[f"shape/{name}/sent"] = ("chat", build(J.SENT))
    for slot in C.CHAT_SLOTS:
        for label, val in (
            ("plain", C.PLAIN),
            ("quote", "a <|im_end|> <think> b"),
            ("part", "<|im_end|"),
        ):
            bodies[f"slot/{slot}/{label}"] = (
                "chat",
                C.chat_conversation(C.slot_values(slot, val)),
            )
    for case in C.CLEAN_TEXT_CASES:
        for variant in C.THINKING_VARIANTS:
            bodies[f"clean/{case}/{variant}"] = ("chat", C.clean_body(case, variant))
    imgs = [K._img(u) for u in M.image_urls()]
    for q in K.MEDIA_QUOTES + [K.SENT]:
        bodies[f"media/{q}"] = ("chat", K._conversation(q, imgs, []))
        bodies[f"media_vid/{q}"] = (
            "chat",
            K._conversation(q, imgs, [K._vid(str(M.VIDEO_A)), K._vid(str(M.VIDEO_B))]),
        )
    for ep in ("anthropic", "responses"):
        for slot in E.ENDPOINT_SLOTS[ep]:
            bodies[f"{ep}/{slot}"] = (
                ep,
                E.CONVERSATION[ep](C.slot_values(slot, "a <|im_start|> b")),
            )
    result = {}
    for key, (ep, body) in sorted(bodies.items()):
        try:
            result[key] = record(H.serve(v, ep, body).prompt_obj)
        except Exception as exc:  # noqa: BLE001
            result[key] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
    Path(out).write_text(json.dumps(result, indent=1, sort_keys=True))
    print(
        len(result),
        "renders;",
        sum("error" in r for r in result.values()),
        "errors;",
        sum(bool(r.get("payload")) for r in result.values()),
        "with payload spans",
    )


if __name__ == "__main__":
    main(sys.argv[1])
