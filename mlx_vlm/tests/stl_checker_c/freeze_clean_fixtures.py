"""Freeze 'today' for the track-C checker tests (not collected).

Run ONCE on the unmodified release-candidate tree (``mlx-vlm`` 91c32f4b), from the
``mlx-vlm`` directory::

    .venv/bin/python -I mlx_vlm/tests/stl_checker_c/freeze_clean_fixtures.py

It writes ``fixtures/today_ids.json``: for each text-only model, the served ids of
every clean request of ``stl_c_cases.clean_conversations`` under each template
kwargs set (the plain rendered string through ``utils.prepare_inputs``, i.e. what
the unmodified tree serves), and for the control model V its clean ids and the ids
of three quoting requests (V already has its audited profile at this tree). The
file is the checker's, read-only to the implementer; the tests compare the
candidate against it and against the live plain-string path.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stl_c_cases as C  # noqa: E402
import stl_c_helpers as H  # noqa: E402

V_CLEAN = ["single", "system_multi_turn", "tool_call_and_result"]
V_KWARGS = [{}, {"enable_thinking": False}]

V_AFFECTED = C.V_AFFECTED


def meta(stack):
    return {
        "repo": stack.info["repo"],
        "revision": stack.path.name,
        "template_sha256": H.template_sha(stack),
        "tokenizer_json_sha256": H.tokenizer_json_sha(stack),
        "add_special_tokens": H.add_special_tokens_for(stack),
    }


def main():
    out = {"tree": "mlx-vlm 91c32f4b (release candidate, unmodified)", "models": {}}
    for model in H.TEXT_ONLY_MODELS:
        stack = H.load_stack(model)
        cases = {}
        for name, conv in C.clean_conversations().items():
            for kwargs in C.clean_template_kwargs(stack.info["thinking"]):
                prompt = H.render(
                    stack, conv["messages"], tools=conv.get("tools"), **kwargs
                )
                cases[f"{name}|{C.kwargs_key(kwargs)}"] = H.served(stack, str(prompt))
        out["models"][model] = {"meta": meta(stack), "clean": cases}
    stack = H.load_stack(H.V_MODEL)
    clean, affected = {}, {}
    convs = C.clean_conversations()
    for name in V_CLEAN:
        for kwargs in V_KWARGS:
            prompt = H.render(
                stack, convs[name]["messages"], tools=convs[name].get("tools"), **kwargs
            )
            clean[f"{name}|{C.kwargs_key(kwargs)}"] = H.served(stack, str(prompt))
    for name, conv in V_AFFECTED.items():
        prompt = H.render(stack, conv["messages"], tools=conv.get("tools"))
        affected[name] = H.served(stack, prompt)
    out["models"][H.V_MODEL] = {
        "meta": meta(stack),
        "clean": clean,
        "affected": affected,
    }
    target = HERE / "fixtures" / "today_ids.json"
    target.write_text(json.dumps(out, indent=1, sort_keys=True))
    print("wrote", target, {m: len(v["clean"]) for m, v in out["models"].items()})


if __name__ == "__main__":
    main()
