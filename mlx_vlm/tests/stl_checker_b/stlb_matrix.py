"""The clean (literal-free) request matrix whose "today" outputs are frozen.

``freeze_today.py`` runs ``compute`` for every key on the UNMODIFIED tree and writes
``fixtures/today_v.json``; the identity tests recompute the same keys on the
candidate and compare.  Keys read ``kind|endpoint|route|case|variant``.
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import stlb_cases as C
import stlb_cases_endpoints as E
import stlb_helpers as H

FIXTURES = Path(__file__).parent / "fixtures"


def frozen_path(key: str) -> Path:
    """``fixtures/today_<model key>.json`` — "today" frozen on the unmodified tree."""
    return FIXTURES / f"today_{key}.json"


def load_frozen(v) -> dict:
    import pytest

    path = frozen_path(v.key)
    if not path.exists():
        pytest.fail(
            f"frozen fixture {path} is missing (run freeze_today.py on the unmodified tree)",
            pytrace=False,
        )
    return json.loads(path.read_text())


VIDEO_A = FIXTURES / "video_a.mp4"
VIDEO_B = FIXTURES / "video_b.mp4"
IMG_A = (1, (64, 64))
IMG_B = (2, (160, 128))
RETENTION_ANSWER = "Paris is the capital of France."


def image_urls() -> List[str]:
    return [H.png_data_url(*IMG_A), H.png_data_url(*IMG_B)]


def media_bodies() -> Dict[str, dict]:
    return E.chat_media_bodies(image_urls(), [str(VIDEO_A), str(VIDEO_B)])


@functools.lru_cache(maxsize=1)
def all_bodies() -> Dict[str, tuple]:
    """name -> (endpoint, routes, variants, body)"""
    out: Dict[str, tuple] = {}
    for case in C.CLEAN_TEXT_CASES:
        for variant in C.THINKING_VARIANTS:
            out[f"chat|{case}|{variant}"] = (
                "chat",
                ("legacy", "batched", "serial"),
                C.clean_body(case, variant),
            )
    for case, body in media_bodies().items():
        out[f"chat|{case}|default"] = ("chat", ("legacy", "batched"), body)
    thinking_off = dict(media_bodies()["image_one"], enable_thinking=False)
    out["chat|image_one|thinking_off"] = ("chat", ("legacy",), thinking_off)
    for case, body in E.anthropic_clean_bodies(image_urls()[0]).items():
        out[f"anthropic|{case}|default"] = ("anthropic", ("legacy",), body)
        out[f"anthropic_count|{case}|default"] = ("anthropic_count", ("legacy",), body)
    for case, body in E.responses_clean_bodies(image_urls()[0]).items():
        out[f"responses|{case}|default"] = ("responses", ("legacy",), body)
        out[f"responses_count|{case}|default"] = ("responses_count", ("legacy",), body)
    return out


RETENTION_CASES = [
    "system_user",
    "multi_turn",
    "agentic_tool_history",
    "assistant_with_reasoning",
]
RETENTION_VARIANTS = ["thinking_on", "thinking_off"]


def matrix_keys() -> List[str]:
    keys = []
    for name, (endpoint, routes, _body) in all_bodies().items():
        _ep, case, variant = name.split("|")
        for route in routes:
            keys.append(f"served|{endpoint}|{route}|{case}|{variant}")
    for case in RETENTION_CASES:
        for variant in RETENTION_VARIANTS:
            keys.append(f"retention|chat|serial|{case}|{variant}")
    return keys


def retention_inputs(v: H.V, body: dict) -> dict:
    """What the chat endpoint hands the retention planner, rebuilt from public pieces
    (the spec leaves the exact plumbing free)."""
    from mlx_vlm.prompt_utils import apply_chat_template, get_cache_alignment_kwargs
    from mlx_vlm.server.request_normalization import (
        _chat_message_to_prompt,
        _normalize_instruction_messages,
    )
    from mlx_vlm.server.schemas import ChatMessage
    from mlx_vlm.tools import _prepare_chat_tool_choice
    from mlx_vlm.utils import prepare_inputs

    msgs = [
        _chat_message_to_prompt(
            ChatMessage.model_validate(m).model_dump(exclude_none=True)
        )
        for m in body["messages"]
    ]
    _normalize_instruction_messages(msgs)
    msgs, tools, _tc = _prepare_chat_tool_choice(msgs, body.get("tools"), None)
    tkw = {
        "enable_thinking": body.get("enable_thinking", True),
        **get_cache_alignment_kwargs(),
    }

    def render(m, **kw):
        return apply_chat_template(
            v.processor, v.config, m, num_images=0, num_audios=0, tools=tools, **kw
        )

    prompt = render(msgs, add_generation_prompt=True, **tkw)
    ids = prepare_inputs(v.processor, prompts=prompt, add_special_tokens=False)
    return {
        "messages": msgs,
        "tools": tools,
        "render": render,
        "template_kwargs": tkw,
        "prompt": prompt,
        "prompt_ids": H._ids_of(ids),
    }


def retention_record(v: H.V, body: dict) -> dict:
    from mlx_vlm.generate.common import _compute_anchor_before_latest_user_offset
    from mlx_vlm.server import openai

    r = retention_inputs(v, body)
    common = dict(
        prompt_ids=r["prompt_ids"],
        messages=r["messages"],
        tokenizer=v.tokenizer,
        render=r["render"],
        template_kwargs=r["template_kwargs"],
    )
    ids, k, end = openai._next_rendering_ids(content=RETENTION_ANSWER, **common)
    boundary = openai._retention_boundary(**common)
    suffix = None
    if boundary is not None:
        suffix = openai._canonical_assistant_suffix(
            answer_text=RETENTION_ANSWER,
            boundary=boundary,
            tool_calls_present=False,
            thinking_start_token="<think>",
            thinking_end_token="</think>",
            processor=v.processor,
            prompt=r["prompt"],
            starts_in_thinking=bool(body.get("enable_thinking", True)),
            **common,
        )
    return {
        "prompt_ids": r["prompt_ids"],
        "next_ids_sha": hashlib.sha256(
            json.dumps(list(map(int, ids))).encode()
        ).hexdigest()[:16],
        "next_len": len(ids),
        "k": k,
        "end": end,
        "boundary": boundary,
        "suffix": None if suffix is None else [int(t) for t in suffix],
        "anchor": _compute_anchor_before_latest_user_offset(r["prompt"], v.tokenizer),
        "asymmetric": openai._is_template_thinking_asymmetric(r["prompt"]),
    }


def compute(v: H.V, key: str) -> dict:
    kind, endpoint, route, case, variant = key.split("|")
    if kind == "retention":
        return retention_record(v, C.clean_body(case, variant))
    name = f"{endpoint}|{case}|{variant}"
    _e, _routes, body = all_bodies()[name]
    r = H.serve(v, endpoint, body, route)
    rec = {
        "prompt": r.prompt,
        "ids": r.ids,
        "usage": r.usage,
        "features": H.features_of(r.inputs),
    }
    return rec


def freeze(v: H.V) -> dict:
    import stlb_affected as A

    out = {"revision": v.revision, "records": {}, "affected_renders": {}}
    for key in matrix_keys():
        out["records"][key] = compute(v, key)
    for name, (endpoint, body, _frags) in A.cases().items():
        out["affected_renders"][name] = H.serve(v, endpoint, body).prompt
    return out
