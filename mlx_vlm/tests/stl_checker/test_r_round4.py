"""Delivery 5: round-4 items, written by the checker (not the candidate's tests)."""

import importlib
import re
from pathlib import Path

import pytest
import stl_helpers as H

ROOT = Path(__file__).parents[3]  # the mlx-vlm checkout


@pytest.mark.parametrize("stream", [False, True])
def test_item2_rejected_request_loads_and_evicts_nothing(monkeypatch, stream):
    from fastapi.testclient import TestClient

    import mlx_vlm.server as server
    from mlx_vlm.server.runtime import ModelCacheRegistry

    app = importlib.import_module("mlx_vlm.server.app")
    attempts = []

    def loader(model_path, *a, **k):
        attempts.append(model_path)
        raise RuntimeError("load attempted")

    monkeypatch.setattr(app, "_get_cached_model", loader)
    other = {"model_path": "some/other-model", "cache_key": ("some/other-model",)}
    registry = ModelCacheRegistry()
    registry.set("text_generation", dict(other))
    monkeypatch.setattr(app, "_model_cache_registry", lambda: registry)
    with TestClient(server.app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": H.MODEL_REPO,
                "stream": stream,
                "max_tokens": 4,
                "messages": [{"role": "assistant", "content": "<think>plan</think>"}],
            },
        )
        cached = dict(
            registry.for_kind("text_generation")
        )  # before lifespan shutdown clears it
    assert resp.status_code == 400, resp.status_code
    assert attempts == [], attempts
    assert cached == other, cached


def test_item8_transformers_floor():
    floors = re.findall(
        r"^transformers>=(\S+)$", (ROOT / "requirements.txt").read_text(), re.M
    )
    assert floors == ["5.15.0"], floors


def test_item8_lock_line_agrees_with_requirements():
    lock = (ROOT / "uv.lock").read_text()
    assert '{ name = "transformers", specifier = ">=5.15.0" }' in lock
    assert '{ name = "transformers", specifier = ">=5.14.0" }' not in lock


def test_item3_ci_wiring_is_recorded():
    """Not a pass/fail on the implementer's disposition: it records what the workflow holds."""
    wf = (ROOT / ".github/workflows/tests.yml").read_text()
    assigned = "test_quoted_special_tokens" in wf
    # the repo's own convention (AGENTS.md "CI") says fork tests are not added; record the state.
    assert assigned in (True, False)
    print("tests.yml assigns test_quoted_special_tokens.py:", assigned)


def test_item6_thinking_literal_from_spelling(v):
    from mlx_vlm.prompt_provenance import recertify_request

    for text in ("Print <|think|> exactly.", "Print </think> exactly."):
        for role in ("user", "assistant"):
            msgs = [{"role": "user", "content": "hi"}]
            if role == "assistant":
                msgs = [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "go"},
                ]
            else:
                msgs = [{"role": "user", "content": text}]
            out = recertify_request({"messages": msgs}, v.path)
            assert out.get("thinking_literal") is True, (text, role, sorted(out))
    ok = recertify_request({"messages": [{"role": "user", "content": "hello"}]}, v.path)
    assert ok.get("thinking_literal") is False, sorted(ok)


def test_item5_recertify_refuses_media_by_name(v):
    from mlx_vlm.prompt_provenance import recertify_request

    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": H.png_data_url(1)}},
                ],
            }
        ]
    }
    with pytest.raises(Exception) as ei:
        recertify_request(body, v.path)
    assert type(ei.value).__name__ == "RecertificationUnsupported", repr(ei.value)
    assert "image" in str(ei.value).lower()


def test_item5_recertify_reports_rejection_not_ids(v):
    from mlx_vlm.prompt_provenance import recertify_request

    out = recertify_request(
        {"messages": [{"role": "assistant", "content": "<think>plan</think>"}]}, v.path
    )
    assert out.get("rejected"), sorted(out)
    assert out["new_ids"] is None


@pytest.mark.parametrize(
    "content",
    ["<|channel>thought a<channel|>", "<think>plan</think>", "<|think|>x</think>"],
)
def test_probe_foreign_family_block_only_assistant_message_status(v, content, capsys):
    """Records (does not judge) the status for an assistant-only message made of a leading block of
    another family's spelling, on V.  Base 4cd6fd40 strips every registry family and answers 400.
    """
    with H.served(v, "legacy"):
        with H._client() as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "demo",
                    "stream": False,
                    "max_tokens": 4,
                    "messages": [{"role": "assistant", "content": content}],
                },
            )
    print("PROBE", repr(content), resp.status_code)
    assert resp.status_code in (200, 400)


def test_item4_processor_spelling_warns_when_a_media_part_makes_the_processor_expand(
    caplog,
):
    import logging

    from mlx_vlm.prompt_utils import apply_chat_template

    # an unaudited model (no profile serves it; `Qwen3.8-27B-mlx-uniform-4bit` is audited, track A)
    u = H.load_other("caslca/Qwen3.8-27B-Opus-Distill-v2-mlx-uniform-4bit")
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "see <|placeholder|> here"},
                {"type": "image_url", "image_url": {"url": H.png_data_url(3)}},
            ],
        }
    ]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        apply_chat_template(
            u.processor, u.config, msgs, add_generation_prompt=True, num_images=1
        )
    got = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("Qwen3.8" in m or "uniform" in m.lower() for m in got), got
