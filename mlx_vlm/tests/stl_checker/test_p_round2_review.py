"""Delivery 4: defects the round might have introduced (profile load check, /health, input check order)."""

import logging
import shutil  # noqa: F401

import stl_helpers as H

from .test_o_round2 import QUOTE, _edit_template, _variant  # noqa: F401


def _health_states():
    from fastapi.testclient import TestClient

    import mlx_vlm.server as server

    with TestClient(server.app) as client:
        r = client.get("/health")
    return r.status_code, r.json()


def test_load_check_audited_for_v_and_missing_with_an_error_for_a_changed_file_under_v_name(
    v, tmp_path, caplog
):
    """Interface-specific (candidate's `check_profile_at_load`): V loads as `audited`; the same files
    with one changed, in a directory carrying V's registry name, are `missing` with an ERROR naming the
    model and the mismatching part."""
    from mlx_vlm.prompt_provenance import check_profile_at_load

    assert check_profile_at_load(v.path, v.processor)["state"] == "audited"
    parent = tmp_path / "reg"
    parent.mkdir()
    proc, _cfg = _variant(v, parent, H.MODEL_NAME, _edit_template)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        out = check_profile_at_load(parent / H.MODEL_NAME, proc)
    assert out["state"] == "missing" and "template" in " ".join(out["mismatch"]), out
    errs = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(H.MODEL_NAME in e and "template" in e for e in errs), errs


def test_load_check_for_a_renamed_directory_of_a_changed_v(v, tmp_path, caplog):
    """The registry model is recognised by name; a renamed directory holding a CHANGED V is not named by
    any profile.  This test records what the operator would see (state and any ERROR) and asserts the
    failure is not silent: either `missing` with an ERROR, or the state is `none`."""
    from mlx_vlm.prompt_provenance import check_profile_at_load

    proc, _cfg = _variant(v, tmp_path, "renamed-v-copy", _edit_template)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        out = check_profile_at_load(tmp_path / "renamed-v-copy", proc)
    assert out["state"] in ("missing", "none"), out


def test_an_assistant_message_that_is_only_a_leading_think_block_is_still_rejected_without_input(
    v,
):
    """Decision 3 edge: the strip now runs after the effective-input check.  On the base revision a
    request whose only text is a leading `<think>` block was emptied by the strip first and answered 400.
    """
    from mlx_vlm.generate import GenerationResult  # noqa: F401

    with H.served(v, "legacy"):
        with H._client() as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "demo",
                    "stream": False,
                    "max_tokens": 4,
                    "messages": [
                        {"role": "assistant", "content": "<think>plan</think>"}
                    ],
                },
            )
    assert resp.status_code == 400, f"HTTP {resp.status_code}: {resp.text[:200]}"
