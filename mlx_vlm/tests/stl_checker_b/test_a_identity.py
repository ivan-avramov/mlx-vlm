"""Criterion 1(a): message sets WITHOUT literals keep today's ids, byte for byte, on
``Qwen3.6-27B-Opus-Distill-OptiQ-4bit`` and ``Ornith-1.0-35B-mlx-uniform-4bit`` (and on the
control, V, whose delivery-1 profile must stay unchanged).

CLASS: identity control (expected to PASS on the unmodified tree and on a correct
candidate).  "Today" is frozen in ``fixtures/today_<model>.json`` by ``freeze_today.py`` on
the unmodified tree: rendered prompt text, final logical input ids, the processor's
features (grid, pixel hashes), reported usage, and the retention / anchor / asymmetry
values computed on those ids.  Covers text, structured tool calls, images, video, both
thinking modes, the three chat routes, Anthropic, Responses and the two counting
endpoints, plus spec scope 2 ("unannotated output equals today's render").

The matrix also holds near-miss spellings (`<|im_start`, `|im_end|>`, `< think >` ...), which
are not literals and must stay on today's path.
"""

import pytest
import stlb_helpers as H
import stlb_matrix as M

KEYS = M.matrix_keys()


@pytest.fixture(scope="module", params=H.TARGETS + ["v"])
def mm(request):
    """(model, frozen record set) for the two targets and the V control."""
    model = H.load(request.param)
    return model, M.load_frozen(model)


def test_frozen_fixture_matches_the_pinned_model_revision(mm):
    model, frozen = mm
    assert (
        frozen["revision"] == model.revision
    ), "the frozen 'today' was taken on another model revision"
    assert set(KEYS) == set(frozen["records"]), "the frozen matrix and the keys differ"


@pytest.mark.parametrize("key", [k for k in KEYS if k.startswith("served|")])
def test_clean_request_ids_prompt_features_usage_equal_today(mm, key):
    model, frozen = mm
    want = frozen["records"][key]
    got = M.compute(model, key)
    if want["prompt"]:
        assert (
            got["prompt"] == want["prompt"]
        ), "the unannotated render differs from today's"
    assert (
        got["ids"] == want["ids"]
    ), f"{key}: ids differ from today ({H.first_diff(got['ids'], want['ids'])})"
    assert (
        got["features"] == want["features"]
    ), f"{key}: media features differ from today"
    assert got["usage"] == want["usage"], f"{key}: reported usage differs from today"
    if want["ids"]:
        assert got["usage"] == len(
            got["ids"]
        ), "usage must equal the final logical id count"


@pytest.mark.parametrize("key", [k for k in KEYS if k.startswith("retention|")])
def test_clean_retention_anchor_asymmetry_equal_today(mm, key):
    model, frozen = mm
    assert M.compute(model, key) == frozen["records"][key]


def test_clean_count_endpoints_agree_with_served_ids(mm):
    model, frozen = mm
    for key in KEYS:
        if not key.startswith("served|anthropic_count|") and not key.startswith(
            "served|responses_count|"
        ):
            continue
        sibling = key.replace("_count", "")
        rec, sib = frozen["records"][key], frozen["records"][sibling]
        assert rec["usage"] == sib["usage"] == len(sib["ids"])
        assert M.compute(model, key)["usage"] == len(M.compute(model, sibling)["ids"])
