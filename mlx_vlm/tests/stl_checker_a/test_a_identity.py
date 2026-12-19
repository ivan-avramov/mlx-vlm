"""Criterion 1(a): message sets WITHOUT literals keep today's ids, byte for byte.

CLASS: identity control (expected to PASS on the unmodified tree and on a correct
candidate).  "Today" is frozen in ``fixtures/today_v.json`` by ``freeze_today.py`` on the
unmodified tree: rendered prompt text, final logical input ids, the processor's
features (grid, pixel hashes), reported usage, and the retention / anchor / asymmetry
values computed on those ids.  Covers text, structured tool calls, images, video, both
thinking modes, the three chat routes, Anthropic, Responses and the two counting
endpoints, plus spec scope 2 ("unannotated output equals today's render").
"""

import json

import pytest
import stla_helpers as H
import stla_matrix as M

FROZEN = json.loads(M.FROZEN.read_text()) if M.FROZEN.exists() else None
KEYS = sorted(FROZEN["records"]) if FROZEN else ["<fixture missing>"]


def _frozen(key):
    if FROZEN is None:
        pytest.fail(
            f"frozen fixture {M.FROZEN} is missing (run freeze_today.py on the unmodified tree)"
        )
    return FROZEN["records"][key]


def test_frozen_fixture_matches_the_pinned_model_revision(v):
    assert _frozen(KEYS[0]) is not None
    assert (
        FROZEN["revision"] == v.revision
    ), "the frozen 'today' was taken on another model revision"


@pytest.mark.parametrize("key", [k for k in KEYS if k.startswith("served|")])
def test_clean_request_ids_prompt_features_usage_equal_today(v, key):
    want = _frozen(key)
    got = M.compute(v, key)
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
def test_clean_retention_anchor_asymmetry_equal_today(v, key):
    want = _frozen(key)
    got = M.compute(v, key)
    assert got == want


def test_clean_count_endpoints_agree_with_served_ids(v):
    for key in KEYS:
        if not key.startswith("served|anthropic_count|") and not key.startswith(
            "served|responses_count|"
        ):
            continue
        sibling = key.replace("_count", "")
        assert (
            _frozen(key)["usage"]
            == _frozen(sibling)["usage"]
            == len(_frozen(sibling)["ids"])
        )
        assert M.compute(v, key)["usage"] == len(M.compute(v, sibling)["ids"])
