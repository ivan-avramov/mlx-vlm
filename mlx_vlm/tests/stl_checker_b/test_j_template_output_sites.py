"""Criterion 1(b) on the OUTPUT SITES of the two track-B templates, with a second oracle.

``Qwen3.6-27B-Opus-Distill-OptiQ-4bit`` and ``Ornith-1.0-35B-mlx-uniform-4bit`` splice client
strings raw (system, tool-call names, argument keys), through ``string`` / ``tojson`` (argument
values, tool schemas), inside their own thinking wrapper (``reasoning_content``, after the latest
query for the first model, always for the second), and let payload bytes decide a template BRANCH
(a user turn that starts and ends with `<tool_response>` tags is not a "query").  The benign-twin
oracle cannot model a payload that changes the template's branch, so each case here is judged by
``stlb_helpers.mask_oracle`` (every added-token match consuming a payload byte is text; all other
matches are the template's own; maximal ordinary runs between them go through the ordinary
encoder), plus two invariants:

* the RENDER STRING equals today's (frozen in ``fixtures/today_<model>.json`` on the unmodified
  tree) — the fix changes ids, never the template's output ("unannotated output equals today's");
* the same request through the other chat routes (batched, serial) gives the same ids.

Each sweep reports every failing case in ONE failure message (the brief caps a run at 80
failures).  CLASS: defect tests (fail on the unmodified tree) except ``test_render_is_todays``
(identity control).
"""

import pytest
import stlb_affected as A
import stlb_helpers as H
import stlb_matrix as M

CASES = A.cases()


@pytest.mark.parametrize("name", sorted(CASES))
def test_render_is_todays(v, name):
    """CLASS: identity control — the frozen render string of each quoting request."""
    endpoint, body, _frags = CASES[name]
    frozen = M.load_frozen(v)["affected_renders"][name]
    assert H.serve(v, endpoint, body).prompt == frozen


def _sweep(v, routes):
    failures = []
    for name, (endpoint, body, frags) in sorted(CASES.items()):
        for route in routes:
            served = H.serve(v, endpoint, body, route)
            got = served.ids
            want = H.mask_oracle(v, served.prompt, frags)  # the ROUTE's own render
            if got != want:
                failures.append(f"{name}/{route}: {H.describe_leak(v, got, want)}")
                continue
            template_only = v.tokenizer.encode(served.prompt, add_special_tokens=False)
            if len(H.protected_skeleton(v, got)) >= len(
                H.protected_skeleton(v, template_only)
            ):
                failures.append(f"{name}/{route}: harness: the quote is not a literal")
    if failures:
        pytest.fail(
            f"{len(failures)} of {len(CASES) * len(routes)} output-site cases failed:\n"
            + "\n".join(failures[:6])
            + "\nall failing: "
            + ", ".join(f.split(":")[0] for f in failures),
            pytrace=False,
        )


def test_payload_stays_text_at_every_output_site_on_the_legacy_route(v):
    _sweep(v, ("legacy",))


def test_payload_stays_text_at_every_output_site_on_the_batched_and_serial_routes(v):
    _sweep(v, ("batched", "serial"))
