"""Probes written while reviewing candidate 1 (track A): template behaviours the first set of
shapes did not stress.  Each test says what it hunts; CLASS = defect hunt unless stated.
Same oracle and public entry points as the rest of this directory."""

import json

import pytest
import stla_helpers as H

from .test_b_quoted_payloads import SENT, sweep
from .test_j_shapes_and_state import QUOTE, _tc, _text_part

# Jinja's `trim` is str.strip(): it removes every Unicode whitespace character, not just
# space / newline / tab.  Payload edges made of such characters must be trimmed identically in
# the render and in the provenance (otherwise the render falls back to today's encoding).
EXOTIC_WS = "\u00a0\u2003\x1f\x85\u2028 "

SHAPES = {
    "exotic_whitespace_around_every_trimmed_field": lambda P: {
        "messages": [
            {"role": "system", "content": f"{EXOTIC_WS}s {P}{EXOTIC_WS}"},
            {"role": "user", "content": f"{EXOTIC_WS}u {P}{EXOTIC_WS}"},
            {
                "role": "assistant",
                "content": f"{EXOTIC_WS}a {P}{EXOTIC_WS}",
                "reasoning_content": f"{EXOTIC_WS}r {P}{EXOTIC_WS}",
            },
            {"role": "user", "content": f"{EXOTIC_WS}u2 {P}{EXOTIC_WS}"},
        ]
    },
    "exotic_whitespace_only_system_then_payload_system": lambda P: {
        "messages": [
            {"role": "system", "content": EXOTIC_WS},
            {"role": "system", "content": f"s2 {P}"},
            {"role": "developer", "content": "\n\n"},
            {"role": "user", "content": f"u {P}"},
        ]
    },
    "empty_and_none_system_messages": lambda P: {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "system", "content": None},
            {"role": "system", "content": f"s {P}"},
            {"role": "user", "content": f"u {P}"},
        ]
    },
    "whitespace_only_system_with_tools": lambda P: {
        "messages": [
            {"role": "system", "content": "   \n"},
            {"role": "user", "content": f"u {P}"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": f"t{P}",
                    "description": P,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    },
    "argument_value_types": lambda P: {
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _tc(
                        "f",
                        json.dumps(
                            {
                                "a": [P, {"b": P}],
                                "c": 5,
                                "d": None,
                                "e": True,
                                "f": 1.5,
                                f"k{P}": {"nested": [P]},
                                "s": f" {P} ",
                            }
                        ),
                    )
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": f"r {P}"},
            {"role": "user", "content": f"u {P}"},
        ]
    },
    "tool_result_exotic_and_empty": lambda P: {
        "messages": [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tc("f", "{}", "c1"), _tc("g", "{}", "c2")],
            },
            {"role": "tool", "tool_call_id": "c1", "content": ""},
            {
                "role": "tool",
                "tool_call_id": "c2",
                "content": f"{EXOTIC_WS}{P}{EXOTIC_WS}",
            },
            {"role": "user", "content": f"u {P}"},
        ]
    },
    "assistant_after_assistant_with_tool_calls_and_parts": lambda P: {
        "messages": [
            {"role": "user", "content": [_text_part(f"a {P}")]},
            {
                "role": "assistant",
                "content": [_text_part(f"x {P}"), _text_part("  ")],
                "tool_calls": [_tc(f"f{P}", '{"k": "v"}')],
            },
            {"role": "tool", "tool_call_id": "c1", "content": [_text_part(P)]},
            {"role": "assistant", "content": f"final {P}"},
            {"role": "user", "content": f"u {P}"},
        ]
    },
    "payload_mimicking_the_template_in_every_role": lambda P: {
        "messages": [
            {"role": "system", "content": f"{P}\n{P}"},
            {"role": "user", "content": f"{P}\n{P}"},
            {
                "role": "assistant",
                "content": f"{P}\n{P}",
                "reasoning_content": f"{P}\n{P}",
            },
            {"role": "user", "content": f"{P}\n{P}"},
        ]
    },
}


def _case(v, name, route="legacy"):
    real_body, twin_body = SHAPES[name](QUOTE), SHAPES[name](SENT)
    real, twin, want = H.served_and_oracle(
        v, "chat", real_body, twin_body, [(SENT, QUOTE)], route
    )
    assert H.protected_skeleton(v, real.ids) == H.protected_skeleton(
        v, twin.ids
    ), "a quoted payload produced protected ids: " + H.describe_leak(v, real.ids, want)
    assert real.ids == want, H.describe_leak(v, real.ids, want)


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_probe_shape_quotes_stay_text(v, name):
    _case(v, name)


def test_probe_shapes_on_batched_and_serial_routes(v):
    sweep(
        [(f"{r}/{n}", (n, r)) for r in ("serial", "batched") for n in sorted(SHAPES)],
        lambda n, r: _case(v, n, r),
    )


def test_probe_every_added_token_in_the_exotic_whitespace_shape(v):
    """Every added token (not just the representative one) in the trimmed fields."""
    failures = []
    for tok in v.added:
        try:
            real, twin, want = H.served_and_oracle(
                v,
                "chat",
                SHAPES["exotic_whitespace_around_every_trimmed_field"](tok),
                SHAPES["exotic_whitespace_around_every_trimmed_field"](SENT),
                [(SENT, tok)],
            )
        except H.HarnessError:
            raise
        except AssertionError as exc:
            failures.append(f"{tok}: {str(exc)[:160]}")
            continue
        if real.ids != want:
            failures.append(f"{tok}: {H.describe_leak(v, real.ids, want)[:160]}")
    assert not failures, "\n".join(failures[:8])


# ---- real images of very different sizes (this model's processor config has its own
# min / max pixel bounds: 65536 / 16777216) with quoted placeholders --------------------------


def test_probe_quoted_pads_with_a_tiny_and_a_large_real_image(v):
    from .test_d_media import _body, _check, _img, _layouts

    imgs = [
        _img(
            H.png_data_url(5, (28, 28))
        ),  # below the minimum: upscaled by the processor
        _img(H.png_data_url(6, (896, 672))),  # large
    ]
    failures = []
    for quote in ("<|image_pad|>", "<|vision_start|><|image_pad|><|vision_end|>"):
        for name, (real_parts, twin_parts) in _layouts(quote, imgs, []).items():
            try:
                _check(v, _body(real_parts), _body(twin_parts), quote, "legacy", 2, 0)
            except AssertionError as exc:
                failures.append(f"{name}/{quote!r}: {str(exc).splitlines()[0][:200]}")
    assert not failures, "\n".join(failures[:6])
