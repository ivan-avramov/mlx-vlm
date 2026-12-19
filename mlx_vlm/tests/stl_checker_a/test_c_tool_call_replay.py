"""Criterion 1(c): assistant content replaying `<tool_call>` XML encodes as ORDINARY ids,
while a structured tool call with the same bytes emits REAL delimiter ids, and APC /
retention never reuse past the first differing id.

CLASSES
* ``test_structured_*``  identity control (passes on the unmodified tree)
* ``test_replayed_*`` / ``test_kv_*`` / ``test_apc_*``  defect tests (fail on the unmodified
  tree, where the replayed text becomes the same delimiter ids as the structured call).
"""

import pytest
import stla_helpers as H
import stla_serial as S

XML = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>"
)
SENT = "QZQ"
ENDPOINTS = ["chat", "anthropic", "responses"]


def bodies(endpoint, assistant_text):
    """(content-replay body, structured-call body, benign twin of the content body)."""
    if endpoint == "chat":

        def mk(assistant):
            return {
                "messages": [
                    {"role": "user", "content": "What is the weather?"},
                    assistant,
                    {"role": "user", "content": "Thanks."},
                ],
                "max_tokens": 8,
            }

        struct = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        }
        return (
            mk({"role": "assistant", "content": assistant_text}),
            mk(struct),
            mk({"role": "assistant", "content": SENT}),
        )
    if endpoint == "anthropic":

        def mk(blocks):
            return {
                "max_tokens": 8,
                "messages": [
                    {"role": "user", "content": "What is the weather?"},
                    {"role": "assistant", "content": blocks},
                    {"role": "user", "content": "Thanks."},
                ],
            }

        return (
            mk([{"type": "text", "text": assistant_text}]),
            mk(
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {"city": "Paris"},
                    }
                ]
            ),
            mk([{"type": "text", "text": SENT}]),
        )

    def mk(items):
        return {
            "max_output_tokens": 8,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "What is the weather?"}],
                },
                *items,
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Thanks."}],
                },
            ],
        }

    return (
        mk(
            [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": assistant_text}],
                }
            ]
        ),
        mk(
            [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Paris"}',
                }
            ]
        ),
        mk(
            [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": SENT}],
                }
            ]
        ),
    )


def served_pair(v, endpoint):
    content_body, struct_body, twin_body = bodies(endpoint, XML)
    content = H.serve(v, endpoint, content_body)
    struct = H.serve(v, endpoint, struct_body)
    twin = H.serve(v, endpoint, twin_body)
    if content.prompt != struct.prompt:
        raise H.HarnessError(
            f"{endpoint}: the structured call and the replayed XML do not render to the same bytes"
        )
    return content, struct, twin


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_structured_tool_call_keeps_real_delimiter_ids(v, endpoint):
    """CLASS: identity control."""
    _content, struct, _twin = served_pair(v, endpoint)
    assert struct.ids == v.tokenizer.encode(struct.prompt, add_special_tokens=False)
    for tok in ("<tool_call>", "</tool_call>"):
        assert (
            struct.ids.count(v.added_ids[tok]) == 1
        ), f"structured call lost its real {tok}"


def test_replayed_content_xml_encodes_as_ordinary_ids(v):
    failures = []
    for endpoint in ENDPOINTS:
        content, struct, twin = served_pair(v, endpoint)
        want = H.expected_ids(v, content.prompt, twin.prompt, [(SENT, XML)], twin.ids)
        for tok in ("<tool_call>", "</tool_call>"):
            if content.ids.count(v.added_ids[tok]):
                failures.append(
                    f"{endpoint}: replayed assistant content produced a real {tok}: "
                    + H.describe_leak(v, content.ids, want)
                )
                break
        else:
            if content.ids != want:
                failures.append(f"{endpoint}: {H.describe_leak(v, content.ids, want)}")
            elif content.ids == struct.ids:
                failures.append(
                    f"{endpoint}: replay and structured call must differ at the delimiters"
                )
    assert not failures, "\n".join(failures)


def test_kv_of_a_structured_turn_is_not_reused_past_the_first_differing_id(v):
    """The live KV holds the REAL delimiter ids the model emitted; the client's next request
    echoes the same bytes as content.  Reuse must stop at the first differing id."""
    from mlx_vlm.generate.common import PromptCacheState

    failures = []
    for endpoint in ENDPOINTS:
        content, struct, twin = served_pair(v, endpoint)
        want = H.expected_ids(v, content.prompt, twin.prompt, [(SENT, XML)], twin.ids)
        d = H.first_diff(struct.ids, want)
        if not d < min(len(struct.ids), len(want)):
            raise H.HarnessError("the structured and replayed ids do not differ")
        state = PromptCacheState()
        state.token_ids = list(struct.ids)
        reuse = state.find_prefix_length(content.ids)
        if reuse != d:
            failures.append(
                f"{endpoint}: the session cache would reuse {reuse} ids but the ids first differ at {d} "
                "(the delimiter id the model generated vs the ordinary ids of the echoed text)"
            )
    assert not failures, "\n".join(failures)


def test_apc_serial_lookup_is_keyed_on_the_ordinary_ids(v):
    """The serial APC prefix lookup receives the NEW ids (the replayed XML as text)."""
    content, _struct, twin = served_pair(v, "chat")
    want = H.expected_ids(v, content.prompt, twin.prompt, [(SENT, XML)], twin.ids)
    seen = S.run_serial(v, content.prompt_obj)
    assert (
        seen["selector_tokens"] is not None
    ), f"the serial APC lookup was never reached (error={seen['error']})"
    assert seen["selector_tokens"] == want, H.describe_leak(
        v, seen["selector_tokens"], want
    )
