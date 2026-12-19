"""Request builders for the STL checker tests (one payload slot at a time)."""

from __future__ import annotations

import json
from typing import Dict, Optional

PLAIN = "plain"

# every payload field of scope 1 that a client controls, on the chat route
CHAT_SLOTS = [
    "system",
    "user_first",
    "user",
    "tool_result",
    "tool_call_name",
    "tool_call_key",
    "tool_call_value",
    "tool_call_json_value",
    "schema_name",
    "schema_description",
    "schema_key",
    "assistant_content",
    "reasoning_content",
]


def slot_values(active: Optional[str] = None, value: str = "") -> Dict[str, str]:
    vals = {s: PLAIN for s in CHAT_SLOTS}
    if active is not None:
        vals[active] = value
    return vals


def chat_conversation(vals: Dict[str, str], *, with_tools: bool = True, thinking=None):
    """A full agentic conversation: system, user, assistant(content + reasoning +
    structured tool call), tool result, final user — every field carries ``vals[slot]``.

    ``user_part_split`` is two adjacent text parts of the first user message, the value
    being ``"<head>|<tail>"`` split at the pipe-less middle (see ``split_value``)."""
    first = f"first question {vals['user_first']}"
    parts = None
    if (
        vals.get("user_part_split", PLAIN) != PLAIN
    ):  # unreachable slot, kept for the control test
        head, tail = vals["user_part_split"].split("\x00")
        parts = [
            {"type": "text", "text": f"split {head}"},
            {"type": "text", "text": f"{tail} end"},
        ]
    messages = [
        {"role": "system", "content": f"You are helpful. {vals['system']}"},
        {"role": "user", "content": parts if parts else first},
        {
            "role": "assistant",
            "content": f"calling a tool {vals['assistant_content']}",
            "reasoning_content": f"plan {vals['reasoning_content']}",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": f"lookup{vals['tool_call_name']}",
                        "arguments": json.dumps(
                            {
                                f"q{vals['tool_call_key']}": f"v {vals['tool_call_value']}",
                                "obj": {"k": f"j {vals['tool_call_json_value']}"},
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": f"result {vals['tool_result']}",
        },
        {"role": "user", "content": f"final question {vals['user']}"},
    ]
    body: dict = {"messages": messages, "max_tokens": 16}
    if with_tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": f"lookup{vals['schema_name']}",
                    "description": f"Look things up {vals['schema_description']}",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            f"q{vals['schema_key']}": {
                                "type": "string",
                                "description": "the query",
                            }
                        },
                        "required": [],
                    },
                },
            }
        ]
    if thinking is not None:
        body["enable_thinking"] = thinking
    return body


def split_value(token: str) -> str:
    """A token spelled across two adjacent text parts of one message."""
    mid = len(token) // 2
    return token[:mid] + "\x00" + token[mid:]


# ------------------------------------------------------------- clean (literal-free) cases

CLEAN_TEXT_CASES: Dict[str, dict] = {
    "single_user": {
        "messages": [{"role": "user", "content": "Hello there, how are you?"}]
    },
    "system_user": {
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Name three colours."},
        ]
    },
    "multi_turn": {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Capital of France?"},
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "And of Italy?"},
        ]
    },
    "assistant_with_reasoning": {
        "messages": [
            {"role": "user", "content": "2+2?"},
            {
                "role": "assistant",
                "content": "4",
                "reasoning_content": "Add two and two.",
            },
            {"role": "user", "content": "times three?"},
        ]
    },
    "assistant_inline_thinking_block": {
        "messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "<think>add</think>\n\n4"},
            {"role": "user", "content": "times three?"},
        ]
    },
    "two_leading_system_messages": {
        "messages": [
            {"role": "system", "content": "  First rule.  "},
            {"role": "developer", "content": "Second rule."},
            {"role": "user", "content": "Name three colours."},
        ]
    },
    "system_content_parts": {
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Part one."},
                    {"type": "text", "text": "Part two."},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "Hi."}]},
        ]
    },
    "unicode_and_spacing": {
        "messages": [
            {"role": "user", "content": "  naïve café — 你好 🙂\n\n\tindented  text  "},
        ]
    },
    "near_miss_spellings": {
        "messages": [
            {
                "role": "user",
                "content": (
                    "angle brackets <|im_start and |im_end|> and <im_end> and <|image_pad| "
                    "and < think > and </ think> and <tool_call and tool_call> and "
                    "<|IM_START|> and <|im_start|"
                ),
            }
        ]
    },
    "agentic_tool_history": chat_conversation(slot_values(), with_tools=True),
    "agentic_no_tools_schema": chat_conversation(slot_values(), with_tools=False),
    "long_code_text": {
        "messages": [
            {
                "role": "user",
                "content": "def f(x):\n    return {'a': [1, 2, 3], \"b\": x ** 2}  # <html><b>bold</b></html>\n"
                * 40,
            }
        ]
    },
}

THINKING_VARIANTS = {
    "default": {},
    "thinking_on": {"enable_thinking": True},
    "thinking_off": {"enable_thinking": False},
    # this template's own switches (it differs by 11 lines from the Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed template)
    "effort_medium": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
    "effort_low": {  # allow-shorthand
        "chat_template_kwargs": {"reasoning_effort": "low"}  # allow-shorthand
    },
    "preserve_thinking_off": {"chat_template_kwargs": {"preserve_thinking": False}},
}


def clean_body(case: str, variant: str) -> dict:
    body = json.loads(json.dumps(CLEAN_TEXT_CASES[case]))
    body.setdefault("max_tokens", 16)
    body.update(THINKING_VARIANTS[variant])
    return body
