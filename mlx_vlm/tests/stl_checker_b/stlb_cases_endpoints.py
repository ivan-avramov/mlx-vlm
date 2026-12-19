"""Anthropic / Responses / media request builders (see stlb_cases for the chat ones)."""

from __future__ import annotations

import json
from typing import Dict, List

from stlb_cases import CHAT_SLOTS, chat_conversation, slot_values

ENDPOINT_SLOTS = {
    "chat": CHAT_SLOTS,
    "anthropic": [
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
    ],
    "responses": [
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
    ],
}


def anthropic_conversation(vals: Dict[str, str], *, thinking=None) -> dict:
    body = {
        "max_tokens": 16,
        "system": f"You are helpful. {vals['system']}",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"first question {vals['user_first']}"}
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": f"calling a tool {vals['assistant_content']}",
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": f"lookup{vals['tool_call_name']}",
                        "input": {
                            f"q{vals['tool_call_key']}": f"v {vals['tool_call_value']}",
                            "obj": {"k": f"j {vals['tool_call_json_value']}"},
                        },
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": f"result {vals['tool_result']}",
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": f"final question {vals['user']}"}],
            },
        ],
        "tools": [
            {
                "name": f"lookup{vals['schema_name']}",
                "description": f"Look things up {vals['schema_description']}",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        f"q{vals['schema_key']}": {
                            "type": "string",
                            "description": "the query",
                        }
                    },
                },
            }
        ],
    }
    if thinking is not None:
        body["enable_thinking"] = thinking
    return body


def responses_conversation(vals: Dict[str, str], *, thinking=None) -> dict:
    body = {
        "instructions": f"You are helpful. {vals['system']}",
        "max_output_tokens": 16,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"first question {vals['user_first']}",
                    }
                ],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": f"calling a tool {vals['assistant_content']}",
                    }
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": f"lookup{vals['tool_call_name']}",
                "arguments": json.dumps(
                    {
                        f"q{vals['tool_call_key']}": f"v {vals['tool_call_value']}",
                        "obj": {"k": f"j {vals['tool_call_json_value']}"},
                    }
                ),
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": f"result {vals['tool_result']}",
            },
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"final question {vals['user']}"}
                ],
            },
        ],
        "tools": [
            {
                "type": "function",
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
                },
            }
        ],
    }
    if thinking is not None:
        body["enable_thinking"] = thinking
    return body


CONVERSATION = {
    "chat": chat_conversation,
    "anthropic": anthropic_conversation,
    "responses": responses_conversation,
}


def anthropic_clean_bodies(img_url: str) -> Dict[str, dict]:
    b64 = img_url.split(",", 1)[1]
    return {
        "a_text": {
            "max_tokens": 16,
            "system": "Be brief.",
            "messages": [
                {"role": "user", "content": "Capital of France?"},
                {"role": "assistant", "content": "Paris."},
                {"role": "user", "content": [{"type": "text", "text": "And Italy?"}]},
            ],
        },
        "a_agentic": anthropic_conversation(slot_values()),
        "a_image": {
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64,
                            },
                        },
                    ],
                }
            ],
        },
    }


def responses_clean_bodies(img_url: str) -> Dict[str, dict]:
    return {
        "r_text": {
            "instructions": "Be brief.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Capital of France?"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Paris."}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "And Italy?"}],
                },
            ],
        },
        "r_agentic": responses_conversation(slot_values()),
        "r_image": {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is this?"},
                        {"type": "input_image", "image_url": img_url},
                    ],
                }
            ]
        },
    }


def _img(u):
    return {"type": "image_url", "image_url": {"url": u}}


def _vid(p):
    return {"type": "video_url", "video_url": {"url": p}}


def chat_media_bodies(img_urls: List[str], videos: List[str]) -> Dict[str, dict]:
    out = {
        "image_one": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe it."},
                        _img(img_urls[0]),
                    ],
                }
            ]
        },
        "image_two_sizes": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare."},
                        _img(img_urls[0]),
                        {"type": "text", "text": "and"},
                        _img(img_urls[1]),
                    ],
                }
            ]
        },
        "image_with_history": {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Look."}, _img(img_urls[0])],
                },
                {"role": "assistant", "content": "A picture."},
                {"role": "user", "content": "Thanks."},
            ]
        },
    }
    if videos:
        out["video_one"] = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe it."},
                        _vid(videos[0]),
                    ],
                }
            ]
        }
    if len(videos) > 1:
        out["video_two"] = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare."},
                        _vid(videos[0]),
                        _vid(videos[1]),
                    ],
                }
            ]
        }
    for body in out.values():
        body.setdefault("max_tokens", 16)
    return out
