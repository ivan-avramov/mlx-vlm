"""Track C, fix round 1 check: item 4. The two text adapters, called directly,
render every odd shape exactly as the real template does (or the template itself
raises). Independent of the implementer's own cases; every shape here is mine.
"""

import pytest
import stl_c_cases as C
import stl_c_helpers as H

TOOL = C.base_tool


def _tool(**fn):
    t = TOOL()
    t["function"].update(fn)
    return [t]


def _call(name="read_file", arguments=None, content=""):
    return C.tool_call_message(name=name, arguments=arguments, content=content)


def odd_shapes():
    s = {}
    for label, value in [
        ("true", True),
        ("list", ["a"]),
        ("str", "x"),
        ("none", None),
        ("int", 3),
        ("empty_map", {}),
    ]:
        s[f"params_{label}"] = ([C.HI], _tool(parameters=value))
    s["props_list"] = (
        [C.HI],
        _tool(parameters={"type": "object", "properties": ["a"], "required": "p"}),
    )
    s["props_value_not_map"] = (
        [C.HI],
        _tool(parameters={"type": "object", "properties": {"p": "string"}}),
    )
    s["required_int"] = (
        [C.HI],
        _tool(parameters={"type": "object", "properties": {}, "required": 3}),
    )
    s["description_int"] = ([C.HI], _tool(description=5))
    s["name_int"] = ([C.HI], _tool(name=5))
    for label, value in [
        ("list", ["a", 1]),
        ("int", 7),
        ("none", None),
        ("map", {"k": 1}),
    ]:
        s[f"user_content_{label}"] = ([{"role": "user", "content": value}], None)
        s[f"asst_content_{label}"] = (
            [C.HI, {"role": "assistant", "content": value}, C.GO],
            None,
        )
        s[f"asst_last_content_{label}"] = (
            [C.HI, {"role": "assistant", "content": value}],
            None,
        )
        s[f"asst_call_content_{label}"] = (
            [C.HI, _call(content=value), {"role": "tool", "content": "ok"}, C.GO],
            [TOOL()],
        )
        s[f"tool_result_{label}"] = (
            [C.HI, _call(), {"role": "tool", "content": value}],
            [TOOL()],
        )
        if value is None:
            # the served path renders this fine (see the probe file's
            # test_none_system_content_still_gets_the_oracle); the bare adapter
            # called on raw messages declines it, which falls back safely
            continue_system = False
        else:
            continue_system = True
        if continue_system:
            s[f"system_{label}"] = ([{"role": "system", "content": value}, C.HI], None)
            s[f"system_tools_{label}"] = (
                [{"role": "system", "content": value}, C.HI],
                [TOOL()],
            )
        s[f"reasoning_{label}"] = (
            [
                C.HI,
                {"role": "assistant", "content": "a", "reasoning_content": value},
                C.GO,
            ],
            None,
        )
    for label, value in [("str", "abc"), ("map", {"a": 1}), ("list", [1]), ("int", 4)]:
        s[f"tool_calls_{label}"] = (
            [
                C.HI,
                {"role": "assistant", "content": "x", "tool_calls": value},
                C.GO,
            ],
            None,
        )
    s["call_args_str"] = ([C.HI, _call(arguments="{}"), C.GO], [TOOL()])
    s["call_args_list"] = ([C.HI, _call(arguments=["a"]), C.GO], [TOOL()])
    s["call_name_int"] = ([C.HI, _call(name=3), C.GO], [TOOL()])
    s["call_item_str"] = (
        [C.HI, {"role": "assistant", "content": "", "tool_calls": ["abc"]}, C.GO],
        [TOOL()],
    )
    s["call_item_noargs"] = (
        [
            C.HI,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "f"}}],
            },
            C.GO,
        ],
        [TOOL()],
    )
    s["call_args_nested"] = (
        [C.HI, _call(arguments={"a": {"b": [1, None, True, 2.5]}}), C.GO],
        [TOOL()],
    )
    s["role_odd"] = ([C.HI, {"role": "developer", "content": "z"}, C.GO], None)
    s["tool_no_content"] = ([C.HI, _call(), {"role": "tool"}], [TOOL()])
    return s


SHAPES = odd_shapes()
KEYS = {
    H.THINKING_MODEL: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
    H.TASK_MODEL: "Qwen2.5-1.5B-Instruct-4bit",
}


@pytest.mark.parametrize("name", sorted(SHAPES))
@pytest.mark.parametrize("model", [H.THINKING_MODEL, H.TASK_MODEL])
def test_adapter_renders_every_odd_shape_as_the_template(model, name):
    from mlx_vlm import prompt_provenance as pp

    stack = H.load_stack(model)
    messages, tools = SHAPES[name]
    from mlx_vlm.prompt_utils import _sort_tool_schema_keys

    kwargs = {}
    if tools is not None:
        kwargs["tools"] = _sort_tool_schema_keys(tools)
    tp = getattr(stack.proc, "tokenizer", None) or stack.proc
    try:
        real = tp.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )
    except Exception as exc:  # noqa: BLE001
        real_error = type(exc).__name__
    else:
        real_error = None
    profile = pp.match_profile(
        pp._template_of(stack.proc, stack.tok), stack.tok, stack.proc
    )
    assert profile is not None
    adapter = pp._ADAPTERS[profile.adapter]
    try:
        segments = adapter(messages, kwargs, True, tp)
    except Exception as exc:  # noqa: BLE001
        if real_error is not None:
            return  # the template rejects the shape too
        pytest.fail(f"the template renders the shape; the adapter raised {exc!r}")
    if real_error is not None:
        pytest.fail(f"the template raises {real_error}; the adapter rendered")
    assert "".join(t for t, _ in segments) == real
