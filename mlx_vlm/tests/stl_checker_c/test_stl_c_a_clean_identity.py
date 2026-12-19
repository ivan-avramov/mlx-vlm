"""Track C, criterion 1(a): requests without a special-token literal keep today's ids.

"Today" is frozen in ``fixtures/today_ids.json`` (computed on the unmodified
tree by ``freeze_clean_fixtures.py``) and recomputed live from the plain string.
Text, tool calls, both thinking modes, batches, and render cost. Media (images,
video) do not exist for these two text-only models (see test 0).

Expected on the unmodified tree: all pass (identity controls).
"""

import json
import time

import pytest
import stl_c_cases as C
import stl_c_helpers as H


def _frozen(model):
    return json.loads((H.FIXTURES / "today_ids.json").read_text())["models"][model]


def _client_strings(conv):
    out = []
    for message in conv["messages"]:
        content = message.get("content")
        if isinstance(content, str):
            out.append(content)
        for key in ("reasoning_content",):
            if isinstance(message.get(key), str):
                out.append(message[key])
        for call in message.get("tool_calls") or []:
            out.append(call["function"]["name"])
            out.append(json.dumps(call["function"]["arguments"]))
    for tool in conv.get("tools") or []:
        out.append(json.dumps(tool))
    return out


@pytest.mark.parametrize("name", sorted(C.clean_conversations()))
def test_the_clean_set_really_has_no_literal(stack, name):
    """The 'clean' requests quote no special or added token of this model."""
    conv = C.clean_conversations()[name]
    for text in _client_strings(conv):
        for spelling in stack.spellings:
            assert spelling not in text, (name, spelling)


@pytest.mark.parametrize("name", sorted(C.clean_conversations()))
def test_clean_requests_are_byte_identical_to_today(stack, name):
    """1(a): ids equal the frozen ids of the unmodified tree and the live plain
    string path, in every template-kwargs set (both thinking modes)."""
    frozen = _frozen(stack.model)["clean"]
    conv = C.clean_conversations()[name]
    for kwargs in C.clean_template_kwargs(stack.info["thinking"]):
        prompt = H.render(stack, conv["messages"], tools=conv.get("tools"), **kwargs)
        key = f"{name}|{C.kwargs_key(kwargs)}"
        got = H.served(stack, prompt)
        assert got == frozen[key], f"{stack.model} {key}: differs from the frozen ids"
        assert got == H.served(stack, str(prompt)), key
        assert got == H.direct_today(stack, str(prompt)), key


def test_clean_batch_rows_are_each_todays_ids_and_masks(stack):
    """1(a)/2c: a batch of clean requests: each row's logical ids are today's, the
    masks cover exactly them, and the padding side is today's."""
    convs = C.clean_conversations()
    prompts = [
        H.render(stack, convs[n]["messages"], tools=convs[n].get("tools"))
        for n in ("single", "unicode_and_spacing", "near_misses")
    ]
    batch = H.prepare(stack, prompts)
    reference = H.prepare(stack, [str(p) for p in prompts])
    assert batch["input_ids"].tolist() == reference["input_ids"].tolist()
    assert batch["attention_mask"].tolist() == reference["attention_mask"].tolist()
    for row, prompt in enumerate(prompts):
        mask = batch["attention_mask"][row].tolist()
        ids = [t for t, m in zip(batch["input_ids"][row].tolist(), mask) if m]
        assert ids == H.direct_today(stack, str(prompt))


def test_task_model_ignores_thinking_kwargs_and_the_other_has_two_modes(stack):
    """The thinking kwargs change the thinking model's ids and only its."""
    msgs = [{"role": "user", "content": "Explain KV caches briefly."}]
    ids = {
        mode: H.served(stack, H.render(stack, msgs, enable_thinking=mode))
        for mode in (True, False)
    }
    assert (ids[True] != ids[False]) is stack.info["thinking"]


def test_clean_render_cost_grows_linearly_with_the_message_count(stack):
    """Round-1 finding of delivery 1 (a quadratic provenance render), for these
    two templates: 4x the messages costs under 10x the time and 1 200 messages
    render and encode in well under 5 s."""

    def history(turns):
        messages = [{"role": "system", "content": "sys"}]
        for i in range(turns):
            messages.append({"role": "user", "content": f"q{i} " + "word " * 40})
            messages.append(C.tool_call_message(arguments={"a": "b" * 50, "n": i}))
            messages.append({"role": "tool", "content": "result " * 60})
        messages.append({"role": "user", "content": "final"})
        return messages

    def cost(turns):
        best = None
        for _ in range(2):
            start = time.perf_counter()
            prompt = H.render(stack, history(turns), tools=[C.base_tool()])
            H.served(stack, prompt)
            took = time.perf_counter() - start
            best = took if best is None else min(best, took)
        return best

    cost(20)  # warm up
    small, large = cost(100), cost(400)
    assert large < 5.0, f"1 201 messages took {large:.2f}s"
    assert (
        large < 10 * small + 0.3
    ), f"x{large / small:.1f} for x4 the input ({small:.3f}s -> {large:.3f}s)"
