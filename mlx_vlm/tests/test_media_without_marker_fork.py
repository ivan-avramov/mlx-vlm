"""Media given beside the messages goes to a user turn, and a forced tool
instruction leaves the user's text as it came (docs/upstream-bugs.md, items 25
and 26).

Upstream gives such media to the last turn that is not a system, assistant or
tool turn. After a developer turn, say, that turn takes it, and the formats add
a placeholder on a user turn only: the model never sees the media.
"""

import logging

import pytest

from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.tools.policy import _with_tool_choice_instruction

USER = {"role": "user", "content": "look"}
DEVELOPER = {"role": "developer", "content": "be brief"}
SYSTEM = {"role": "system", "content": "s"}
ASSISTANT = {"role": "assistant", "content": "ok"}


def render(model_type, prompt, **media):
    return apply_chat_template(
        None, {"model_type": model_type}, prompt, return_messages=True, **media
    )


def parts(message, kind):
    content = message["content"]
    if isinstance(content, str):
        return content.count(f"<{kind}>") + content.count(f"<|{kind}_1|>")
    return sum(part.get("type") == kind for part in content)


def placed(messages, kind):
    return [parts(message, kind) for message in messages]


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3_5", "gemma4"])
@pytest.mark.parametrize("other", [DEVELOPER, {"role": "critic", "content": "hm"}])
def test_a_clip_goes_to_the_user_turn_before_another_role(model_type, other):
    """The clip went to the later turn and got no placeholder there."""
    messages = render(model_type, [SYSTEM, USER, other], video="v.mp4")
    assert placed(messages, "video") == [0, 1, 0]


@pytest.mark.parametrize(
    "kind, media",
    [("image", {"num_images": 1}), ("audio", {"num_audios": 1})],
)
def test_a_picture_and_a_sound_go_to_the_user_turn_too(kind, media):
    messages = render("gemma4", [USER, DEVELOPER], **media)
    assert placed(messages, kind) == [1, 0]


def test_the_last_user_turn_takes_it():
    messages = render("qwen3_5", [USER, ASSISTANT, USER, DEVELOPER], video="v.mp4")
    assert placed(messages, "video") == [0, 0, 1, 0]
    messages = render("qwen3_5", [SYSTEM, USER], video="v.mp4")
    assert placed(messages, "video") == [0, 1]
    messages = render("qwen3_5", ["one", ASSISTANT, "two"], video="v.mp4")
    assert placed(messages, "video") == [0, 0, 1]


def test_a_marked_clip_keeps_its_turn():
    clip = {"type": "video_url", "video_url": {"url": "a.mp4"}}
    first = {"role": "user", "content": [clip, {"type": "text", "text": "hi"}]}
    messages = render("qwen3_5", [first, ASSISTANT, USER, DEVELOPER], video=["a.mp4"])
    assert placed(messages, "video") == [1, 0, 0, 0]


WARNING = "The prompt has no placeholder for the"


@pytest.mark.parametrize(
    "prompt",
    [
        [SYSTEM],
        [SYSTEM, ASSISTANT],
        [DEVELOPER],
        SYSTEM,
        DEVELOPER,
        ASSISTANT,
    ],
    ids=[
        "system",
        "system-assistant",
        "developer",
        "one-system",
        "one-developer",
        "one-assistant",
    ],
)
def test_without_a_user_turn_nothing_is_placed_and_a_warning_says_so(prompt, caplog):
    """As upstream: no placeholder. The fork adds the warning."""
    with caplog.at_level(logging.WARNING, logger="mlx_vlm.prompt_utils"):
        messages = render("qwen3_5", prompt, video="v.mp4", num_images=2)
    assert sum(placed(messages, "video")) == 0
    assert sum(placed(messages, "image")) == 0
    assert f"{WARNING} 2 image(s), 1 video(s)" in caplog.text


EMPTY_TOOL_FIELDS = [
    {"tool_calls": []},
    {"tool_calls": None},
    {"tool_call_id": None},
    {"tool_calls": [], "tool_call_id": None},
]


@pytest.mark.parametrize("fields", EMPTY_TOOL_FIELDS)
@pytest.mark.parametrize("as_list", [True, False])
def test_a_user_turn_with_empty_tool_fields_is_a_user_turn(fields, as_list, caplog):
    """Upstream passes it through as a tool message, which shows no media."""
    user = {**USER, **fields}
    prompt = [user, DEVELOPER] if as_list else user
    with caplog.at_level(logging.WARNING, logger="mlx_vlm.prompt_utils"):
        messages = render("qwen3_vl", prompt, video="v.mp4", num_images=1)
    assert placed(messages, "video")[0] == 1
    assert placed(messages, "image")[0] == 1
    assert sum(placed(messages, "video")) == sum(placed(messages, "image")) == 1
    assert messages[0] == render("qwen3_vl", USER, video="v.mp4", num_images=1)[0]
    assert WARNING not in caplog.text


CALL = {"id": "1", "type": "function", "function": {"name": "f", "arguments": {}}}
TOOL_MESSAGES = {
    "tool": {"role": "tool", "content": "result", "tool_call_id": "1"},
    "assistant-call": {"role": "assistant", "content": "", "tool_calls": [CALL]},
    "user-call": {"role": "user", "content": "look", "tool_calls": [CALL]},
    "user-result": {"role": "user", "content": "result", "tool_call_id": "1"},
}


@pytest.mark.parametrize("name", sorted(TOOL_MESSAGES))
@pytest.mark.parametrize("shape", ["one", "list", "before-developer"])
def test_a_tool_message_shows_no_media_and_a_warning_says_so(name, shape, caplog):
    """It goes to the template as it is. Upstream gives it the media in silence."""
    message = TOOL_MESSAGES[name]
    prompt = {
        "one": message,
        "list": [message],
        "before-developer": [message, DEVELOPER],
    }[shape]
    with caplog.at_level(logging.WARNING, logger="mlx_vlm.prompt_utils"):
        messages = render("qwen3_vl", prompt, video="v.mp4", num_images=1)
    assert sum(placed(messages, "video")) == sum(placed(messages, "image")) == 0
    assert f"{WARNING} 1 image(s), 1 video(s)" in caplog.text


def test_a_tool_message_after_a_user_turn_leaves_the_media_there(caplog):
    tool = TOOL_MESSAGES["tool"]
    with caplog.at_level(logging.WARNING, logger="mlx_vlm.prompt_utils"):
        messages = render("qwen3_vl", [USER, ASSISTANT, tool], video="v.mp4")
    assert placed(messages, "video") == [1, 0, 0]
    assert WARNING not in caplog.text


# What apply_chat_template returned at 6fd8fb5d, before the fork chose the
# turn: these formats render their last message only, and upstream's choice of
# turn stands for them.
LAST_MESSAGE_FORMATS = {
    "paligemma": {
        "user-developer": "<image>be brief",
        "developer": "<image>be brief",
        "one-developer": "<image>be brief",
        "user-assistant": "ok",
        "system-user": "<image>look",
        "user-developer-user": "<image>look",
        "developer-user-assistant": "ok",
        "text": "<image>look",
    },
    "florence2": {
        "user-developer": "be brief",
        "developer": "be brief",
        "one-developer": "be brief",
        "user-assistant": "ok",
        "system-user": "look",
        "user-developer-user": "look",
        "developer-user-assistant": "ok",
        "text": "look",
    },
}
LAST_MESSAGE_FORMATS["falcon_ocr"] = LAST_MESSAGE_FORMATS["florence2"]
LAST_MESSAGE_PROMPTS = {
    "user-developer": [USER, DEVELOPER],
    "developer": [DEVELOPER],
    "one-developer": DEVELOPER,
    "user-assistant": [USER, ASSISTANT],
    "system-user": [SYSTEM, USER],
    "user-developer-user": [USER, DEVELOPER, USER],
    "developer-user-assistant": [DEVELOPER, USER, ASSISTANT],
    "text": "look",
}
# The prompts whose picture is on a message that is not rendered.
NOT_RENDERED = ("user-assistant", "developer-user-assistant")


@pytest.mark.parametrize("model_type", sorted(LAST_MESSAGE_FORMATS))
@pytest.mark.parametrize("name", sorted(LAST_MESSAGE_PROMPTS))
def test_a_format_that_renders_its_last_message_keeps_its_prompt(
    model_type, name, caplog
):
    """The rendered string, not the messages: the marker must reach it."""
    with caplog.at_level(logging.WARNING, logger="mlx_vlm.prompt_utils"):
        rendered = apply_chat_template(
            None, {"model_type": model_type}, LAST_MESSAGE_PROMPTS[name], num_images=1
        )
    assert rendered == LAST_MESSAGE_FORMATS[model_type][name]
    # The warning follows what the prompt holds. A format that marks no
    # picture at all leaves it to its processor and is not warned about.
    lost = model_type == "paligemma" and name in NOT_RENDERED
    assert (f"{WARNING} 1 image(s)" in caplog.text) == lost


@pytest.mark.parametrize(
    "prompt, media",
    [
        ([USER, DEVELOPER], {"video": "v.mp4", "num_images": 1}),
        ([SYSTEM], {}),
        (SYSTEM, {}),
        (USER, {"video": "v.mp4"}),
        ("look", {"num_audios": 1}),
        # This format has no clips at all: nothing to say about their turn.
        ([SYSTEM], {"video": "v.mp4", "model_type": "gemma3"}),
    ],
)
def test_no_warning_where_a_user_turn_takes_it_or_nothing_is_given(
    prompt, media, caplog
):
    media = dict(media)
    model_type = media.pop("model_type", "qwen3_5")
    with caplog.at_level(logging.WARNING, logger="mlx_vlm.prompt_utils"):
        render(model_type, prompt, **media)
    assert WARNING not in caplog.text


CODE = "    value = 1"


def test_a_forced_tool_call_keeps_the_indentation_of_a_text_part():
    """Upstream strips the joined text, and with it the start of the user's."""
    turn = {
        "role": "user",
        "content": [{"type": "text", "text": CODE}, {"type": "image"}],
    }
    (forced,) = _with_tool_choice_instruction([turn], "Call it.")
    assert forced["content"] == [
        {"type": "text", "text": f"{CODE}\n\nCall it."},
        {"type": "image"},
    ]
    assert turn["content"][0]["text"] == CODE


def test_a_forced_tool_call_keeps_the_indentation_of_plain_text():
    system, user = _with_tool_choice_instruction(
        [{"role": "system", "content": "  rules"}, {"role": "user", "content": CODE}],
        "Call it.",
    )
    assert system["content"] == "  rules\n\nCall it."
    assert user["content"] == f"{CODE}\n\nCall it."


@pytest.mark.parametrize("empty", ["", "  \n", None])
def test_a_forced_tool_call_on_empty_text_is_the_instruction_alone(empty):
    turn = {"role": "user", "content": [{"type": "text", "text": empty or ""}]}
    (forced,) = _with_tool_choice_instruction([turn], "Call it.")
    assert forced["content"] == [{"type": "text", "text": "Call it."}]
    system, user = _with_tool_choice_instruction(
        [
            {"role": "system", "content": empty},
            {"role": "user", "content": empty or ""},
        ],
        "Call it.",
    )
    assert system["content"] == "Call it."
    assert user["content"] == "Call it."
