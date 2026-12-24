"""The chat route gives a request's audio and videos to the model (C495).

It handed over the images only, so a model answered about a clip it never received.
"""

import contextlib
import sys
from io import BytesIO
from queue import Queue
from types import SimpleNamespace as NS

import mlx.core as mx
import pytest
from fastapi import HTTPException

from mlx_vlm.generate import PromptCacheState
from mlx_vlm.generate import dispatch as dispatch_module
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.server import generation
from mlx_vlm.server.request_normalization import _chat_message_to_prompt
from mlx_vlm.tests.test_batch_settings_fork import drain, running, worker  # noqa: F401
from mlx_vlm.tests.test_generate import mock_processor  # noqa: F401
from mlx_vlm.tests.test_models import build_config, model_case
from mlx_vlm.tests.test_session_media_identity_fork import generate
from mlx_vlm.tools.policy import _with_tool_choice_instruction


@pytest.fixture(autouse=True)
def _no_wired_limit(monkeypatch):
    monkeypatch.setattr(
        dispatch_module, "wired_limit", lambda *args: contextlib.nullcontext()
    )


@pytest.mark.parametrize(
    "media",
    [
        {"audio": [BytesIO(b"sound")]},
        {"videos": ["clip.mp4"]},
        {"images": ["a.png"], "audio": ["a.wav"], "videos": ["b.mp4"]},
        {},
    ],
)
def test_a_chat_request_reaches_the_model_with_all_its_media(
    worker, monkeypatch, media  # noqa: F811
):
    gen, _ = worker
    gen.vision_cache = None
    seen, chosen, start = [], [], gen._initialize_model

    def initialize():
        start()
        gen.model.set_modality = lambda **kinds: chosen.append(kinds)

    gen._initialize_model = initialize

    def stream(**kwargs):
        seen.append({key: kwargs.get(key) for key in ("image", "audio", "video")})
        return iter(())

    monkeypatch.setattr(sys.modules["mlx_vlm.generate"], "stream_generate", stream)
    queue = Queue()
    gen.requests.put(
        generation.QueuedGenerationRequest(
            rqueue=queue,
            raw_inputs={"input_ids": mx.array([[1]])},
            prompt_tokens=1,
            args=generation.GenerationArguments(max_tokens=1),
            prompt="hi",
            prompt_cache_state=PromptCacheState(),
            **{"images": None, **media},
        )
    )
    with running(gen):
        drain(queue)
    assert seen == [
        {
            "image": media.get("images"),
            "audio": media.get("audio"),
            "video": media.get("videos"),
        }
    ]
    # The batch route never picks an adapter for text: a sound's must not stay.
    assert chosen == ([{"has_image": True}] if "audio" in media else [])


SOUND, WORD = 51, 7


@pytest.fixture(scope="module")
def inkling():
    from mlx_vlm.models import inkling

    config = build_config(inkling, model_case("inkling")["config"])
    config.audio_token_id = SOUND
    return inkling.Model(config)


def clips(model, *values):
    """One frame of sound for each value."""
    bins = model.config.audio_config.n_mel_bins
    rows = [mx.full((1, 1, bins), value, mx.int32) for value in values]
    return dict(
        audio_input_ids=mx.concatenate(rows, axis=1),
        audio_input_ids_mask=mx.ones((1, len(values)), mx.bool_),
    )


def test_an_edit_between_two_clips_does_not_shift_the_second(
    inkling, mock_processor  # noqa: F811
):
    state, sound = PromptCacheState(), clips(inkling, 0, 1)
    generate(inkling, mock_processor, [1, SOUND, 2, SOUND, 3], state, **sound)
    edited = [1, SOUND, WORD, SOUND, 3, 4]
    turn = generate(inkling, mock_processor, edited, state, **sound)
    fresh = generate(inkling, mock_processor, edited, **sound)
    assert turn.cached_tokens == 0
    assert mx.array_equal(turn.logprobs, fresh.logprobs)


def test_a_chat_goes_on_after_a_clip(mock_processor):  # noqa: F811
    """MiMo-V2 refuses sound without a placeholder, as in a text-only follow-up."""
    from mlx_vlm.models import mimo_v2

    config = build_config(mimo_v2, model_case("TestModels.mimo_v2")["config"])
    model = mimo_v2.Model(config)
    sound = dict(audio_codes=mx.array([[1, 2], [3, 4], [5, 6], [7, 8]]))
    slots = model.encode_audio(sound["audio_codes"]).shape[0]
    state = PromptCacheState()
    ids = [1] + [config.audio_token_id] * slots + [2, 3]
    generate(model, mock_processor, ids, state, **sound)
    ids = state.token_ids + [4]
    turn = generate(model, mock_processor, ids, state, **sound)
    assert turn.cached_tokens == len(ids) - 1
    fresh = generate(model, mock_processor, ids, **sound)
    assert mx.allclose(turn.logprobs, fresh.logprobs, atol=1e-4)


def test_sound_without_a_known_placeholder_is_read_again(
    inkling, mock_processor, monkeypatch  # noqa: F811
):
    """Some models do not name one: the part after the prefix can hold sound."""
    sound, state = clips(inkling, 0), PromptCacheState()
    generate(inkling, mock_processor, [1, SOUND, 2, 3], state, **sound)
    # The model still finds its sound, but its config does not name the token.
    embed = type(inkling).get_input_embeddings

    def embed_with_the_token(self, *args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(self.config, "audio_token_id", SOUND)
            return embed(self, *args, **kwargs)

    monkeypatch.setattr(type(inkling), "get_input_embeddings", embed_with_the_token)
    monkeypatch.setattr(inkling.config, "audio_token_id", None)
    ids = state.token_ids + [4]
    assert generate(inkling, mock_processor, ids, state, **sound).cached_tokens == 0
    # A text chat on the same model keeps its reuse.
    state = PromptCacheState()
    generate(inkling, mock_processor, [1, 2, 3], state)
    ids = state.token_ids + [4]
    assert generate(inkling, mock_processor, ids, state).cached_tokens == len(ids) - 1


def test_video_without_a_known_placeholder_is_read_again():
    """The rule for sound holds for video, however the processor packs it."""
    unmarked = dispatch_module._has_unmarked_media
    video = {"pixel_values_videos": mx.zeros((1, 3)), "video_grid_thw": mx.ones((1, 3))}
    packed = {"pixel_values": mx.zeros(3)}
    images_only = NS(image_token_id=1)
    assert unmarked(images_only, video, None, None)
    assert unmarked(images_only, packed, None, ["clip.mp4"])
    assert not unmarked(images_only, packed, None, None)
    for name in ("video_token_id", "video_context_token_id"):
        assert not unmarked(NS(**{name: 1}), video, None, ["clip.mp4"])
    # A pruned clip has fewer cache rows than ids, so no rewind point is right.
    pruned = NS(video_context_token_id=1, video_pruning_rate=0.5)
    assert unmarked(pruned, video, None, ["clip.mp4"])
    assert not unmarked(pruned, packed, None, None)


def test_media_inputs_are_known_by_name():
    array = mx.zeros(1)
    names = """audio_codes input_features feature_attention_mask cached_audio_features
        cached_video_features pixel_values_videos video_pixel_values
        cached_image_features pixel_values image_grid_thw video_grid_thw""".split()
    sounds, videos = dispatch_module._sound_and_video_inputs(
        dict.fromkeys(names, array)
    )
    assert (sounds, videos) == (names[:4], names[4:7])


def test_earlier_speech_is_media_too():
    """LFM3 has one placeholder for sound it hears and one for sound it spoke."""
    ids = dispatch_module._apc.multimodal_token_ids_from_config
    assert ids(NS(audio_token_id=1, audio_out_token_id=2)) == {1, 2}


def test_every_chat_turn_picks_the_adapter_of_its_media(
    inkling, mock_processor, monkeypatch  # noqa: F811
):
    """One model picks its adapter by the media. A suffix has none, and a text
    chat must not go on with the adapter that another chat's sound left."""
    chosen, sound = [], clips(inkling, 0)
    monkeypatch.setattr(
        type(inkling), "set_modality", lambda _, **kinds: chosen.append(kinds), False
    )
    heard, text = PromptCacheState(), PromptCacheState()
    turns = (text, [1, 2, 3], {}), (heard, [1, SOUND, 2, 3], sound)
    for state, ids, media in turns:
        generate(inkling, mock_processor, ids, state, **media)
    for state, _, media in turns:
        ids = state.token_ids + [4]
        turn = generate(inkling, mock_processor, ids, state, **media)
        assert turn.cached_tokens == len(ids) - 1
    # Without sound the model keeps the adapter it is loaded with, the one for images.
    image = {"has_image": True, "has_audio": False}
    assert chosen == [image, {"has_image": False, "has_audio": True}] * 2


def test_a_message_can_be_a_clip_alone():
    from mlx_vlm.server.openai import _ensure_effective_input

    message = _chat_message_to_prompt({"role": "user", "content": [CLIP]})
    _ensure_effective_input([message], videos=["a.mp4"])
    with pytest.raises(HTTPException):
        _ensure_effective_input([{"role": "user", "content": ""}], videos=[])


def parts(message):
    content = message["content"]
    if isinstance(content, str):
        return content
    return [part.get("video") or part["type"] for part in content]


CLIP = {"type": "video_url", "video_url": {"url": "a.mp4"}}
SECOND_CLIP = {"type": "input_video", "video_url": "b.mp4"}
VOICE = {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
TEXT = {"type": "text", "text": "hi"}


def render(model_type, *contents, **media):
    roles = ("user", "assistant")
    messages = [{"role": "system", "content": "s"}] + [
        {"role": roles[i % 2], "content": content} for i, content in enumerate(contents)
    ]
    config = {"model_type": model_type}
    return [
        parts(message)
        for message in apply_chat_template(
            None, config, messages, return_messages=True, **media
        )
    ]


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe", "muse_glimmer"])
def test_a_clip_stays_on_the_turn_it_came_with(model_type):
    """Every message got every clip, so a second turn had too many placeholders."""
    turns = [CLIP, TEXT], "red", "more", "ok", [SECOND_CLIP, TEXT]
    assert render(model_type, *turns, video=["a.mp4", "b.mp4"], fps=[1, 2]) == [
        ["text"],
        ["a.mp4", "text"],
        ["text"],
        ["text"],
        ["text"],
        ["b.mp4", "text"],
    ]


def test_a_clip_without_a_marker_goes_to_the_last_user_turn():
    assert render("qwen3_5", "one", "ok", "two", video="a.mp4") == [
        ["text"],
        ["text"],
        ["text"],
        ["a.mp4", "text"],
    ]


def test_a_sound_stays_on_the_turn_it_came_with():
    """It moved to the newest turn, and the cached chat could not be reused."""
    turns = [VOICE, TEXT], "ok", "more", "ok", [VOICE, TEXT]
    kinds = [["audio" in content for content in render("gemma4", *turns, num_audios=2)]]
    assert kinds == [[False, True, False, False, False, True]]
    # This format numbers its sounds across the chat.
    assert render("phi4mm", *turns, num_audios=2) == [
        "s",
        "<|audio_1|>hi",
        "ok",
        "more",
        "ok",
        "<|audio_2|>hi",
    ]


def test_a_marker_without_its_sound_or_clip_adds_nothing():
    turns = [VOICE, VOICE, CLIP, TEXT], "ok", [VOICE, TEXT]
    assert render("gemma4", *turns, num_audios=1)[1].count("audio") == 1
    assert "audio" not in render("gemma4", *turns, num_audios=1)[3]
    assert render("gemma4", *turns)[1] == ["text"]


def test_the_server_keeps_the_turn_of_every_clip_and_sound():
    """The endpoint takes the payloads out of the messages and leaves markers."""
    unusable = {"type": "video_url", "video_url": {"url": ""}}
    turns = [[CLIP, TEXT], [VOICE, TEXT], [unusable, TEXT], [SECOND_CLIP, TEXT]]
    messages = [
        _chat_message_to_prompt({"role": "user", "content": content})
        for content in turns
    ]
    assert messages[2]["content"] == "hi"
    rendered = apply_chat_template(
        None,
        {"model_type": "gemma4"},
        messages,
        return_messages=True,
        num_audios=1,
        video=["a.mp4", "b.mp4"],
    )
    assert [sorted(parts(message)) for message in rendered] == [
        ["a.mp4", "text"],
        ["audio", "text"],
        ["text"],
        ["b.mp4", "text"],
    ]


def test_a_forced_tool_call_is_asked_for_on_the_newest_turn():
    """With a clip that turn is a list, and the text went to an older turn."""
    turns = [{"role": "user", "content": "old"}, {"role": "user", "content": [CLIP]}]
    messages = [_chat_message_to_prompt(turn) for turn in turns]
    old, new = _with_tool_choice_instruction(messages, "Call it.")
    assert old["content"] == "old"
    assert new["content"] == [{"type": "video"}, {"type": "text", "text": "Call it."}]
    assert messages[1]["content"] == [{"type": "video"}]


def test_frame_rates_must_match_the_videos():
    with pytest.raises(ValueError, match="2 fps values for 1 videos"):
        render("qwen3_5", [CLIP, TEXT], video=["a.mp4"], fps=[1, 2])


def test_another_threads_video_does_not_change_how_a_picture_is_read():
    """The chat route prepares a clip while request threads prepare pictures."""
    from concurrent.futures import ThreadPoolExecutor

    from mlx_vlm.models.nemotron_h_nano_omni import (
        image_processing_nemotron_h_nano_omni as module,
    )

    processor = module.NemotronHNanoOmniImageProcessor()
    with processor.video_mode(), ThreadPoolExecutor(1) as other:
        assert processor._is_video_mode
        assert not other.submit(lambda: processor._is_video_mode).result()
    assert not processor._is_video_mode


def test_a_shared_prefix_knows_the_sound_by_its_content(
    inkling, mock_processor, monkeypatch  # noqa: F811
):
    """Its key read one input name only, and most models use another."""
    seen, extra_hash = [], dispatch_module._apc.semantic_extra_hash

    def record(**kwargs):
        seen.append(extra_hash(**kwargs))
        return seen[-1]

    monkeypatch.setattr(dispatch_module._apc, "semantic_extra_hash", record)
    for value in (0, 1, 1):
        manager = dispatch_module._apc.APCManager(num_blocks=8, block_size=4)
        # Long enough that printing the array leaves the one difference out.
        sound = clips(inkling, *[0] * 600, value, *[0] * 600)
        ids = [1, *[SOUND] * 1201, 2, 3]
        generate(inkling, mock_processor, ids, apc_manager=manager, **sound)
    assert seen[0] != seen[1] == seen[2]
