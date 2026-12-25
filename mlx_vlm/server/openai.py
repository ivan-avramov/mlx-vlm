import asyncio
import base64
import binascii
import gc
import json
import logging
import math
import os
import random
import time
import uuid
from collections import OrderedDict  # Fork: _PREFILL_FLAG_CACHE LRU below
from contextlib import aclosing, suppress
from datetime import datetime
from functools import partial
from io import BytesIO
from pathlib import Path
from threading import Event  # Fork: cancel a queued request on disconnect.
from typing import Any, List, Optional, Tuple

import anyio
import mlx.core as mx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from ..apc import APCColdCapacityUnavailable  # Fork: retryable serial capacity error.
from ..generate import generate, stream_generate
from ..generate.edit_image import ImageEditRequest as CoreImageEditRequest
from ..generate.edit_image import edit_image
from ..generate.image import ImageGenerationRequest as CoreImageGenerationRequest
from ..generate.image import generate_image, parse_size
from ..generate.video import resolve_video_inputs
from ..prompt_provenance import (  # Fork (C461): shared encoder, provenance-aware scans
    encode_prompt_ids,
    trusted_view,
)
from ..prompt_utils import (  # Fork: THINKING_FORMATS / detect_thinking_format / get_cache_alignment_kwargs are fork-only (1c3f1e50)
    THINKING_FORMATS,
    apply_chat_template,
    detect_thinking_format,
    get_cache_alignment_kwargs,
)
from ..tools import (
    _infer_tool_parser_from_processor,
    _prepare_chat_tool_choice,
    load_tool_module,
)
from ..tools.streaming import ToolCallDeltaState
from ..tools.types import ToolCallParseError
from ..utils import prepare_inputs, sanitize_strict_json  # Fork: sanitize_strict_json
from . import compaction, continuation
from .cluster_types import GenerationProgress, PromptProgress
from .generation import draft_counters_of  # Fork (P426)
from .generation import name_request_for_policy  # Fork (M87 s2)
from .generation import (  # Fork: resolve_backend_label is fork-only — it reports the generation path that RAN
    GenerationMetrics,
    PromptTooLongError,
    _build_metrics_envelope,
    _count_prompt_tokens,
    resolve_backend_label,
)
from .request_normalization import (  # Fork: _strip_assistant_thinking lives here, re-exported by mlx_vlm.server # noqa: F401
    _chat_message_to_prompt,
    _normalize_instruction_messages,
    _strip_assistant_thinking,
    assistant_thinking_stripped_view,
    chat_compaction_enabled,
    model_thinking_formats,
    strip_prior_assistant_thinking,
    validate_chat_context_management,
)
from .responses_state import (  # Fork: _CONTENT_MARKERS is fork-only (08723a3f's marker-set union); Fork: _step_thinking_state is fork-only — the positional opener scan that supersedes upstream's ThinkingStreamState.feed on the streaming chat path when the model ships no parse_response template
    _CONTENT_MARKERS,
    ResponseTemplateStreamState,
    ThinkingStreamState,
    ToolCallStreamState,
    _normalize_response_input,
    _parse_response_template,
    _partial_tag_start_pos,
    _response_chain_items,
    _response_function_call_name,
    _response_items_to_chat,
    _response_output_items_from_text,
    _response_tool_registry,
)
from .responses_state import _sse_event as _response_sse_event
from .responses_state import (  # Fork: _CONTENT_MARKERS is fork-only (08723a3f's marker-set union); Fork: _step_thinking_state is fork-only — the positional opener scan that supersedes upstream's ThinkingStreamState.feed on the streaming chat path when the model ships no parse_response template
    _step_thinking_state,
    _store_response,
    finish_content_streams,
    make_response_stream_state,
    parse_assistant_tool_calls,
    prompt_has_open_thinking,
    response_store,
    response_store_lock,
    strip_protocol_markers,
)
from .runtime import runtime
from .schemas import (  # Fork: adds the /v1/completions response models and ChatStreamChunk.to_sse_json's callers
    ChatChoice,
    ChatLogprobs,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatStreamChoice,
    ChatStreamChunk,
    CompactRequest,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    CompletionStreamChoice,
    CompletionStreamChunk,
    ContentPartOutputText,
    GenerationTimings,
    ImageEditRequest,
    ImageEditResponse,
    ImageEditResponseData,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageGenerationResponseData,
    InputAudio,
    OpenAIRequest,
    OpenAIResponse,
    OpenAIUsage,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseInProgressEvent,
    ResponseOutputTextDoneEvent,
    StreamingTimings,
    UsageStats,
)
from .session_manager import (  # noqa: F401  # Fork: fork-only session store
    _resolve_chat_id,
    _resolve_session,
)

logger = logging.getLogger("mlx_vlm.server")

_INHERIT_ADAPTER = None
get_cached_model = None
_build_gen_args = None
_read_tenant_id = None
_preflight_stream_context_budget = None
_split_thinking = None
_count_thinking_tag_tokens = None
_make_logprob_content = None
_AUDIO_REFERENCE_PREFIXES = ("http://", "https://", "file://", "/", "./", "../")
_AUDIO_REFERENCE_SUFFIXES = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm")
_MISSING_INPUT_DETAIL = (
    "Request must include at least one non-empty message content or media input."
)


async def _with_keepalives(source):
    """Send idle SSE comments while keeping the same pending producer read."""
    interval = float(os.environ.get("MLX_VLM_STREAM_KEEPALIVE_INTERVAL", "15"))
    if not math.isfinite(interval) or interval < 0:
        raise ValueError("MLX_VLM_STREAM_KEEPALIVE_INTERVAL must be finite and >= 0")
    pending = None
    try:
        while True:
            if pending is None:
                pending = asyncio.create_task(anext(source))
            ready, _ = await asyncio.wait({pending}, timeout=interval or None)
            if not ready:
                yield ": keepalive\n\n"
                continue
            task, pending = pending, None
            try:
                yield task.result()
            except StopAsyncIteration:
                break
    finally:
        # Let the existing stream cleanup run even in Starlette's cancel scope.
        with anyio.CancelScope(shield=True):
            try:
                if pending is not None:
                    pending.cancel()
                    with suppress(asyncio.CancelledError, StopAsyncIteration):
                        await pending
            finally:
                await source.aclose()


async def _wait_for_serial_chat(request, generate, cancellation):
    # Fork: Keep a non-streaming request cancellable while queued.
    task = asyncio.create_task(asyncio.to_thread(generate))
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.1)
            if not task.done() and await request.is_disconnected():
                raise HTTPException(status_code=499, detail="Client disconnected")
        return task.result()
    finally:
        if not task.done():
            cancellation.set()
            task.cancel()


def _finish_tool_stream(
    text, finish_reason, thinking_state, tool_call_state, tool_delta_state
):
    if finish_reason == "length":
        complete_text = tool_delta_state.truncate_at_limit(text)
        if complete_text is not None:
            # Finalizing the template here would parse the open tool region as JSON.
            return complete_text, None, None
    reasoning, content = finish_content_streams(thinking_state, tool_call_state)
    return text, reasoning, content


def _has_non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _content_has_effective_input(content: Any) -> bool:
    if _has_non_empty_text(content):
        return True
    if content is None:
        return False
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in ("text", "input_text", "output_text"):
                if _has_non_empty_text(item.get("text")) or _has_non_empty_text(
                    item.get("content")
                ):
                    return True
            elif item_type in ("image_url", "input_image"):
                image = item.get("image_url") or item.get("file_id")
                if isinstance(image, dict):
                    image = image.get("url")
                if image:
                    return True
            elif item_type == "input_audio":
                input_audio = item.get("input_audio")
                if isinstance(input_audio, dict) and input_audio.get("data"):
                    return True
            elif _content_has_effective_input(item.get("content")):
                return True
        return False
    if isinstance(content, dict):
        return _content_has_effective_input([content])
    return bool(str(content).strip())


def _message_has_effective_input(message: Any) -> bool:
    if hasattr(message, "model_dump"):
        message = message.model_dump(exclude_none=True)
    if not isinstance(message, dict):
        return False
    return (
        _content_has_effective_input(message.get("content"))
        or bool(message.get("tool_calls"))
        or _has_non_empty_text(message.get("reasoning_content"))
        or _has_non_empty_text(message.get("reasoning"))
    )


def _ensure_effective_input(messages, *, images=None, audio=None, videos=None):
    if any(videos or []):  # Fork: (C495) a clip alone is a message.
        return
    if any(image for image in (images or [])) or any(item for item in (audio or [])):
        return
    if any(_message_has_effective_input(message) for message in messages or []):
        return
    raise HTTPException(status_code=400, detail=_MISSING_INPUT_DETAIL)


def _runtime_cache_get(key, default=None, *, kind=None):
    cache = runtime.model_cache
    try:
        return cache.get(key, default, kind=kind)
    except TypeError:
        return cache.get(key, default)


def _looks_like_audio_reference(value: str) -> bool:
    return value.startswith(_AUDIO_REFERENCE_PREFIXES) or value.lower().endswith(
        _AUDIO_REFERENCE_SUFFIXES
    )


# Fork: this whole block of helpers is fork-only (_all_thinking_openers,
# _has_prefilled_opener, _is_prompt_inside_thinking, _is_template_thinking_asymmetric,
# _resolve_streaming_thinking_format, _union_thinking_format, _compute_prefill_flag,
# _strip_assistant_thinking, now in request_normalization). Upstream has no THINKING_FORMATS registry, so it has
# nothing equivalent; 08723a3f unioned the fork's positional opener scan with
# upstream's complete marker set, so treat this and ThinkingStreamState as ONE
# decision rather than two competing machines.
# --- Thinking prefill / asymmetry detection -------------------------------
#
# Used to seed the streaming SSE state machine and to mark a session's
# PromptCacheState as asymmetric so stream_generate can anchor the cache at
# end-of-user on multi-turn thinking conversations. Driven entirely by
# prompt_utils.THINKING_FORMATS so the tag literals stay in one place.

_PREFILL_FLAG_CACHE_MAX = 16
_PREFILL_FLAG_CACHE: "OrderedDict[Tuple[int, frozenset], bool]" = OrderedDict()


def _all_thinking_openers() -> Tuple[str, ...]:
    return tuple(op for fmt in THINKING_FORMATS for op in fmt.openers)


def _compute_prefill_flag(processor, template_kwargs: dict) -> bool:
    canonical_msgs = [{"role": "user", "content": "x"}]
    # Fork: probe the Python renderer for the built-in DeepSeek-V4 encoding.
    tk = (
        processor
        if getattr(processor, "tool_parser_type", None) == "deepseek_v4"
        else getattr(processor, "tokenizer", processor)
    )
    try:
        actual = tk.apply_chat_template(
            canonical_msgs,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        no_gen = tk.apply_chat_template(
            canonical_msgs,
            tokenize=False,
            add_generation_prompt=False,
            **template_kwargs,
        )
    except Exception as e:
        logger.debug(
            "prefill-opener detection: render failed (%s); assuming no prefill", e
        )
        return False

    suffix = actual[len(no_gen) :] if actual.startswith(no_gen) else actual[-200:]
    return suffix.rstrip().endswith(_all_thinking_openers())


def _has_prefilled_opener(processor, template_kwargs: dict) -> bool:
    """Detect whether the chat template prefills a thinking opener in the
    assistant continuation.

    Some templates (notably unsloth Qwen ports with enable_thinking=True) end
    the rendered prompt with an opener like ``<think>\\n``, leaving the model
    already inside a reasoning block. The model emits the closer but never the
    opener, which breaks the streaming SSE state machine that detects thinking
    boundaries by scanning the output stream. Result is a property of
    (processor, template_kwargs), cached in a small LRU.
    """
    try:
        cache_key = (id(processor), frozenset(template_kwargs.items()))
    except TypeError:
        cache_key = None

    if cache_key is not None and cache_key in _PREFILL_FLAG_CACHE:
        _PREFILL_FLAG_CACHE.move_to_end(cache_key)
        return _PREFILL_FLAG_CACHE[cache_key]

    flag = _compute_prefill_flag(processor, template_kwargs)

    if cache_key is not None:
        _PREFILL_FLAG_CACHE[cache_key] = flag
        if len(_PREFILL_FLAG_CACHE) > _PREFILL_FLAG_CACHE_MAX:
            _PREFILL_FLAG_CACHE.popitem(last=False)
    return flag


def _is_prompt_inside_thinking(
    formatted_prompt: str,
    thinking_start_token: Optional[str] = None,
    thinking_end_token: Optional[str] = None,
) -> bool:
    """Return True if generation will start *inside* an unclosed thinking
    block.

    Structural check on the rendered prompt: locate the latest opener and the
    latest closer. If an opener exists and no closer follows it, the model is
    in thinking-mode at gen-start — the SSE state machine must seed
    ``in_thinking=True`` so the continuation routes to delta.reasoning until
    the closer arrives. Captures both tail-prefilled openers (unsloth Qwen
    ``<think>\\n``) and global openers (Gemma 4 ``<|think|>`` in the system
    block when enable_thinking=True).

    Fork: the *positional* logic is ours (an opener anywhere in the prompt, not
    just at the tail as upstream's ``prompt_has_open_thinking`` requires), but the
    *marker set* is ThinkingStreamState's rather than ``THINKING_FORMATS`` alone.
    That is a union, and it is load-bearing: the registry has no Cohere family, so
    a ``<|START_THINKING|>`` prompt scanned against the registry alone found no
    opener and read as closed — the streaming chat-completions path then never
    seeded ``in_thinking`` and emitted empty ``reasoning_content`` for every
    Cohere-style model, and for any marker supplied via ``--thinking-start-token``
    or per request. ``_build_open_close_markers`` is registry + defaults +
    explicitly configured tokens, which is exactly the set the output-side state
    machine will later match against, so prompt-side and output-side detection
    can no longer disagree.
    """
    if not isinstance(formatted_prompt, str):
        return False
    # Fork (C461): decided by the template's markers; quoted ones are masked.
    formatted_prompt = trusted_view(formatted_prompt)
    markers = ThinkingStreamState._build_open_close_markers(
        thinking_start_token, thinking_end_token
    )
    last_opener = -1
    for opener, _ in markers:
        idx = formatted_prompt.rfind(opener)
        if idx > last_opener:
            last_opener = idx
    if last_opener < 0:
        return False
    last_closer = -1
    for _, closer in markers:
        idx = formatted_prompt.rfind(closer)
        if idx > last_closer:
            last_closer = idx
    return last_closer < last_opener


def _union_thinking_format(
    thinking_start_token: Optional[str] = None,
    thinking_end_token: Optional[str] = None,
) -> "ThinkingFormat":
    """Build a ThinkingFormat covering all registry families (plus any
    explicit start/end tokens) for output-driven streaming detection.

    The prompt may not carry a family-specific opener (e.g. when the chat
    template is mocked or the global marker is absent), so the streaming
    state machine needs a format whose openers/closers union every family it
    might encounter in the *output* stream — mirroring the always-on default
    markers of ThinkingStreamState.
    """
    from ..prompt_utils import ThinkingFormat as _TF

    openers: List[str] = []
    closers: List[str] = []
    partials: List[str] = []
    tag_token_count = 2
    if thinking_start_token and thinking_end_token:
        openers.append(thinking_start_token)
        closers.append(thinking_end_token)
    for fmt in THINKING_FORMATS:
        for op in fmt.openers:
            if op not in openers:
                openers.append(op)
        for cl in fmt.closers:
            if cl not in closers:
                closers.append(cl)
        for pb in fmt.partial_buffers:
            if pb not in partials:
                partials.append(pb)
        tag_token_count = max(tag_token_count, fmt.tag_token_count)
    # The docstring above promises the always-on defaults of ThinkingStreamState,
    # and for a long time only the registry was folded in. The two sets are not the
    # same: ThinkingStreamState carries a Cohere pair
    # (``<|START_THINKING|>``/``<|END_THINKING|>``) that THINKING_FORMATS has no
    # family for. The result was that streaming chat completions for Cohere-style
    # models emitted the raw closer and the whole reply stayed classified as
    # reasoning_content, while the non-streaming path — which goes through
    # ThinkingStreamState's own marker set — split it correctly.
    #
    # Markers need their partial prefixes too, or a tag split across tokens leaks:
    # `<|END_THINKING|>` arriving as `<|END_THINK` + `ING|>` is emitted verbatim and
    # the closer can then never match. `_partial_tag_start_pos` tries every prefix
    # length of each entry, so one entry per marker suffices — minus the final
    # character, which is the convention the registry families already use so that a
    # *complete* tag matches as a closer instead of being held as a partial.
    for opener, closer in ThinkingStreamState._build_open_close_markers(
        thinking_start_token, thinking_end_token
    ):
        if opener not in openers:
            openers.append(opener)
        if closer not in closers:
            closers.append(closer)
        for marker in (opener, closer):
            partial = marker[:-1]
            if len(partial) > 1 and partial not in partials:
                partials.append(partial)
    # Same treatment for the structural content markers `_step_thinking_state`
    # strips, so a split `<|START_TEXT|>` is held rather than leaked mid-strip.
    for marker in _CONTENT_MARKERS:
        partial = marker[:-1]
        if len(partial) > 1 and partial not in partials:
            partials.append(partial)
    return _TF(
        name="union",
        openers=tuple(openers),
        closers=tuple(closers),
        partial_buffers=tuple(partials),
        tag_token_count=tag_token_count,
    )


def _resolve_streaming_thinking_format(
    formatted_prompt: str,
    thinking_start_token: Optional[str] = None,
    thinking_end_token: Optional[str] = None,
) -> "ThinkingFormat":
    """Pick the ThinkingFormat the streaming state machine runs with.

    Precedence:
      1. The family detected in the rendered prompt (Gemma's global
         ``<|think|>``, etc.) — most specific.
      2. A union of all registry families (plus explicit start/end tokens)
         so output-emitted tags from a model whose prompt lacked a marker
         are still split out of visible content.
    """
    # Fork (C461): a quoted opener of another family does not pick the format.
    fmt = detect_thinking_format(trusted_view(formatted_prompt))
    if fmt is not None:
        return fmt
    return _union_thinking_format(thinking_start_token, thinking_end_token)


def _next_rendering_ids(
    *, content, prompt_ids, messages, tokenizer, render, template_kwargs
):
    """Fork (M48): token ids of the NEXT request's rendering of this conversation with
    the assistant turn ``content`` echoed and a dummy user turn appended, plus the
    longest common token prefix with the live prompt ids and the offset where the
    dummy user turn starts. None when the rendering is unusable.

    Fork (C461): encoded by the served prompt path's shared encoder
    (``prompt_provenance.encode_prompt_ids``) so quoted special-token spellings
    in the history are text here exactly as in the served ids, and the dummy
    turn is located on the template's own marker (provenance-aware anchor)."""
    from ..generate.common import _compute_anchor_before_latest_user_offset
    from ..prompt_provenance import encode_prompt_ids

    next_messages = list(messages) + [
        {"role": "assistant", "content": content},
        {"role": "user", "content": "."},
    ]
    rendered = render(next_messages, add_generation_prompt=True, **template_kwargs)
    if not isinstance(rendered, str):
        return None
    ids = encode_prompt_ids(tokenizer, rendered)
    k = 0
    n = min(len(ids), len(prompt_ids))
    while k < n and ids[k] == prompt_ids[k]:
        k += 1
    end = _compute_anchor_before_latest_user_offset(rendered, tokenizer)
    return ids, k, end


def _retention_boundary(*, prompt_ids, messages, tokenizer, render, template_kwargs):
    """Fork (M48): the retention boundary for this request — the longest token prefix
    the live prompt shares with the history rendering the client will send back
    (computed with a placeholder answer; the header is what matters, e.g. Qwen's
    thinking-on generation tail ``<think>\n`` re-tokenises as ``\n\n`` once content
    follows, review P5). None when it cannot be established (worker then takes the
    legacy path)."""
    r = _next_rendering_ids(
        content="x",
        prompt_ids=prompt_ids,
        messages=messages,
        tokenizer=tokenizer,
        render=render,
        template_kwargs=template_kwargs,
    )
    if r is None:
        return None
    _ids, k, _end = r
    return k if k > 0 else None


_SPLIT_HERE = object()  # Fork (C461 fix round 2): no visible content supplied


def _canonical_assistant_suffix(
    *,
    answer_text: str,
    prompt_ids,
    boundary: int,
    messages,
    tokenizer,
    render,
    template_kwargs,
    tool_calls_present: bool,
    thinking_start_token=None,
    thinking_end_token=None,
    processor=None,
    prompt="",
    starts_in_thinking=False,
    visible_content=_SPLIT_HERE,
    thinking_formats=None,
):
    """Fork (M48): token ids of the template's HISTORY rendering of the assistant
    turn just generated, FROM the retention boundary — the bytes the client will
    echo on its next request — or None when that cannot be predicted.

    Renders ``messages + [assistant(content), user(dummy)]`` with the SAME
    template kwargs as the live prompt, requires the common token prefix with the
    live prompt to reach at least ``boundary`` (the plan the cache was retired on;
    a longer prefix, e.g. a client echoing reasoning, is fine — the suffix restarts
    at the boundary),
    and returns the slice from the boundary to the start of the dummy user turn.
    Thinking is stripped (clients echo ``content``); tool-call turns are not
    predicted (their echoed JSON serialisation is client-specific); empty content
    is not cached.

    Fork (C461 fix round 2, Sol 4): ``visible_content`` is the content the
    response actually delivered (the endpoint passes the parse of its own
    response mode, so the replay is the client's echo); without it the turn is
    split here as before. ``thinking_formats`` is the model's own thinking
    family for the request normaliser's strip.
    """
    if tool_calls_present:
        return None
    if visible_content is _SPLIT_HERE:
        splitter = _split_thinking or _default_split_thinking
        _reasoning, content = splitter(
            answer_text,
            thinking_start_token,
            thinking_end_token,
            starts_in_thinking,
            processor,
            prompt=prompt,
        )
    else:
        content = visible_content
    content = (content or "").strip("\n")
    if not content.strip():
        return None
    # Fork (C461): the client's echo of this content passes the request
    # normaliser's thinking strip on the next request; the replay follows the
    # same rule (only a leading reasoning block of the model's own family goes,
    # never text after a quoted closer).
    content = _strip_assistant_thinking(content, thinking_formats)
    if not content:
        return None
    r = _next_rendering_ids(
        content=content,
        prompt_ids=prompt_ids,
        messages=messages,
        tokenizer=tokenizer,
        render=render,
        template_kwargs=template_kwargs,
    )
    if r is None:
        return None
    ids, k, end = r
    if k < boundary:
        return None  # the echo diverges before the retired boundary: nothing to extend
    if end is None or end <= boundary or end > len(ids):
        return None
    return [int(t) for t in ids[boundary:end]]


def _chat_visible_content(full_text, processor, formatted_prompt, gen_args):
    # Fork (C461 fix round 2, Sol 4): the non-streaming chat response's split,
    # shared with retention so the replayed turn is the one the client receives.
    """``(template_response, reasoning, content)`` of a non-streaming chat reply."""
    template_response = _parse_response_template(
        full_text, processor, prompt=formatted_prompt
    )
    if template_response is not None:
        return template_response, template_response[0], template_response[1]
    split = _split_thinking
    if split is None:
        from .responses_state import _split_thinking as split
    reasoning, content = split(
        full_text,
        gen_args.thinking_start_token,
        gen_args.thinking_end_token,
        prompt_has_open_thinking(
            formatted_prompt,
            gen_args.enable_thinking,
            gen_args.thinking_start_token,
            gen_args.thinking_end_token,
        ),
        prompt=formatted_prompt,
        allow_reopen=True,  # Fork: match the streaming delimiter fallback.
    )
    return None, reasoning, content


def _chat_streamed_content(
    full_text,
    processor,
    formatted_prompt,
    gen_args,
    thinking_format,
    in_thinking,
    *,
    generator_backend=True,
    tool_module=None,
):
    # Fork (C461 fix round 2, Sol 4): what the streaming chat loop of the backend
    # that serves the request emits as delta.content for ``full_text``: the
    # ResponseGenerator loop (``_step_thinking_state`` unless the model ships a
    # response template) or the stream_generate fallback (the response stream
    # state with ``allow_reopen``), then the tool-markup filter and the tail flush.
    """The visible content a streaming chat client accumulates."""
    state = make_response_stream_state(
        processor,
        prompt_has_open_thinking(
            formatted_prompt,
            gen_args.enable_thinking,
            gen_args.thinking_start_token,
            gen_args.thinking_end_token,
        ),
        gen_args.thinking_start_token,
        gen_args.thinking_end_token,
        prompt=formatted_prompt,
        **({} if generator_backend else {"allow_reopen": True}),
    )
    tool_state = ToolCallStreamState(
        tool_module.tool_call_start if tool_module else None,
        tool_module.tool_call_end if tool_module else None,
    )
    if generator_backend and not isinstance(state, ResponseTemplateStreamState):
        content = _step_thinking_state(full_text, in_thinking, "", thinking_format)[3]
    else:
        content = state.feed(full_text, last=True).content
    content = tool_state.feed(content, last=True) or ""
    _, tail = finish_content_streams(state, tool_state)
    return content + (tail or "")


def _default_split_thinking(
    text, start, end, starts_in_thinking, processor, *, prompt=""
):
    from .responses_state import _split_thinking as _rs_split

    return _rs_split(
        text,
        thinking_start_token=start,
        thinking_end_token=end,
        starts_in_thinking=starts_in_thinking,
        processor=processor,
        prompt=prompt,
    )


def _is_template_thinking_asymmetric(formatted_prompt: str) -> bool:
    """Return True if this request's effective rendering will mismatch what
    was cached during generation — driving the cache-vs-prompt asymmetry that
    forces a backwards trim on multi-turn requests.

    The model emits thinking content the KV cache absorbs, but thinking-aware
    clients (OpenWebUI, OpenAI SDK) strip reasoning before echoing the
    assistant message back. The simplest correct heuristic is "if a thinking
    format is in play, assume the client will strip" — true of every commonly
    deployed thinking-aware UI.

    Fork (C461): only the template's own markers count (quoted ones masked).
    """
    return detect_thinking_format(trusted_view(formatted_prompt)) is not None


def _adapter_path_or_inherit(request):
    return (
        request.adapter_path
        if "adapter_path" in request.model_fields_set
        else _INHERIT_ADAPTER
    )


def _decode_input_audio_data(input_audio: InputAudio):
    data = input_audio["data"]
    if not isinstance(data, str):
        return data

    stripped = data.strip()
    if stripped.startswith("data:"):
        prefix, separator, encoded = stripped.partition(",")
        if (
            separator == ","
            and ";base64" in prefix
            and prefix.startswith("data:audio/")
        ):
            try:
                return BytesIO(base64.b64decode(encoded, validate=True))
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail="input_audio data URI is not valid base64 audio",
                ) from exc
        return data

    if _looks_like_audio_reference(stripped):
        return data

    try:
        return BytesIO(base64.b64decode(stripped, validate=True))
    except (binascii.Error, ValueError):
        return data


def _extract_video_reference(item):
    item_type = item.get("type")
    if item_type == "video":
        return item.get("video")
    if item_type == "input_video":
        video = item.get("video") or item.get("video_url")
    elif item_type == "video_url":
        video = item.get("video_url")
    else:
        return None
    return video.get("url") if isinstance(video, dict) else video


def _streaming_timings(rate, metrics=None) -> StreamingTimings:
    # Fork (M57): the one builder for every streamed terminal shape; the sdpa
    # counters are omitted by the model serializer when the policy is `auto`.
    return StreamingTimings(
        predicted_per_second=rate,
        sdpa_forced=getattr(metrics, "sdpa_forced", None),
        sdpa_auto=getattr(metrics, "sdpa_auto", None),
        verify_counters=getattr(metrics, "verify_counters", None),  # Fork (M58)
    )


def _final_chat_chunk(
    request_id: str,
    model: str,
    finish_reason: str,
    predicted_per_second: Optional[float] = None,
    metrics=None,  # Fork (M57): carries sdpa_* counters when a policy is active
) -> ChatStreamChunk:
    return ChatStreamChunk(
        id=request_id,
        created=int(time.time()),
        model=model,
        # Fork (M57): sdpa counters on terminal chunks only
        timings=_streaming_timings(predicted_per_second, metrics),
        choices=[
            ChatStreamChoice(
                finish_reason=finish_reason,
                delta=ChatMessage(role="assistant"),
            )
        ],
    )


def _chat_usage_chunk(
    request_id: str,
    model: str,
    metrics: GenerationMetrics,
    prompt_tokens: int,
    output_tokens: int,
) -> ChatStreamChunk:
    return ChatStreamChunk(
        id=request_id,
        created=int(time.time()),
        model=model,
        usage=UsageStats.from_metrics(metrics, prompt_tokens, output_tokens),
        choices=[],
        timings=GenerationTimings.from_metrics(metrics, prompt_tokens, output_tokens),
    )


def _normalize_stop_sequences(stop) -> List[str]:
    # Fork: fork-only, used by the fork's /v1/completions endpoint and its
    # _truncate_at_stop companion. Upstream has no stop-sequence handling here.
    """Coerce the OpenAI ``stop`` field (str | list[str] | None) to a list."""
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if isinstance(s, str) and s]


def _truncate_at_stop(
    text: str, stop_sequences: List[str]
) -> Tuple[str, Optional[str]]:
    """Truncate ``text`` at the earliest stop sequence occurrence.

    Returns ``(truncated_text, matched_sequence)``. If no sequence matches,
    the text is returned unchanged with ``None``. Mirrors the anthropic
    handler's ``_apply_stop_sequences`` so behaviour stays consistent.
    """
    if not text or not stop_sequences:
        return text, None
    best_index = None
    best_sequence = None
    for sequence in stop_sequences:
        if not sequence:
            continue
        index = text.find(sequence)
        if index >= 0 and (best_index is None or index < best_index):
            best_index = index
            best_sequence = sequence
    if best_index is None:
        return text, None
    return text[:best_index], best_sequence


def _completion_final_chunk(
    request_id: str,
    model: str,
    created: int,
    finish_reason: str,
    metrics=None,  # Fork (M57): sdpa counters ride along only under a policy
) -> CompletionStreamChunk:
    timings = _streaming_timings(None, metrics)
    return CompletionStreamChunk(
        id=request_id,
        created=created,
        model=model,
        choices=[CompletionStreamChoice(text="", index=0, finish_reason=finish_reason)],
        timings=(  # Fork (M58): also when only verify counters are set
            timings
            if timings.sdpa_forced is not None or timings.verify_counters is not None
            else None
        ),
    )


def _completion_usage_chunk(
    request_id: str,
    model: str,
    created: int,
    metrics: GenerationMetrics,
    prompt_tokens: int,
    output_tokens: int,
) -> CompletionStreamChunk:
    return CompletionStreamChunk(
        id=request_id,
        created=created,
        model=model,
        usage=UsageStats.from_metrics(metrics, prompt_tokens, output_tokens),
        choices=[],
        timings=GenerationTimings.from_metrics(metrics, prompt_tokens, output_tokens),
    )


def register_routes(app, deps):
    # Fork: registers the fork-only /v1/completions route and threads the extra
    # globals its handler needs. Upstream's registrations are unchanged.
    global _INHERIT_ADAPTER
    global get_cached_model, _build_gen_args, _read_tenant_id
    global _preflight_stream_context_budget, _split_thinking
    global _count_thinking_tag_tokens, _make_logprob_content
    global generate, stream_generate, apply_chat_template
    global _infer_tool_parser_from_processor, load_tool_module

    _INHERIT_ADAPTER = deps.INHERIT_ADAPTER
    get_cached_model = deps.get_cached_model
    generate = deps.generate
    stream_generate = deps.stream_generate
    apply_chat_template = deps.apply_chat_template
    _infer_tool_parser_from_processor = deps.infer_tool_parser_from_processor
    load_tool_module = deps.load_tool_module
    _build_gen_args = deps.build_gen_args
    _read_tenant_id = deps.read_tenant_id
    _preflight_stream_context_budget = deps.preflight_stream_context_budget
    _split_thinking = deps.split_thinking
    _count_thinking_tag_tokens = deps.count_thinking_tag_tokens
    _make_logprob_content = deps.make_logprob_content

    app.post("/responses/input_tokens")(responses_input_tokens_endpoint)
    app.post("/responses/compact")(responses_compact_endpoint)
    app.post("/v1/responses/compact", include_in_schema=False)(
        responses_compact_endpoint
    )
    app.post("/v1/responses/input_tokens", include_in_schema=False)(
        responses_input_tokens_endpoint
    )
    app.get("/responses/{response_id}")(responses_retrieve_endpoint)
    app.get("/v1/responses/{response_id}", include_in_schema=False)(
        responses_retrieve_endpoint
    )
    app.delete("/responses/{response_id}")(responses_delete_endpoint)
    app.delete("/v1/responses/{response_id}", include_in_schema=False)(
        responses_delete_endpoint
    )
    app.post("/responses/{response_id}/cancel")(responses_cancel_endpoint)
    app.post("/v1/responses/{response_id}/cancel", include_in_schema=False)(
        responses_cancel_endpoint
    )
    app.get("/responses/{response_id}/input_items")(responses_input_items_endpoint)
    app.get("/v1/responses/{response_id}/input_items", include_in_schema=False)(
        responses_input_items_endpoint
    )
    app.post("/responses")(responses_endpoint)
    app.post("/v1/responses", include_in_schema=False)(responses_endpoint)
    app.post("/chat/completions", response_model=None)(chat_completions_endpoint)
    app.post("/v1/chat/completions", response_model=None, include_in_schema=False)(
        chat_completions_endpoint
    )
    app.post("/completions", response_model=None)(completions_endpoint)
    app.post("/v1/completions", response_model=None, include_in_schema=False)(
        completions_endpoint
    )
    app.post("/images/generations", response_model=ImageGenerationResponse)(
        images_generations_endpoint
    )
    app.post(
        "/v1/images/generations",
        response_model=ImageGenerationResponse,
        include_in_schema=False,
    )(images_generations_endpoint)
    app.post("/images/edits", response_model=ImageEditResponse)(images_edits_endpoint)
    app.post(
        "/v1/images/edits",
        response_model=ImageEditResponse,
        include_in_schema=False,
    )(images_edits_endpoint)


# OpenAI compatile endpoints


def _resolve_image_size(image_request: ImageGenerationRequest) -> Tuple[int, int]:
    if image_request.width is not None or image_request.height is not None:
        if image_request.width is None or image_request.height is None:
            raise HTTPException(
                status_code=400,
                detail="Both width and height are required when either is set.",
            )
        return image_request.width, image_request.height
    try:
        return parse_size(image_request.size or "512x512")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _resolve_optional_image_size(
    image_request: ImageEditRequest,
) -> Tuple[int | None, int | None]:
    if image_request.width is not None or image_request.height is not None:
        if image_request.width is None or image_request.height is None:
            raise HTTPException(
                status_code=400,
                detail="Both width and height are required when either is set.",
            )
        return image_request.width, image_request.height
    if image_request.size is None:
        return None, None
    try:
        return parse_size(image_request.size)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _indexed_output_path(path: Path, index: int, count: int) -> Path:
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")
    if count <= 1:
        return path
    return path.with_name(f"{path.stem}-{index + 1:02d}{path.suffix}")


def _image_output_path(
    image_request: ImageGenerationRequest,
    *,
    index: int,
    count: int,
    seed: int,
) -> Path | None:
    if image_request.output_path:
        return _indexed_output_path(
            Path(image_request.output_path).expanduser(), index, count
        )
    if image_request.output_dir:
        directory = Path(image_request.output_dir).expanduser()
        return directory / f"image-{seed}.png"
    if image_request.response_format == "path":
        return Path("outputs") / f"image-{seed}.png"
    return None


def _image_edit_paths(image_request: ImageEditRequest) -> tuple[str, ...]:
    if isinstance(image_request.image, str):
        return (image_request.image,)
    return tuple(image_request.image)


def _image_edit_output_path(
    image_request: ImageEditRequest,
    *,
    index: int,
    count: int,
    seed: int,
) -> Path | None:
    if image_request.output_path:
        return _indexed_output_path(
            Path(image_request.output_path).expanduser(), index, count
        )
    if image_request.output_dir:
        directory = Path(image_request.output_dir).expanduser()
        return directory / f"edit-{seed}.png"
    if image_request.response_format == "path":
        return Path("outputs") / f"edit-{seed}.png"
    return None


async def images_generations_endpoint(request: Request):
    request_start = time.perf_counter()
    body = await request.json()
    image_request = ImageGenerationRequest(**body)
    if not image_request.prompt:
        raise HTTPException(status_code=400, detail="Missing prompt.")

    width, height = _resolve_image_size(image_request)
    created = int(time.time())
    base_seed = (
        int(image_request.seed)
        if image_request.seed is not None
        else random.randrange(2**32)
    )

    runtime.metrics.begin_request(
        endpoint="/v1/images/generations",
        model=image_request.model,
        stream=False,
    )
    try:
        model, _, _ = get_cached_model(
            image_request.model, model_kind="image_generation"
        )
        generation_lock = _runtime_cache_get("generation_lock", kind="image_generation")

        def _generate_all():
            results = []
            lock = generation_lock
            if lock is None:

                class _NullLock:
                    def __enter__(self):
                        return None

                    def __exit__(self, exc_type, exc, tb):
                        return False

                lock = _NullLock()
            with lock:
                for index in range(image_request.n):
                    seed = base_seed + index
                    output_path = _image_output_path(
                        image_request,
                        index=index,
                        count=image_request.n,
                        seed=seed,
                    )
                    extra = {}
                    if image_request.auto_json_caption is not None:
                        extra["auto_json_caption"] = image_request.auto_json_caption
                    if image_request.prompt_expansion_model is not None:
                        extra["prompt_expansion_model"] = (
                            image_request.prompt_expansion_model
                        )
                    for key in ("upsample_prompt", "boxes"):
                        if (value := getattr(image_request, key)) is not None:
                            extra[key] = value
                    core_request = CoreImageGenerationRequest(
                        prompt=image_request.prompt,
                        seed=seed,
                        steps=image_request.steps,
                        width=width,
                        height=height,
                        guidance=image_request.guidance,
                        output_format=image_request.output_format,
                        extra=extra,
                    )
                    result = generate_image(
                        model,
                        core_request,
                        output_path=output_path,
                    )
                    results.append(result)
            return results

        results = _generate_all()
        data = []
        for result in results:
            item = ImageGenerationResponseData(
                width=result.width,
                height=result.height,
                seed=result.seed,
                path=str(result.path) if result.path is not None else None,
                revised_prompt=result.metadata.get("revised_prompt"),
            )
            if image_request.response_format == "b64_json":
                item.b64_json = result.to_b64_json()
            data.append(item)

        elapsed = time.perf_counter() - request_start
        prompt_tokens = results[0].prompt_tokens if results else 0
        peak_memory = max((r.peak_memory for r in results), default=0.0)
        envelope = _build_metrics_envelope(
            endpoint="/v1/images/generations",
            model=image_request.model,
            stream=False,
            backend="image_generation",
            prompt_tokens=prompt_tokens or 0,
            completion_tokens=0,
            generated_tokens=0,
            request_elapsed_s=elapsed,
            request_started_s=request_start,
            peak_memory_gb=peak_memory or None,
            finish_reason="stop",
            image_count=len(data),
        )
        runtime.metrics.record_success(envelope)
        return ImageGenerationResponse(
            created=created,
            data=data,
            output_format=image_request.output_format,
            size=f"{width}x{height}",
        )
    except HTTPException:
        runtime.metrics.record_failure(
            endpoint="/v1/images/generations",
            model=image_request.model,
            stream=False,
            error="http_exception",
        )
        raise
    except Exception as e:
        runtime.metrics.record_failure(
            endpoint="/v1/images/generations",
            model=image_request.model,
            stream=False,
            error=str(e),
        )
        logger.exception("Image generation failed: %s", e)
        mx.clear_cache()
        gc.collect()
        raise HTTPException(status_code=500, detail=f"Image generation failed: {e}")


async def images_edits_endpoint(request: Request):
    request_start = time.perf_counter()
    body = await request.json()
    image_request = ImageEditRequest(**body)
    if not image_request.prompt:
        raise HTTPException(status_code=400, detail="Missing prompt.")

    width, height = _resolve_optional_image_size(image_request)
    image_paths = _image_edit_paths(image_request)
    created = int(time.time())
    base_seed = (
        int(image_request.seed)
        if image_request.seed is not None
        else random.randrange(2**32)
    )

    runtime.metrics.begin_request(
        endpoint="/v1/images/edits",
        model=image_request.model,
        stream=False,
    )
    try:
        model, _, _ = get_cached_model(image_request.model, model_kind="image_edit")
        generation_lock = _runtime_cache_get("generation_lock", kind="image_edit")

        def _generate_all():
            results = []
            lock = generation_lock
            if lock is None:

                class _NullLock:
                    def __enter__(self):
                        return None

                    def __exit__(self, exc_type, exc, tb):
                        return False

                lock = _NullLock()
            with lock:
                for index in range(image_request.n):
                    seed = base_seed + index
                    output_path = _image_edit_output_path(
                        image_request,
                        index=index,
                        count=image_request.n,
                        seed=seed,
                    )
                    core_request = CoreImageEditRequest(
                        prompt=image_request.prompt,
                        image_paths=image_paths,
                        seed=seed,
                        steps=image_request.steps,
                        width=width,
                        height=height,
                        guidance=image_request.guidance,
                        output_format=image_request.output_format,
                        extra={
                            key: value
                            for key in (
                                "negative_prompt",
                                "output_resolution",
                                "use_kv_cache",
                                "prompt_expansion_model",
                                "upsample_prompt",
                                "boxes",
                            )
                            if (value := getattr(image_request, key)) is not None
                        },
                    )
                    result = edit_image(
                        model,
                        core_request,
                        output_path=output_path,
                    )
                    results.append(result)
            return results

        results = _generate_all()
        data = []
        for result in results:
            item = ImageEditResponseData(
                width=result.width,
                height=result.height,
                seed=result.seed,
                path=str(result.path) if result.path is not None else None,
                revised_prompt=result.metadata.get("revised_prompt"),
            )
            if image_request.response_format == "b64_json":
                item.b64_json = result.to_b64_json()
            data.append(item)

        elapsed = time.perf_counter() - request_start
        prompt_tokens = results[0].prompt_tokens if results else 0
        peak_memory = max((r.peak_memory for r in results), default=0.0)
        envelope = _build_metrics_envelope(
            endpoint="/v1/images/edits",
            model=image_request.model,
            stream=False,
            backend="image_edit",
            prompt_tokens=prompt_tokens or 0,
            completion_tokens=0,
            generated_tokens=0,
            request_elapsed_s=elapsed,
            request_started_s=request_start,
            peak_memory_gb=peak_memory or None,
            finish_reason="stop",
            image_count=len(data),
        )
        runtime.metrics.record_success(envelope)
        response_width = results[0].width if results else width or 0
        response_height = results[0].height if results else height or 0
        return ImageEditResponse(
            created=created,
            data=data,
            output_format=image_request.output_format,
            size=f"{response_width}x{response_height}",
        )
    except HTTPException:
        runtime.metrics.record_failure(
            endpoint="/v1/images/edits",
            model=image_request.model,
            stream=False,
            error="http_exception",
        )
        raise
    except Exception as e:
        runtime.metrics.record_failure(
            endpoint="/v1/images/edits",
            model=image_request.model,
            stream=False,
            error=str(e),
        )
        logger.exception("Image edit failed: %s", e)
        mx.clear_cache()
        gc.collect()
        raise HTTPException(status_code=500, detail=f"Image edit failed: {e}")


def _parse_response_request(body):
    try:
        return OpenAIRequest(**body)
    except ValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


async def responses_input_tokens_endpoint(request: Request):
    body = await request.json()
    openai_request = _parse_response_request(body)
    try:
        current_input_items = _normalize_response_input(openai_request.input)
        prompt_items = (
            _response_chain_items(openai_request.previous_response_id)
            + current_input_items
        )
        prompt_items = compaction.resolve(
            prompt_items, model=openai_request.model, tenant=_read_tenant_id(request)
        )
        prompt_items, _ = compaction.split_trigger(prompt_items)
        chat_messages, images = _response_items_to_chat(
            compaction.with_transient_context(prompt_items, openai_request)
        )
        _normalize_instruction_messages(
            chat_messages,
            openai_request.instructions,
        )
        _ensure_effective_input(chat_messages, images=images)

        # Keep health/progress polling responsive; MLX loads on its owner thread.
        model, processor, config = await asyncio.to_thread(
            get_cached_model,
            openai_request.model,
            _adapter_path_or_inherit(openai_request),
        )
        del model
        chat_tools, _ = _response_tool_registry(openai_request.tools)
        gen_args = _build_gen_args(
            openai_request, processor, tenant_id=_read_tenant_id(request)
        )
        template_kwargs = gen_args.to_template_kwargs()
        if openai_request.tool_choice is not None:
            template_kwargs["tool_choice"] = openai_request.tool_choice
        formatted_prompt = apply_chat_template(
            processor,
            config,
            chat_messages,
            num_images=len(images),
            tools=chat_tools or None,
            **template_kwargs,
        )
        if runtime.response_generator is not None:
            raw_inputs = await asyncio.to_thread(
                runtime.response_generator._cpu_preprocess,
                formatted_prompt,
                images if images else None,
                None,
                **gen_args.preprocessing_kwargs(),
            )
        else:
            image_token_index = getattr(config, "image_token_index", None)
            raw_inputs = prepare_inputs(
                processor,
                images=images if images else None,
                prompts=formatted_prompt,
                image_token_index=image_token_index,
                **gen_args.preprocessing_kwargs(),
            )
        return {"input_tokens": _count_prompt_tokens(raw_inputs)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


async def responses_compact_endpoint(http_request: Request, request: CompactRequest):
    tenant = _read_tenant_id(http_request)
    context = compaction.resolve_context(
        _response_chain_items(request.previous_response_id)
        + _normalize_response_input(request.input),
        model=request.model,
        tenant=tenant,
    )
    model, processor, config = await asyncio.to_thread(
        get_cached_model, request.model, _adapter_path_or_inherit(request)
    )
    result = await compaction.compact_response_context(
        request,
        context.items,
        model,
        processor,
        config,
        tenant,
        build_gen_args=_build_gen_args,
        apply_chat_template=apply_chat_template,
        generate=generate,
        covered=context.covered,
    )
    output = (
        [
            compaction.seal(
                result.items, model=request.model, tenant=tenant, covered=result.covered
            )
        ]
        if result.changed or context.covered
        else context.items
    )
    return {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response.compaction",
        "created_at": int(time.time()),
        "output": output,
        "usage": (
            result.usage or OpenAIUsage(input_tokens=0, output_tokens=0, total_tokens=0)
        ).model_dump(),
    }


def _tool_call_error(exc):
    return {"type": "server_error", "code": exc.code, "message": str(exc)}


def _response_stream_error(exc, response):
    status = exc.status_code if isinstance(exc, HTTPException) else 500
    code = (
        "context_length_exceeded"
        if isinstance(exc, (compaction.ContextBudgetError, PromptTooLongError))
        else (
            "rate_limit_exceeded"
            if status == 429
            else ("invalid_prompt" if status < 500 else "server_error")
        )
    )
    if isinstance(exc, ToolCallParseError):
        code = exc.code
    if isinstance(exc, APCColdCapacityUnavailable):  # Fork (M87 s2): retryable
        code = exc.as_error()["code"]
    return _response_sse_event(
        "response.failed",
        {
            "type": "response.failed",
            "response": {
                **response.model_dump(),
                "status": "failed",
                "error": {
                    "message": (
                        str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
                    ),
                    "code": code,
                },
            },
        },
    )


async def _responses_compaction_trigger(request, items, tenant, covered=frozenset()):
    """Return a single opaque item, with progress while a summary is running."""
    model, processor, config = await asyncio.to_thread(
        get_cached_model, request.model, _adapter_path_or_inherit(request)
    )
    compact_request = CompactRequest(
        **{**request.model_dump(), "stream": False, "max_output_tokens": 1024}
    )
    args = (compact_request, items, model, processor, config, tenant)
    options = dict(
        build_gen_args=_build_gen_args,
        apply_chat_template=apply_chat_template,
        generate=generate,
        covered=covered,
        allow_oversized=True,
    )
    pending = OpenAIResponse(
        id=f"resp_{uuid.uuid4().hex}",
        created_at=int(time.time()),
        object="response",
        status="in_progress",
        model=request.model,
        output=[],
        output_text="",
        usage=OpenAIUsage(input_tokens=0, output_tokens=0, total_tokens=0),
        store=request.store,
        previous_response_id=request.previous_response_id,
    )

    def complete(result):
        capsule = compaction.seal(
            result.items, model=request.model, tenant=tenant, covered=result.covered
        )
        response = pending.model_copy(
            update={
                "status": "completed",
                "output": [capsule],
                "usage": result.usage or pending.usage,
            }
        )
        _store_response(response, items, [capsule], request.previous_response_id)
        return response

    if not request.stream:
        return complete(await compaction.compact_response_context(*args, **options))

    async def events():
        try:
            for kind in ("response.created", "response.in_progress"):
                yield _response_sse_event(
                    kind, {"type": kind, "response": pending.model_dump()}
                )
            async with aclosing(
                compaction.stream_response_context(*args, **options)
            ) as progress:
                async for update in progress:
                    if isinstance(update, compaction.CompactedContext):
                        result = update
                    else:
                        yield _response_sse_event(
                            update["type"], {**update, "response_id": pending.id}
                        )
            response = complete(result)
            for kind in ("response.output_item.added", "response.output_item.done"):
                yield _response_sse_event(
                    kind, {"type": kind, "output_index": 0, "item": response.output[0]}
                )
            yield _response_sse_event(
                "response.completed",
                {"type": "response.completed", "response": response.model_dump()},
            )
        except Exception as exc:
            yield _response_stream_error(exc, pending)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def responses_retrieve_endpoint(response_id: str):
    with response_store_lock:
        stored = response_store.get(response_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Response not found.")
    return stored.response


async def responses_delete_endpoint(response_id: str):
    with response_store_lock:
        existed = response_store.pop(response_id, None) is not None
    if not existed:
        raise HTTPException(status_code=404, detail="Response not found.")
    return {"id": response_id, "object": "response.deleted", "deleted": True}


async def responses_cancel_endpoint(response_id: str):
    with response_store_lock:
        stored = response_store.get(response_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Response not found.")
    response = dict(stored.response)
    if response.get("status") == "in_progress":
        response["status"] = "cancelled"
    return response


async def responses_input_items_endpoint(response_id: str):
    with response_store_lock:
        stored = response_store.get(response_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Response not found.")
    data = stored.input_items
    return {
        "object": "list",
        "data": data,
        "first_id": data[0].get("id") if data else None,
        "last_id": data[-1].get("id") if data else None,
        "has_more": False,
    }


async def responses_endpoint(request: Request):
    # Fork: 6 upstream lines absent, all accounted for — upstream's
    # `prompt_has_open_thinking` + raw thinking_start/end_token use is replaced by
    # `_is_prompt_inside_thinking` / `_resolve_streaming_thinking_format` from the
    # THINKING_FORMATS block above. Everything else is upstream's.
    """
    OpenAI-compatible endpoint for generating text based on a prompt and optional images.

    using client.responses.create method.

    example:

    from openai import OpenAI

    API_URL = "http://0.0.0.0:8000"
    API_KEY = 'any'

    def run_openai(prompt, img_url,system, stream=False, max_output_tokens=512, model="mlx-community/Qwen2.5-VL-3B-Instruct-8bit"):
        ''' Calls the OpenAI API
        '''

        client = OpenAI(base_url=f"{API_URL}", api_key=API_KEY)

        try :
            response = client.responses.create(
                model=model,
                input=[
                    {"role":"system",
                    "content": f"{system}"
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": f"{img_url}"},
                        ],
                    }
                ],
                max_output_tokens=max_output_tokens,
                stream=stream
            )
            if not stream:
                print(response.output[0].content[0].text)
                print(response.usage)
            else:
                for event in response:
                    # Process different event types if needed
                    if hasattr(event, 'delta') and event.delta:
                        print(event.delta, end="", flush=True)
                    elif event.type == 'response.completed':
                        print("\n--- Usage ---")
                        print(event.response.usage)

        except Exception as e:
            # building a response object to match the one returned when request is successful so that it can be processed in the same way
            return {"model - error":str(e),"content":{}, "model":model}

    """

    request_start = time.perf_counter()
    body = await request.json()
    openai_request = _parse_response_request(body)

    try:
        kwargs = {}

        if openai_request.input is None:
            logger.warning("Responses request is missing input.")
            raise HTTPException(status_code=400, detail="Missing input.")

        # Validate and convert the request BEFORE loading the model. Loading
        # first meant an invalid request (e.g. an image file_id, rejected in
        # responses_state._response_image_source) surfaced as a 500 from the
        # model load instead of a 400 from validation.
        current_input_items = _normalize_response_input(openai_request.input)
        prompt_items = (
            _response_chain_items(openai_request.previous_response_id)
            + current_input_items
        )
        tenant = _read_tenant_id(request)
        context = compaction.resolve_context(
            prompt_items, model=openai_request.model, tenant=tenant
        )
        prompt_items, triggered = compaction.split_trigger(context.items)
        if triggered:
            return await _responses_compaction_trigger(
                openai_request, prompt_items, tenant, context.covered
            )
        compaction_output = []
        deferred_compaction = bool(
            openai_request.stream and openai_request.context_management
        )
        compaction_args = None
        if openai_request.context_management:
            model, processor, config = await asyncio.to_thread(
                get_cached_model,
                openai_request.model,
                _adapter_path_or_inherit(openai_request),
            )
            compaction_args = (
                openai_request,
                prompt_items,
                model,
                processor,
                config,
                tenant,
            )
        compaction_options = dict(
            build_gen_args=_build_gen_args,
            apply_chat_template=apply_chat_template,
            generate=generate,
            automatic=True,
            covered=context.covered,
        )

        output_limit = None

        def apply_compaction(result):
            nonlocal output_limit
            output_limit = result.max_output_tokens
            if not result.changed:
                return result.items, []
            return result.items, [
                compaction.seal(
                    result.items,
                    model=openai_request.model,
                    tenant=tenant,
                    covered=result.covered,
                )
            ]

        if compaction_args and not deferred_compaction:
            prompt_items, compaction_output = apply_compaction(
                await compaction.compact_response_context(
                    *compaction_args, **compaction_options
                )
            )
        chat_messages, images = _response_items_to_chat(
            compaction.with_transient_context(prompt_items, openai_request)
        )
        instructions = _normalize_instruction_messages(
            chat_messages,
            openai_request.instructions,
        )
        _ensure_effective_input(chat_messages, images=images)

        # Get model, processor, config - loading if necessary
        model, processor, config = await asyncio.to_thread(
            get_cached_model,
            openai_request.model,
            _adapter_path_or_inherit(openai_request),
        )

        chat_tools, tool_registry = _response_tool_registry(openai_request.tools)
        tool_parser_type = _infer_tool_parser_from_processor(
            processor, override=openai_request.tool_parser
        )
        tool_module = load_tool_module(tool_parser_type) if tool_parser_type else None

        try:
            gen_args = _build_gen_args(
                openai_request, processor, tenant_id=_read_tenant_id(request)
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        if chat_tools and tool_module is not None:
            gen_args.skip_special_tokens = False
        if output_limit is not None:
            gen_args.max_tokens = output_limit

        template_kwargs = gen_args.to_template_kwargs()
        if openai_request.tool_choice is not None:
            template_kwargs["tool_choice"] = openai_request.tool_choice

        def render_prompt(items):
            messages, images = _response_items_to_chat(
                compaction.with_transient_context(items, openai_request)
            )
            _normalize_instruction_messages(messages, openai_request.instructions)
            _ensure_effective_input(messages, images=images)
            prompt = continuation.render_prompt(
                apply_chat_template,
                processor,
                config,
                messages,
                num_images=len(images),
                tools=chat_tools or None,
                **template_kwargs,
            )
            gen_args.cache_prefix = None
            if openai_request.transient_context and not images:
                stable_messages, _ = _response_items_to_chat(
                    compaction.with_transient_context(
                        items, openai_request, include_suffix=False
                    )
                )
                _normalize_instruction_messages(
                    stable_messages, openai_request.instructions
                )
                gen_args.cache_prefix = apply_chat_template(
                    processor,
                    config,
                    stable_messages,
                    add_generation_prompt=False,
                    tools=chat_tools or None,
                    **template_kwargs,
                )
            thinking = prompt_has_open_thinking(
                prompt,
                gen_args.enable_thinking,
                gen_args.thinking_start_token,
                gen_args.thinking_end_token,
            )
            return prompt, images, thinking

        formatted_prompt, starts_in_thinking = None, False
        if not deferred_compaction:
            formatted_prompt, images, starts_in_thinking = render_prompt(prompt_items)

        logger.debug(
            "responses request: model=%s images=%d max_tokens=%s temp=%s stream=%s",
            openai_request.model,
            len(images),
            gen_args.max_tokens,
            gen_args.temperature,
            openai_request.stream,
        )

        generated_at = datetime.now().timestamp()
        response_id = f"resp_{uuid.uuid4().hex}"
        message_id = f"msg_{uuid.uuid4().hex}"
        name_request_for_policy(gen_args, response_id)  # Fork (M87 s2)

        if openai_request.stream:
            gen_args.emit_prompt_progress = True
            # Streaming response
            runtime.metrics.begin_request(
                endpoint="/responses",
                model=openai_request.model,
                stream=True,
            )
            if not deferred_compaction:
                await _preflight_stream_context_budget(
                    endpoint="/responses",
                    model=openai_request.model,
                    prompt=formatted_prompt,
                    images=images if images else None,
                    audio=None,
                    args=gen_args,
                )

            async def stream_generator():
                nonlocal formatted_prompt, images, starts_in_thinking, compaction_output
                token_iterator = None
                token_iter = None  # For ResponseGenerator cleanup
                metrics_finalized = False
                metrics = GenerationMetrics()
                finish_reason = None
                try:
                    # Create base response object (to match the openai pipeline)
                    base_response = OpenAIResponse(
                        id=response_id,
                        object="response",
                        created_at=int(generated_at),
                        status="in_progress",
                        instructions=instructions,
                        max_output_tokens=openai_request.max_output_tokens,
                        model=openai_request.model,
                        output=[],
                        output_text="",
                        temperature=openai_request.temperature,
                        top_p=openai_request.top_p,
                        previous_response_id=openai_request.previous_response_id,
                        store=openai_request.store,
                        usage={
                            "input_tokens": 0,  # get prompt tokens
                            "output_tokens": 0,
                            "total_tokens": 0,
                        },
                    )

                    # Send response.created event  (to match the openai pipeline)
                    yield f"event: response.created\ndata: {ResponseCreatedEvent(type='response.created', response=base_response).model_dump_json()}\n\n"

                    # Send response.in_progress event  (to match the openai pipeline)
                    yield f"event: response.in_progress\ndata: {ResponseInProgressEvent(type='response.in_progress', response=base_response).model_dump_json()}\n\n"

                    if deferred_compaction:
                        async with aclosing(
                            compaction.stream_response_context(
                                *compaction_args, **compaction_options
                            )
                        ) as progress:
                            async for update in progress:
                                if isinstance(update, compaction.CompactedContext):
                                    items, compaction_output = apply_compaction(update)
                                    gen_args.max_tokens = output_limit
                                    formatted_prompt, images, starts_in_thinking = (
                                        render_prompt(items)
                                    )
                                else:
                                    yield _response_sse_event(
                                        update["type"],
                                        {**update, "response_id": response_id},
                                    )
                        await _preflight_stream_context_budget(
                            endpoint="/responses",
                            model=openai_request.model,
                            prompt=formatted_prompt,
                            images=images or None,
                            audio=None,
                            args=gen_args,
                        )

                    for index, item in enumerate(compaction_output):
                        for event_type in (
                            "response.output_item.added",
                            "response.output_item.done",
                        ):
                            yield _response_sse_event(
                                event_type,
                                {
                                    "type": event_type,
                                    "output_index": index,
                                    "item": item,
                                },
                            )

                    output_indices = {}
                    pending_whitespace = {}
                    tool_delta_state = ToolCallDeltaState(tool_module, chat_tools)
                    tool_thinking_state = ThinkingStreamState(
                        starts_in_thinking,
                        gen_args.thinking_start_token,
                        gen_args.thinking_end_token,
                        allow_reopen=True,  # Fork: suppress tool markup in later reasoning.
                    )
                    function_item_ids = {}

                    def start_output_item(item):
                        item_id = item["id"]
                        if item_id in output_indices:
                            return
                        index = len(compaction_output) + len(output_indices)
                        output_indices[item_id] = index
                        pending = {**item, "status": "in_progress"}
                        if item["type"] == "message":
                            pending["content"] = []
                        elif item["type"] == "reasoning":
                            pending["summary"] = []
                        elif item["type"] == "function_call":
                            pending["arguments"] = ""
                        yield _response_sse_event(
                            "response.output_item.added",
                            {
                                "type": "response.output_item.added",
                                "output_index": index,
                                "item": pending,
                            },
                        )
                        if item["type"] == "message":
                            part = ContentPartOutputText(
                                type="output_text", text="", annotations=[]
                            )
                            yield f"event: response.content_part.added\ndata: {ResponseContentPartAddedEvent(type='response.content_part.added', item_id=item_id, output_index=index, content_index=0, part=part).model_dump_json()}\n\n"

                    def stream_delta(kind, delta, rate):
                        if kind == "reasoning":
                            item = {
                                "id": reasoning_item_id,
                                "type": "reasoning",
                                "summary": [],
                            }
                            event_type = "response.reasoning_text.delta"
                        else:
                            item = {
                                "id": message_id,
                                "type": "message",
                                "role": "assistant",
                                "content": [],
                            }
                            event_type = "response.output_text.delta"
                        text = pending_whitespace.get(kind, "") + delta
                        if item["id"] not in output_indices:
                            text = text.lstrip()
                        delta = text.rstrip()
                        pending_whitespace[kind] = text[len(delta) :]
                        if not delta:
                            return
                        yield from start_output_item(item)
                        yield _response_sse_event(
                            event_type,
                            {
                                "type": event_type,
                                "item_id": item["id"],
                                "output_index": output_indices[item["id"]],
                                "content_index": 0,
                                "delta": delta,
                                "timings": {"predicted_per_second": rate},
                                **(
                                    {"response_id": response_id}
                                    if kind == "reasoning"
                                    else {}
                                ),
                            },
                        )

                    def stream_tool_deltas(text):
                        for delta in tool_delta_state.feed(text):
                            call = tool_delta_state.calls[delta["index"]]
                            function = call["function"]
                            if (
                                tool_registry.get(function["name"], "function")
                                != "function"
                            ):
                                continue
                            item_id = function_item_ids.setdefault(
                                call["id"], f"fc_{uuid.uuid4().hex}"
                            )
                            yield from start_output_item(
                                {
                                    "id": item_id,
                                    "type": "function_call",
                                    "call_id": call["id"],
                                    **_response_function_call_name(
                                        function["name"], tool_registry
                                    ),
                                    "arguments": "",
                                }
                            )
                            arguments = delta["function"].get("arguments", "")
                            if arguments:
                                yield _response_sse_event(
                                    "response.function_call_arguments.delta",
                                    {
                                        "type": "response.function_call_arguments.delta",
                                        "item_id": item_id,
                                        "output_index": output_indices[item_id],
                                        "delta": arguments,
                                    },
                                )

                    # Stream text deltas using ResponseGenerator (continuous batching)
                    full_text = ""
                    usage_stats = {"input_tokens": 0, "output_tokens": 0}
                    tc_start = (
                        tool_module.tool_call_start
                        if tool_module is not None and chat_tools
                        else None
                    )
                    tc_end = (
                        tool_module.tool_call_end
                        if tool_module is not None and chat_tools
                        else None
                    )
                    tool_call_state = ToolCallStreamState(tc_start, tc_end)
                    thinking_state = make_response_stream_state(
                        processor,
                        starts_in_thinking,
                        gen_args.thinking_start_token,
                        gen_args.thinking_end_token,
                        prompt=formatted_prompt,
                        allow_reopen=tool_module is not None and bool(chat_tools),
                    )
                    reasoning_item_id = f"rs_{uuid.uuid4().hex}"
                    streamed_reasoning = ""

                    if runtime.response_generator is not None:
                        # generate() blocks on _cpu_preprocess + queue.get;
                        # offload so concurrent handlers preprocess in parallel.
                        ctx, token_iter = await asyncio.to_thread(
                            continuation.start_generation,
                            runtime.response_generator.generate,
                            formatted_prompt,
                            images if images else None,
                            None,  # audio
                            gen_args,
                        )
                        usage_stats["input_tokens"] = ctx.prompt_tokens

                        output_tokens = 0

                        def _next_token_resp_stream():
                            try:
                                return next(token_iter)
                            except StopIteration:
                                return None

                        while True:
                            # L2: drop the request if the client disconnected, so
                            # the daemon stops generating an orphaned request whose
                            # KV/load would otherwise accumulate. Mirrors audio.py.
                            if await request.is_disconnected():
                                token_iter.close()
                                break
                            token = await asyncio.to_thread(_next_token_resp_stream)
                            if token is None:
                                break
                            progress = getattr(token, "prompt_progress", None)
                            if progress is not None:
                                event = PromptProgress(
                                    response_id=response_id, **progress
                                )
                                yield _response_sse_event(
                                    event.type, event.model_dump()
                                )
                                continue
                            raw_delta = token.text
                            full_text += raw_delta
                            chunk_rate = metrics.record_chunk(token)
                            output_tokens = metrics.generated_tokens
                            timings = (
                                {"predicted_per_second": metrics.rate}
                                if metrics.rate is not None
                                else None
                            )
                            event = GenerationProgress(
                                response_id=response_id,
                                output_tokens=output_tokens,
                                timings=timings,
                            )
                            yield _response_sse_event(
                                event.type, event.model_dump(exclude_none=True)
                            )
                            last = token.finish_reason not in (None, "length")
                            thinking_delta = thinking_state.feed(raw_delta, last=last)
                            if thinking_delta.reasoning:
                                streamed_reasoning += thinking_delta.reasoning
                                for event in stream_delta(
                                    "reasoning", thinking_delta.reasoning, chunk_rate
                                ):
                                    yield event
                            for event in stream_tool_deltas(
                                tool_thinking_state.feed(
                                    raw_delta, last=bool(token.finish_reason)
                                ).content
                            ):
                                yield event
                            delta = thinking_delta.content
                            delta = tool_call_state.feed(delta, last=last)
                            usage_stats = {
                                "input_tokens": ctx.prompt_tokens,
                                "output_tokens": output_tokens,
                            }

                            if delta:
                                for event in stream_delta("message", delta, chunk_rate):
                                    yield event
                                await asyncio.sleep(0.01)

                            if token.finish_reason:
                                finish_reason = token.finish_reason
                                break
                    else:
                        # Fallback to stream_generate. Prefill measurements come
                        # from ResponseGenerator in normal local/worker serving.
                        token_iterator = continuation.stream_generation(
                            stream_generate,
                            model=model,
                            processor=processor,
                            prompt=formatted_prompt,
                            image=images,
                            vision_cache=runtime.model_cache.get("vision_cache"),
                            apc_manager=runtime.apc_manager,
                            args=gen_args,
                            **kwargs,
                        )

                        for chunk in token_iterator:
                            if chunk is None or not hasattr(chunk, "text"):
                                continue

                            raw_delta = chunk.text
                            full_text += raw_delta
                            chunk_rate = metrics.record_chunk(chunk)
                            event = GenerationProgress(
                                response_id=response_id,
                                output_tokens=metrics.generated_tokens,
                                timings=(
                                    {"predicted_per_second": metrics.rate}
                                    if metrics.rate is not None
                                    else None
                                ),
                            )
                            yield _response_sse_event(
                                event.type, event.model_dump(exclude_none=True)
                            )
                            chunk_finish = getattr(chunk, "finish_reason", None)
                            last = chunk_finish not in (None, "length")
                            thinking_delta = thinking_state.feed(raw_delta, last=last)
                            if thinking_delta.reasoning:
                                streamed_reasoning += thinking_delta.reasoning
                                for event in stream_delta(
                                    "reasoning", thinking_delta.reasoning, chunk_rate
                                ):
                                    yield event
                            for event in stream_tool_deltas(
                                tool_thinking_state.feed(
                                    raw_delta, last=bool(chunk_finish)
                                ).content
                            ):
                                yield event
                            delta = thinking_delta.content
                            delta = tool_call_state.feed(delta, last=last)
                            if chunk_finish is not None:
                                finish_reason = chunk_finish
                            usage_stats = {
                                "input_tokens": chunk.prompt_tokens,
                                "output_tokens": chunk.generation_tokens,
                            }

                            if delta:
                                for event in stream_delta("message", delta, chunk_rate):
                                    yield event
                                await asyncio.sleep(0.01)

                    parse_text, tail_reasoning, tail = _finish_tool_stream(
                        full_text,
                        finish_reason,
                        thinking_state,
                        tool_call_state,
                        tool_delta_state,
                    )
                    if tail_reasoning:
                        streamed_reasoning += tail_reasoning
                        for event in stream_delta(
                            "reasoning", tail_reasoning, metrics.rate
                        ):
                            yield event
                    if tail:
                        for event in stream_delta("message", tail, metrics.rate):
                            yield event

                    output_items, clean_text, _, output_finish_reason = (
                        _response_output_items_from_text(
                            parse_text,
                            message_id,
                            tool_module,
                            chat_tools,
                            tool_registry,
                            gen_args.thinking_start_token,
                            gen_args.thinking_end_token,
                            reasoning_item_id,
                            processor=processor,
                            starts_in_thinking=starts_in_thinking,
                            tool_delta_state=tool_delta_state,
                            use_template_content=(
                                tool_delta_state.parser_name == "inkling"
                                and message_id in output_indices
                            ),
                            prompt=formatted_prompt,
                            finish_reason=finish_reason,
                        )
                    )
                    # Fork (C461 fix round 4): the parsers were seeded with the
                    # continued client text masked; what is stored, retrieved and
                    # chained carries the client's own text.
                    _continued = continuation.ACTIVE.get()
                    if _continued is not None:
                        _continued.restore_output(output_items)
                        clean_text = _continued.restore_text("content", clean_text)
                    pending = tool_delta_state.incomplete_call
                    if pending and pending["id"] in function_item_ids:
                        output_items.append(
                            {
                                "type": "function_call",
                                "call_id": pending["id"],
                                "status": "incomplete",
                                **_response_function_call_name(
                                    pending["function"]["name"], tool_registry
                                ),
                                "arguments": pending["function"]["arguments"],
                            }
                        )
                    for item in output_items:
                        if item.get("call_id") in function_item_ids:
                            item["id"] = function_item_ids[item["call_id"]]
                    if clean_text and not any(
                        item["type"] == "message" for item in output_items
                    ):
                        output_items.insert(
                            sum(item["type"] == "reasoning" for item in output_items),
                            {
                                "id": message_id,
                                "type": "message",
                                "status": "completed",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": clean_text,
                                        "annotations": [],
                                    }
                                ],
                            },
                        )
                    completed_output = list(compaction_output)
                    for item in sorted(
                        output_items,
                        key=lambda item: output_indices.get(item["id"], float("inf")),
                    ):
                        for event in start_output_item(item):
                            yield event
                        output_index = output_indices[item["id"]]
                        completed_output.append(item)
                        if item["type"] == "reasoning" and streamed_reasoning:
                            yield _response_sse_event(
                                "response.reasoning_text.done",
                                {
                                    "type": "response.reasoning_text.done",
                                    "response_id": response_id,
                                    "item_id": item["id"],
                                    "output_index": output_index,
                                    "content_index": 0,
                                    "text": streamed_reasoning.strip(),
                                },
                            )
                        elif item["type"] == "message":
                            yield f"event: response.output_text.done\ndata: {ResponseOutputTextDoneEvent(type='response.output_text.done', item_id=message_id, output_index=output_index, content_index=0, text=clean_text, timings=_streaming_timings(metrics.rate, metrics)).model_dump_json()}\n\n"
                            final_content_part = ContentPartOutputText(
                                type="output_text", text=clean_text, annotations=[]
                            )
                            yield f"event: response.content_part.done\ndata: {ResponseContentPartDoneEvent(type='response.content_part.done', item_id=message_id, output_index=output_index, content_index=0, part=final_content_part).model_dump_json()}\n\n"
                        elif (
                            item["type"] == "function_call"
                            and item["status"] != "incomplete"
                        ):
                            yield _response_sse_event(
                                "response.function_call_arguments.done",
                                {
                                    "type": "response.function_call_arguments.done",
                                    "response_id": response_id,
                                    "item_id": item["id"],
                                    "output_index": output_index,
                                    "call_id": item.get("call_id"),
                                    "name": item.get("name"),
                                    "arguments": item.get("arguments") or "{}",
                                    "item": item,
                                },
                            )
                        yield _response_sse_event(
                            "response.output_item.done",
                            {
                                "type": "response.output_item.done",
                                "output_index": output_index,
                                "item": item,
                            },
                        )

                    finish_reason = (
                        "length"
                        if finish_reason == "length"
                        else (
                            "tool_calls"
                            if output_finish_reason == "tool_calls"
                            else finish_reason or "stop"
                        )
                    )
                    envelope = _build_metrics_envelope(
                        endpoint="/responses",
                        model=openai_request.model,
                        stream=True,
                        # Fork: upstream infers the label from
                        # `runtime.response_generator is not None`, which is
                        # true for the whole process lifetime once a model is
                        # loaded and so says nothing about this request. The
                        # worker stamps the path it actually took onto ctx.
                        backend=(
                            resolve_backend_label(ctx)
                            if runtime.response_generator is not None
                            else "generate"
                        ),
                        cached_tokens=metrics.cached_tokens,
                        sdpa_forced=metrics.sdpa_forced,  # Fork (M57)
                        sdpa_auto=metrics.sdpa_auto,  # Fork (M57)
                        verify_counters=metrics.verify_counters,  # Fork (M58)
                        apc_memory=getattr(metrics, "apc_memory", None),
                        draft_counters=draft_counters_of(
                            metrics
                        ),  # Fork (P426); (M87 s1) apc_memory
                        prompt_tokens=usage_stats["input_tokens"],
                        completion_tokens=usage_stats["output_tokens"],
                        generated_tokens=usage_stats["output_tokens"],
                        request_elapsed_s=time.perf_counter() - request_start,
                        request_started_s=request_start,
                        token_times=metrics.token_times,
                        prompt_tps=metrics.prompt_tps,
                        generation_tps=metrics.generation_tps,
                        decode_elapsed_s=(
                            metrics.decode_progress.elapsed
                            if metrics.decode_progress is not None
                            else None
                        ),
                        peak_memory_gb=metrics.peak_memory or None,
                        finish_reason=finish_reason,
                        image_count=len(images),
                        structured_output=bool(gen_args.logits_processors),
                        thinking_enabled=bool(gen_args.enable_thinking),
                    )
                    runtime.metrics.record_success(envelope)
                    metrics_finalized = True
                    completed_response = base_response.model_copy(
                        update={
                            "status": (
                                "incomplete"
                                if finish_reason == "length"
                                else "completed"
                            ),
                            "incomplete_details": (
                                {"reason": "max_output_tokens"}
                                if finish_reason == "length"
                                else None
                            ),
                            "output": completed_output,
                            "output_text": clean_text,
                            "usage": OpenAIUsage.from_metrics(
                                metrics,
                                usage_stats["input_tokens"],
                                usage_stats["output_tokens"],
                            ),
                            "timings": GenerationTimings.from_metrics(
                                metrics,
                                usage_stats["input_tokens"],
                                usage_stats["output_tokens"],
                            ),
                        }
                    )
                    _store_response(
                        completed_response,
                        current_input_items,
                        completed_output,
                        openai_request.previous_response_id,
                    )
                    terminal_event = f"response.{completed_response.status}"
                    yield _response_sse_event(
                        terminal_event,
                        {
                            "type": terminal_event,
                            "response": completed_response.model_dump(),
                            "timings": completed_response.timings.model_dump(),
                        },
                    )

                except Exception as e:
                    if not metrics_finalized:
                        runtime.metrics.record_failure(
                            endpoint="/responses",
                            model=openai_request.model,
                            stream=True,
                            error=str(e),
                        )
                        metrics_finalized = True
                    logger.exception("Responses stream generation failed: %s", e)
                    yield _response_stream_error(e, base_response)

                finally:
                    if token_iter is not None:
                        try:
                            token_iter.close()
                        except Exception:
                            pass
                    if not metrics_finalized:
                        runtime.metrics.record_failure(
                            endpoint="/responses",
                            model=openai_request.model,
                            stream=True,
                            error="stream_closed_before_completion",
                        )
                    logger.debug("Responses stream closed.")

            return StreamingResponse(
                _with_keepalives(stream_generator()),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        else:
            # Non-streaming response
            runtime.metrics.begin_request(
                endpoint="/responses",
                model=openai_request.model,
                stream=False,
            )
            try:
                full_text = ""
                prompt_tokens = 0
                output_tokens = 0
                metrics = GenerationMetrics()
                finish_reason = None

                if runtime.response_generator is not None:

                    def _blocking_resp():
                        metrics = GenerationMetrics()
                        ctx_, ti = runtime.response_generator.generate(
                            prompt=formatted_prompt,
                            images=images if images else None,
                            args=gen_args,
                        )
                        text = ""
                        ot = 0
                        fr = None
                        for tok in ti:
                            text += tok.text
                            ot += getattr(tok, "token_count", 1)
                            metrics.record_chunk(tok)
                            if tok.finish_reason:
                                fr = tok.finish_reason
                                break
                        try:
                            ti.close()
                        except Exception:
                            pass
                        # Fork: the trailing element is the path the GPU worker
                        # actually took. ctx_ is local to this closure, so the
                        # label has to ride out with the rest of the results.
                        return (
                            ctx_.prompt_tokens,
                            text,
                            ot,
                            fr,
                            metrics,
                            resolve_backend_label(ctx_),
                        )

                    (
                        prompt_tokens,
                        full_text,
                        output_tokens,
                        finish_reason,
                        metrics,
                        backend,
                    ) = await asyncio.to_thread(_blocking_resp)
                else:
                    result = generate(
                        model=model,
                        processor=processor,
                        prompt=formatted_prompt,
                        image=images,
                        verbose=logger.isEnabledFor(logging.DEBUG),
                        vision_cache=runtime.model_cache.get("vision_cache"),
                        apc_manager=runtime.apc_manager,
                        **gen_args.to_generate_kwargs(),
                        **kwargs,
                    )
                    full_text = result.text
                    prompt_tokens = result.prompt_tokens
                    output_tokens = result.generation_tokens
                    metrics.record_result(result)
                    finish_reason = getattr(result, "finish_reason", None) or "stop"
                    # Fork: no daemon ran this request; the endpoint called
                    # generate() itself.
                    backend = "generate"

                mx.clear_cache()
                gc.collect()

                output_items, content, reasoning, output_finish_reason = (
                    _response_output_items_from_text(
                        full_text,
                        message_id,
                        tool_module,
                        chat_tools,
                        tool_registry,
                        gen_args.thinking_start_token,
                        gen_args.thinking_end_token,
                        processor=processor,
                        starts_in_thinking=starts_in_thinking,
                        prompt=formatted_prompt,
                        finish_reason=finish_reason,
                    )
                )
                if finish_reason != "length" and output_finish_reason == "tool_calls":
                    finish_reason = "tool_calls"

                output_items = compaction_output + output_items
                response = OpenAIResponse(
                    id=response_id,
                    object="response",
                    created_at=int(generated_at),
                    status="incomplete" if finish_reason == "length" else "completed",
                    incomplete_details=(
                        {"reason": "max_output_tokens"}
                        if finish_reason == "length"
                        else None
                    ),
                    instructions=instructions,
                    max_output_tokens=openai_request.max_output_tokens,
                    model=openai_request.model,
                    output=output_items,
                    output_text=content,
                    temperature=openai_request.temperature,
                    top_p=openai_request.top_p,
                    previous_response_id=openai_request.previous_response_id,
                    store=openai_request.store,
                    usage=OpenAIUsage.from_metrics(
                        metrics, prompt_tokens, output_tokens
                    ),
                    timings=GenerationTimings.from_metrics(
                        metrics, prompt_tokens, output_tokens
                    ),
                )
                _store_response(
                    response,
                    current_input_items,
                    output_items,
                    openai_request.previous_response_id,
                )

                elapsed = time.perf_counter() - request_start
                logger.debug(
                    "responses done: prompt_tokens=%d output_tokens=%d "
                    "total_time=%.2fs",
                    prompt_tokens,
                    output_tokens,
                    elapsed,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    resp_text = content or ""
                    logger.debug(
                        "  response: %s",
                        resp_text[:200] + ("..." if len(resp_text) > 200 else ""),
                    )

                envelope = _build_metrics_envelope(
                    endpoint="/responses",
                    model=openai_request.model,
                    stream=False,
                    # Fork: threaded out of the blocking closure above rather
                    # than inferred from `runtime.response_generator is not
                    # None`, which only says a daemon is loaded.
                    backend=backend,
                    cached_tokens=metrics.cached_tokens,
                    sdpa_forced=metrics.sdpa_forced,  # Fork (M57)
                    sdpa_auto=metrics.sdpa_auto,  # Fork (M57)
                    verify_counters=metrics.verify_counters,  # Fork (M58)
                    apc_memory=getattr(metrics, "apc_memory", None),
                    draft_counters=draft_counters_of(
                        metrics
                    ),  # Fork (P426); (M87 s1) apc_memory
                    prompt_tokens=prompt_tokens,
                    completion_tokens=output_tokens,
                    generated_tokens=output_tokens,
                    request_elapsed_s=elapsed,
                    request_started_s=request_start,
                    token_times=metrics.token_times,
                    prompt_tps=metrics.prompt_tps,
                    generation_tps=metrics.generation_tps,
                    peak_memory_gb=metrics.peak_memory or None,
                    finish_reason=finish_reason,
                    image_count=len(images),
                    structured_output=bool(gen_args.logits_processors),
                    thinking_enabled=bool(gen_args.enable_thinking),
                )
                runtime.metrics.record_success(envelope)

                return response

            except PromptTooLongError as e:
                runtime.metrics.record_failure(
                    endpoint="/responses",
                    model=openai_request.model,
                    stream=False,
                    error=str(e),
                )
                mx.clear_cache()
                gc.collect()
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                runtime.metrics.record_failure(
                    endpoint="/responses",
                    model=openai_request.model,
                    stream=False,
                    error=str(e),
                )
                logger.exception("Responses generation failed: %s", e)
                mx.clear_cache()
                gc.collect()
                if isinstance(e, APCColdCapacityUnavailable):  # Fork (M87 s2)
                    return JSONResponse(
                        status_code=503, content={"error": e.as_error()}
                    )
                if isinstance(e, ToolCallParseError):
                    # A failed response may retain decoded template text, but
                    # must not expose the raw invalid call through a fallback.
                    decoded = _parse_response_template(
                        full_text, processor, prompt=formatted_prompt
                    )
                    output, content, _, _ = _response_output_items_from_text(
                        full_text if decoded is not None else "",
                        message_id,
                        None,
                        [],
                        {},
                        gen_args.thinking_start_token,
                        gen_args.thinking_end_token,
                        processor=processor,
                        starts_in_thinking=starts_in_thinking,
                        prompt=formatted_prompt,
                    )
                    return OpenAIResponse(
                        id=response_id,
                        object="response",
                        created_at=int(generated_at),
                        status="failed",
                        model=openai_request.model,
                        output=output,
                        output_text=content,
                        error=_tool_call_error(e),
                        usage=OpenAIUsage.from_metrics(
                            metrics, prompt_tokens, output_tokens
                        ),
                    )
                raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        logger.exception("Unexpected error in /responses endpoint: %s", e)
        mx.clear_cache()
        gc.collect()
        raise HTTPException(
            status_code=500, detail=f"An unexpected error occurred: {e}"
        )


async def chat_completions_endpoint(request: ChatRequest, http_request: Request):
    # Fork: the largest rewrite in this file (753 -> 832 lines). Its 38 absent
    # upstream lines are two substitutions, not losses:
    #  1. `chunk.model_dump_json(...)` -> `chunk.to_sse_json()` (a19e900f), which
    #     omits `timings` when unset because OpenWebUI's SSE parser dies on an
    #     explicit null. Accounts for all 7 of them.
    #  2. upstream's `ThinkingStreamState.feed` on the streaming path ->
    #     `_step_thinking_state(..., thinking_format)`, the fork's positional
    #     opener scan. /v1/responses still uses ThinkingStreamState; 08723a3f
    #     unioned their marker sets, so the two are one decision.
    # The video plumbing (4d468e85 / #1492) and the per-token thinking split
    # (b3d2380d / #1266) are both fully landed here — do not re-derive them from
    # this function's divergence.
    """
    Generate text based on a prompt and optional images.
    Prompt must be a list of chat messages, including system, user, and assistant messages.
    System message will be ignored if not already in the prompt.
    Can operate in streaming or non-streaming mode.
    """

    request_start = time.perf_counter()
    try:
        adapter_path = (
            request.adapter_path
            if "adapter_path" in request.model_fields_set
            else _INHERIT_ADAPTER
        )

        compacted_context = None
        # Fork: chat compaction is a server switch, default OFF (MLX_VLM_CHAT_COMPACTION /
        # --chat-compaction). Upstream also compacts by default at 75% of the
        # effective context limit (#2602). The fork keeps its explicit opt-in and
        # handles oversized prompts without it via the existing soft clamp
        # (_apply_generation_budget).
        # Off: context_management is never read. On: it is validated as upstream does
        # (422) and only a non-empty list reaches compaction, which then bounds
        # max_tokens by the remaining context as upstream does. Tests:
        # test_chat_request_contracts.py.
        if chat_compaction_enabled():
            try:
                context_management = validate_chat_context_management(
                    request.context_management
                )
            except ValidationError as exc:
                raise HTTPException(
                    status_code=422, detail=json.loads(exc.json(include_url=False))
                ) from exc
            request = request.model_copy(
                update={"context_management": context_management}
            )
        else:
            context_management = None
        if context_management:
            _prepare_chat_tool_choice([], request.tools, request.tool_choice)
            model, processor, config = await asyncio.to_thread(
                get_cached_model, request.model, adapter_path
            )
            result = await compaction.compact_response_context(
                request,
                [
                    {**message.model_dump(exclude_none=True), "type": "message"}
                    for message in request.messages
                ],
                model,
                processor,
                config,
                _read_tenant_id(http_request),
                build_gen_args=_build_gen_args,
                apply_chat_template=apply_chat_template,
                generate=generate,
                automatic=True,
            )
            compacted_context = result
            if result.changed:
                request = request.model_copy(
                    update={
                        "messages": [
                            ChatMessage.model_validate(
                                {k: v for k, v in item.items() if k != "type"}
                            )
                            for item in result.items
                        ]
                    }
                )

        kwargs = {}

        images = []
        audio = []
        videos = []
        processed_messages = []
        for message in request.messages:
            if isinstance(message.content, list):
                if message.role == "user":
                    for item in message.content:
                        if not isinstance(item, dict):
                            continue
                        item_type = item.get("type")
                        if item_type == "input_image":
                            images.append(item["image_url"])
                        elif item_type == "image_url":
                            images.append(item["image_url"]["url"])
                        elif item_type == "input_audio":
                            audio.append(_decode_input_audio_data(item["input_audio"]))
                        elif item_type in ("input_video", "video_url", "video"):
                            video = _extract_video_reference(item)
                            if video:
                                videos.append(video)
            # Fork (C461 fix round 2): the assistant-thinking strip runs once the
            # model -- and so its own thinking markers -- is known (below).
            processed_messages.append(
                _chat_message_to_prompt(
                    message.model_dump(exclude_none=True), strip=False
                )
            )

        stable_messages = compaction.with_transient_context(
            processed_messages, request, include_suffix=False
        )
        recovered_tool_context = stable_messages is not processed_messages
        processed_messages = compaction.with_transient_context(
            processed_messages, request
        )

        _normalize_instruction_messages(processed_messages)
        # Fork (C461 fix round 4): decided before any model load, as 4cd6fd40
        # did, on the content 4cd6fd40's family-agnostic leading-block strip
        # would leave. The model-aware strip below governs rendering only.
        _ensure_effective_input(
            assistant_thinking_stripped_view(processed_messages),
            images=images,
            audio=audio,
            videos=videos,
        )

        processed_messages, tools, tool_choice = _prepare_chat_tool_choice(
            processed_messages,
            request.tools,
            request.tool_choice,
        )

        model, processor, config = await asyncio.to_thread(
            get_cached_model, request.model, adapter_path
        )
        # Fork (C461 fix round 2): only reasoning this model's template marks.
        strip_prior_assistant_thinking(
            [processed_messages, stable_messages], model_thinking_formats(processor)
        )

        video_resolution = resolve_video_inputs(
            processor,
            videos,
            images=images,
            fps=2.0,
            max_frames=16,
        )
        images, videos = video_resolution.images, video_resolution.videos
        if video_resolution.used_fallback:
            logger.info(
                "Processor %s has no native video support; sending %d of %d "
                "sampled frames as ordered images.",
                processor.__class__.__name__,
                video_resolution.selected_count,
                video_resolution.sampled_count,
            )

        # Detect tool parser from chat template
        tool_parser_type = _infer_tool_parser_from_processor(
            processor, override=request.tool_parser
        )
        tool_module = load_tool_module(tool_parser_type) if tool_parser_type else None
        if not tools:
            tool_module = None

        try:
            gen_args = _build_gen_args(
                request, processor, tenant_id=_read_tenant_id(http_request)
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
        if tools and tool_module is not None:
            gen_args.skip_special_tokens = False
        if compacted_context is not None:
            gen_args.max_tokens = compacted_context.max_output_tokens

        # Per-chat PromptCacheState for prefix-cache reuse across turns.
        # Resolve the session BEFORE rendering the chat template — when
        # caching is active, merge cache-alignment template kwargs (e.g.
        # preserve_thinking for unsloth-modified Qwen templates) so prior-turn
        # renderings stay token-aligned with what was previously cached. The
        # kwargs are silent no-ops on templates that don't reference them.
        active_continuation = continuation.ACTIVE.get() is not None
        serial_policy = getattr(
            runtime.response_generator, "serial_prefix_policy", None
        )
        serial_prefix = (
            not active_continuation and callable(serial_policy) and serial_policy()
        )
        gen_args.serial_prefix = serial_prefix
        gen_args.serial_request_id = (
            f"chatcmpl-{uuid.uuid4()}" if serial_prefix else None
        )
        # Fork (M87 s2): a continuation's memory line names its response's id too.
        name_request_for_policy(gen_args, f"chatcmpl-{uuid.uuid4()}")
        gen_args.serial_request_local = recovered_tool_context
        gen_args.serial_cancel = Event() if serial_prefix else None
        if serial_prefix:
            chat_id, prompt_cache_state = _resolve_chat_id(http_request, request), None
            gen_args.serial_chat_id = chat_id  # Fork (M87 s2): reaches the pool
        elif not active_continuation:
            chat_id, prompt_cache_state, _ = _resolve_session(http_request, request)
        else:
            # Fork: a live continuation already owns its decoder.
            chat_id, prompt_cache_state = None, None

        has_prefix_policy = serial_prefix or prompt_cache_state is not None
        template_kwargs = gen_args.to_template_kwargs()
        if has_prefix_policy:
            template_kwargs.update(get_cache_alignment_kwargs())
        if tool_choice is not None:
            template_kwargs["tool_choice"] = tool_choice

        formatted_prompt = continuation.render_prompt(
            apply_chat_template,
            processor,
            config,
            processed_messages,
            num_images=len(images),
            num_audios=len(audio),
            video=videos or None,
            tools=tools,
            **template_kwargs,
        )
        if request.transient_context and not (images or audio or videos):
            _normalize_instruction_messages(stable_messages)
            # Fork: match required/specific tool-policy instructions in
            # both renderings so the verified prefix reaches canonical history.
            stable_messages, _, _ = _prepare_chat_tool_choice(
                stable_messages, request.tools, request.tool_choice
            )
            gen_args.cache_prefix = apply_chat_template(
                processor,
                config,
                stable_messages,
                add_generation_prompt=False,
                tools=tools,
                **template_kwargs,
            )

        logger.debug(
            "chat/completions request: model=%s images=%d audio=%d videos=%d "
            "max_tokens=%s temp=%s stream=%s chat_id=%s",
            request.model,
            len(images),
            len(audio),
            len(videos),
            gen_args.max_tokens,
            gen_args.temperature,
            request.stream,
            chat_id or "<none>",
        )

        # Resolve the thinking format for the SSE state machine. Prefer the
        # family detected in the rendered prompt; fall back to a union of all
        # registry families (+ explicit tokens) so output-emitted tags are
        # still split out of visible content. Seed in_thinking when the
        # rendered prompt ends inside an (unclosed) thinking block.
        thinking_format = _resolve_streaming_thinking_format(
            formatted_prompt,
            gen_args.thinking_start_token,
            gen_args.thinking_end_token,
        )
        thinking_prefilled = _has_prefilled_opener(
            processor, template_kwargs
        ) or _is_prompt_inside_thinking(
            formatted_prompt,
            gen_args.thinking_start_token,
            gen_args.thinking_end_token,
        )

        parse_tools = partial(
            parse_assistant_tool_calls,
            tool_module=tool_module,
            tools=tools,
            starts_in_thinking=thinking_prefilled,
            thinking_start_token=gen_args.thinking_start_token,
            thinking_end_token=gen_args.thinking_end_token,
        )

        # Mark the session's cache as asymmetric so stream_generate can anchor
        # the cache at end-of-user on multi-turn thinking conversations.
        if has_prefix_policy:
            # Fork (P369 round-6 F23): the flag rides on THIS request (forwarded
            # through generate()), never on the shared session another queued
            # request on the same chat could be reading.
            kwargs["is_asymmetric_rendering"] = _is_template_thinking_asymmetric(
                formatted_prompt
            )
            # Fork (M48): retention plan for this request — the token boundary the
            # next request will reproduce, plus a predictor of the client's echo of
            # this turn. Media requests get no plan on the legacy route (their
            # prompt ids carry expanded media tokens, C500); on the serial route
            # the plan counts the render's text ids and the worker maps it
            # through the admitted ids (M87 s2, scope 5). Request-local evidence
            # also gets no plan, because the client echoes its assistant turn
            # without that temporary input.
            session_retention = None
            _media = bool(images or audio or videos)
            if not (
                (_media and not serial_prefix)
                or request.transient_context
                or request.tool_result_context
            ):
                from ..generate.common import SessionRetention

                _tk = getattr(processor, "tokenizer", processor)
                _msgs = list(processed_messages)
                _tkw = dict(template_kwargs)
                _tools = tools
                _start, _end = (
                    gen_args.thinking_start_token,
                    gen_args.thinking_end_token,
                )
                # Fork (M87 s2): the next turn's render holds the same media.
                _media_kw = (
                    dict(
                        num_images=len(images),
                        num_audios=len(audio),
                        video=videos or None,
                    )
                    if _media
                    else dict(num_images=0, num_audios=0)
                )
                _render = lambda msgs, **kw: apply_chat_template(  # noqa: E731
                    processor,
                    config,
                    msgs,
                    tools=_tools,
                    **_media_kw,
                    **kw,
                )
                try:
                    # Fork (C461): the served encoding (shared encoder), not a
                    # second whole-string tokenization of the render.
                    _prompt_ids = encode_prompt_ids(_tk, formatted_prompt)
                    _boundary = _retention_boundary(
                        prompt_ids=_prompt_ids,
                        messages=_msgs,
                        tokenizer=_tk,
                        render=_render,
                        template_kwargs=_tkw,
                    )
                except Exception as e:  # never fail a request over the plan
                    logger.warning(
                        "retention plan failed (%s: %s); legacy path",
                        type(e).__name__,
                        e,
                    )
                    _boundary = None

                if _boundary is not None:
                    _generator_backend = runtime.response_generator is not None

                    def _canonical_suffix_fn(
                        answer_text, prompt_ids, _tk=_tk, _b=_boundary
                    ):
                        calls_present = False
                        if tool_module is not None:
                            calls_present = bool(parse_tools(answer_text).calls)
                        # Fork (C461 fix round 2, Sol 4): replay the content THIS
                        # response delivers (its own mode's parse), i.e. what the
                        # client echoes on the next request.
                        if request.stream:
                            visible = _chat_streamed_content(
                                answer_text,
                                processor,
                                formatted_prompt,
                                gen_args,
                                thinking_format,
                                thinking_prefilled,
                                generator_backend=_generator_backend,
                                tool_module=tool_module,
                            )
                        else:
                            visible = _chat_visible_content(
                                answer_text, processor, formatted_prompt, gen_args
                            )[2]
                        return _canonical_assistant_suffix(
                            answer_text=answer_text,
                            prompt_ids=prompt_ids,
                            boundary=_b,
                            messages=_msgs,
                            tokenizer=_tk,
                            render=_render,
                            template_kwargs=_tkw,
                            tool_calls_present=calls_present,
                            thinking_start_token=_start,
                            thinking_end_token=_end,
                            processor=processor,
                            prompt=formatted_prompt,
                            starts_in_thinking=thinking_prefilled,
                            visible_content=visible,
                            thinking_formats=model_thinking_formats(processor),
                        )

                    session_retention = SessionRetention(
                        _boundary,
                        _canonical_suffix_fn,
                        text_ids=_prompt_ids if _media else None,
                    )
            kwargs["session_retention"] = session_retention

        if request.stream:
            # Streaming response using ResponseGenerator for continuous batching
            runtime.metrics.begin_request(
                endpoint="/chat/completions",
                model=request.model,
                stream=True,
            )
            await _preflight_stream_context_budget(
                endpoint="/chat/completions",
                model=request.model,
                prompt=formatted_prompt,
                images=images if images else None,
                audio=audio if audio else None,
                videos=videos if videos else None,
                args=gen_args,
            )

            async def stream_generator():
                token_iterator = None
                token_iter = None  # For ResponseGenerator cleanup
                metrics_finalized = False
                metrics = GenerationMetrics()
                finish_reason = None
                emit_usage = bool(
                    request.stream_options and request.stream_options.include_usage
                )
                try:
                    output_tokens = 0
                    full_output = ""
                    output_text = ""
                    stream_prompt_tokens = 0
                    tool_calls_made = False
                    tool_delta_state = ToolCallDeltaState(tool_module, tools)
                    # Response templates consume structured tool regions. Split
                    # reasoning separately so the tool parser still sees their markup.
                    tool_thinking_state = ThinkingStreamState(
                        thinking_prefilled,
                        gen_args.thinking_start_token,
                        gen_args.thinking_end_token,
                        allow_reopen=True,  # Fork: suppress tool markup in later reasoning.
                    )

                    # Use ResponseGenerator if available, otherwise fall back to stream_generate
                    if runtime.response_generator is not None:
                        # generate() does blocking Queue.get — run off event
                        # loop. prompt_cache_state routes the request through
                        # the cached-request handler on the GPU thread when
                        # non-None (per-chat prefix reuse + snapshot rewind).
                        # Forward prompt_cache_state only when a session is
                        # active so callers/fakes with the base 4-arg generate
                        # signature stay compatible.
                        _gen_extra = (
                            {"prompt_cache_state": prompt_cache_state}
                            if prompt_cache_state is not None
                            else {}
                        )
                        if (
                            has_prefix_policy
                            and kwargs.get("session_retention") is not None
                        ):
                            _gen_extra["session_retention"] = kwargs[
                                "session_retention"
                            ]  # Fork (M48)
                        if (
                            has_prefix_policy
                            and kwargs.get("is_asymmetric_rendering") is not None
                        ):
                            _gen_extra["is_asymmetric_rendering"] = kwargs[
                                "is_asymmetric_rendering"
                            ]  # Fork (P369 round-6 F23)
                        if videos:
                            _gen_extra["videos"] = videos
                        ctx, token_iter = await asyncio.to_thread(
                            lambda: continuation.start_generation(
                                runtime.response_generator.generate,
                                formatted_prompt,
                                images if images else None,
                                audio if audio else None,
                                gen_args,
                                **_gen_extra,
                            )
                        )

                        output_tokens = 0
                        request_id = (
                            gen_args.serial_request_id or f"chatcmpl-{uuid.uuid4()}"
                        )
                        # Fork: upstream builds a single `thinking_state` here and
                        # drives it with `.feed()`. We build the same object, but
                        # only USE it when it is the response-template state --
                        # i.e. when the model actually ships a `parse_response`
                        # template, which is upstream's new capability and is
                        # authoritative when present. Otherwise
                        # `make_response_stream_state` would hand back a plain
                        # ThinkingStreamState, and on THIS path the fork's
                        # `_step_thinking_state` scan supersedes its `.feed()`:
                        # feed() mis-splits token-spanning tags, leaks tag
                        # prefixes as content, and handles only one transition
                        # per token. See `_step_thinking_state`'s docstring.
                        thinking_state = make_response_stream_state(
                            processor,
                            prompt_has_open_thinking(
                                formatted_prompt,
                                gen_args.enable_thinking,
                                gen_args.thinking_start_token,
                                gen_args.thinking_end_token,
                            ),
                            gen_args.thinking_start_token,
                            gen_args.thinking_end_token,
                            prompt=formatted_prompt,
                        )
                        use_response_template = isinstance(
                            thinking_state, ResponseTemplateStreamState
                        )
                        # Thinking-state machine driven by the THINKING_FORMATS
                        # registry. Seeded in_thinking=True when the rendered
                        # prompt ends inside a thinking block (Gemma 4 global
                        # opener / unsloth-Qwen tail-prefilled opener).
                        in_thinking = thinking_prefilled
                        accumulated = ""
                        full_output = ""  # raw output for tool call parsing
                        # Track tool-call state to suppress markup from content
                        tc_start = tool_module.tool_call_start if tool_module else None
                        tc_end = tool_module.tool_call_end if tool_module else None
                        tool_call_state = ToolCallStreamState(tc_start, tc_end)

                        def _next_token():
                            try:
                                return next(token_iter)
                            except StopIteration:
                                return None

                        while True:
                            # L2: stop generating if the client has gone away.
                            # Without this the daemon keeps prefilling/decoding an
                            # orphaned request (its KV/load accumulating → false
                            # memory-critical). close() fires the cooperative
                            # _cancel(uid) so the daemon drops it. Mirrors audio.py.
                            if await http_request.is_disconnected():
                                token_iter.close()
                                break
                            token = await asyncio.to_thread(_next_token)
                            if token is None:
                                break
                            if getattr(token, "prompt_progress", None) is not None:
                                continue
                            full_output += token.text
                            chunk_rate = metrics.record_chunk(token)
                            output_tokens = metrics.generated_tokens

                            # Detect thinking boundaries
                            last = token.finish_reason not in (None, "length")
                            if use_response_template:
                                thinking_delta = thinking_state.feed(
                                    token.text, last=last
                                )
                                delta_reasoning = thinking_delta.reasoning
                                delta_content = thinking_delta.content
                            else:
                                # Fork: the helper appends the token to
                                # `accumulated` internally — callers pass the
                                # *previous* accumulated and the *new* token only.
                                (
                                    in_thinking,
                                    accumulated,
                                    delta_reasoning,
                                    delta_content,
                                ) = _step_thinking_state(
                                    token.text,
                                    in_thinking,
                                    accumulated,
                                    thinking_format,
                                )
                            tool_deltas = tool_delta_state.feed(
                                tool_thinking_state.feed(
                                    token.text, last=bool(token.finish_reason)
                                ).content
                            )

                            # Suppress tool-call markup from content
                            delta_content = tool_call_state.feed(
                                delta_content, last=last
                            )

                            chunk_logprobs = None
                            if (
                                request.logprobs
                                and token.finish_reason != "stop"
                                and getattr(token, "token_count", 1)
                                > 0  # Fork (P369 round-6 F21)
                            ):
                                req_top_k = int(request.top_logprobs or 0)
                                chunk_logprobs = ChatLogprobs(
                                    content=[
                                        _make_logprob_content(
                                            runtime.response_generator.tokenizer,
                                            token.token,
                                            token.logprobs,
                                            top_logprobs=token.top_logprobs,
                                            top_k=req_top_k,
                                        )
                                    ]
                                )

                            # Skip empty deltas (e.g. suppressed tool-call tokens)
                            has_payload = (
                                bool(delta_content)
                                or bool(delta_reasoning)
                                or bool(tool_deltas)
                                or chunk_logprobs is not None
                            )
                            if has_payload:
                                choices = [
                                    ChatStreamChoice(
                                        delta=ChatMessage(
                                            role="assistant",
                                            content=delta_content,
                                            reasoning=delta_reasoning,
                                            tool_calls=tool_deltas or None,
                                        ),
                                        logprobs=chunk_logprobs,
                                    )
                                ]
                                chunk_data = ChatStreamChunk(
                                    id=request_id,
                                    created=int(time.time()),
                                    model=request.model,
                                    choices=choices,
                                    timings=StreamingTimings(
                                        predicted_per_second=chunk_rate
                                    ),
                                )

                                yield f"data: {chunk_data.to_sse_json()}\n\n"

                            if token.finish_reason:
                                finish_reason = token.finish_reason
                                break

                        parse_text, tail_reasoning, tail = _finish_tool_stream(
                            full_output,
                            finish_reason,
                            thinking_state,
                            tool_call_state,
                            tool_delta_state,
                        )
                        if tail or tail_reasoning:
                            chunk_data = ChatStreamChunk(
                                id=request_id,
                                created=int(time.time()),
                                model=request.model,
                                choices=[
                                    ChatStreamChoice(
                                        delta=ChatMessage(
                                            role="assistant",
                                            content=tail,
                                            reasoning=tail_reasoning,
                                        )
                                    )
                                ],
                                # Fork (M57): sdpa counters on terminal chunks only
                                timings=_streaming_timings(metrics.rate),
                            )
                            yield f"data: {chunk_data.model_dump_json()}\n\n"

                        # Parse tool calls from full output and emit final chunk
                        terminal_emitted = False
                        if tool_module is not None:
                            tc = parse_tools(parse_text, finish_reason=finish_reason)
                            remaining_calls = tool_delta_state.finish(
                                tc.calls, incomplete=finish_reason == "length"
                            )
                            if tc.calls:
                                tool_calls_made = True
                                finish_reason = (
                                    "length"
                                    if finish_reason == "length"
                                    else "tool_calls"
                                )
                                terminal_emitted = True
                                choices = [
                                    ChatStreamChoice(
                                        finish_reason=finish_reason,
                                        delta=ChatMessage(
                                            role="assistant",
                                            tool_calls=remaining_calls or None,
                                        ),
                                    )
                                ]
                                chunk_data = ChatStreamChunk(
                                    id=request_id,
                                    created=int(time.time()),
                                    model=request.model,
                                    choices=choices,
                                    # Fork (M57): sdpa counters on terminal chunks only
                                    timings=_streaming_timings(metrics.rate, metrics),
                                )
                                yield f"data: {chunk_data.to_sse_json()}\n\n"
                        if not terminal_emitted:
                            finish_reason = finish_reason or "stop"
                            chunk_data = _final_chat_chunk(
                                request_id,
                                request.model,
                                finish_reason,
                                metrics.rate,
                                metrics,  # Fork (M57)
                            )
                            yield f"data: {chunk_data.to_sse_json()}\n\n"
                        if emit_usage:
                            chunk_data = _chat_usage_chunk(
                                request_id,
                                request.model,
                                metrics,
                                ctx.prompt_tokens,
                                output_tokens,
                            )
                            yield f"data: {chunk_data.to_sse_json()}\n\n"
                    else:
                        # Fallback to stream_generate
                        token_iterator = continuation.stream_generation(
                            stream_generate,
                            model=model,
                            processor=processor,
                            prompt=formatted_prompt,
                            image=images,
                            audio=audio,
                            video=videos,
                            vision_cache=runtime.model_cache.get("vision_cache"),
                            apc_manager=runtime.apc_manager,
                            args=gen_args,
                            **kwargs,
                        )

                        request_id = f"chatcmpl-{uuid.uuid4()}"
                        output_text = ""
                        thinking_state = make_response_stream_state(
                            processor,
                            prompt_has_open_thinking(
                                formatted_prompt,
                                gen_args.enable_thinking,
                                gen_args.thinking_start_token,
                                gen_args.thinking_end_token,
                            ),
                            gen_args.thinking_start_token,
                            gen_args.thinking_end_token,
                            prompt=formatted_prompt,
                            allow_reopen=True,  # Fork: hide later reasoning in fallback chat.
                        )
                        tool_call_state = ToolCallStreamState(
                            tool_module.tool_call_start if tool_module else None,
                            tool_module.tool_call_end if tool_module else None,
                        )
                        for chunk in token_iterator:
                            if chunk is None or not hasattr(chunk, "text"):
                                continue

                            output_text += chunk.text
                            stream_prompt_tokens = chunk.prompt_tokens
                            output_tokens = chunk.generation_tokens
                            chunk_rate = metrics.record_chunk(chunk)
                            chunk_finish = getattr(chunk, "finish_reason", None)
                            if chunk_finish is not None:
                                finish_reason = chunk_finish

                            last = chunk_finish not in (None, "length")
                            thinking_delta = thinking_state.feed(chunk.text, last=last)
                            tool_deltas = tool_delta_state.feed(
                                tool_thinking_state.feed(
                                    chunk.text, last=bool(chunk_finish)
                                ).content
                            )
                            delta_content = tool_call_state.feed(
                                thinking_delta.content, last=last
                            )
                            if delta_content or thinking_delta.reasoning or tool_deltas:
                                choices = [
                                    ChatStreamChoice(
                                        delta=ChatMessage(
                                            role="assistant",
                                            content=delta_content,
                                            reasoning=thinking_delta.reasoning,
                                            tool_calls=tool_deltas or None,
                                        )
                                    )
                                ]
                                chunk_data = ChatStreamChunk(
                                    id=request_id,
                                    created=int(time.time()),
                                    model=request.model,
                                    choices=choices,
                                    timings=StreamingTimings(
                                        predicted_per_second=chunk_rate
                                    ),
                                )

                                yield f"data: {chunk_data.to_sse_json()}\n\n"
                                await asyncio.sleep(0.01)

                        parse_text, tail_reasoning, tail = _finish_tool_stream(
                            output_text,
                            finish_reason,
                            thinking_state,
                            tool_call_state,
                            tool_delta_state,
                        )
                        if tail or tail_reasoning:
                            chunk_data = ChatStreamChunk(
                                id=request_id,
                                created=int(time.time()),
                                model=request.model,
                                choices=[
                                    ChatStreamChoice(
                                        delta=ChatMessage(
                                            role="assistant",
                                            content=tail,
                                            reasoning=tail_reasoning,
                                        )
                                    )
                                ],
                                # Fork (M57): sdpa counters on terminal chunks only
                                timings=_streaming_timings(metrics.rate),
                            )
                            yield f"data: {chunk_data.to_sse_json()}\n\n"

                        tc = (
                            parse_tools(parse_text, finish_reason=finish_reason)
                            if tool_module is not None
                            else None
                        )
                        remaining_calls = tool_delta_state.finish(
                            tc.calls if tc else [], incomplete=finish_reason == "length"
                        )
                        if tc is not None and tc.calls:
                            tool_calls_made = True
                            finish_reason = (
                                "length" if finish_reason == "length" else "tool_calls"
                            )
                            chunk_data = ChatStreamChunk(
                                id=request_id,
                                created=int(time.time()),
                                model=request.model,
                                choices=[
                                    ChatStreamChoice(
                                        finish_reason=finish_reason,
                                        delta=ChatMessage(
                                            role="assistant",
                                            tool_calls=remaining_calls or None,
                                        ),
                                    )
                                ],
                                # Fork (M57): sdpa counters on terminal chunks only
                                timings=_streaming_timings(metrics.rate, metrics),
                            )
                        else:
                            finish_reason = finish_reason or "stop"
                            chunk_data = _final_chat_chunk(
                                request_id,
                                request.model,
                                finish_reason,
                                metrics.rate,
                                metrics,  # Fork (M57)
                            )
                        yield f"data: {chunk_data.to_sse_json()}\n\n"
                        if emit_usage:
                            chunk_data = _chat_usage_chunk(
                                request_id,
                                request.model,
                                metrics,
                                stream_prompt_tokens,
                                output_tokens,
                            )
                            yield f"data: {chunk_data.to_sse_json()}\n\n"

                    metrics_text = full_output or output_text
                    completion_tokens = max(
                        0,
                        output_tokens
                        - _count_thinking_tag_tokens(
                            metrics_text,
                            gen_args.thinking_start_token,
                            gen_args.thinking_end_token,
                        ),
                    )
                    envelope = _build_metrics_envelope(
                        endpoint="/chat/completions",
                        model=request.model,
                        stream=True,
                        # Fork: this is the site the bug was reported against.
                        # `runtime.response_generator is not None` is true for
                        # the whole process lifetime, so every request routed to
                        # the serial cached-session path was labelled
                        # "continuous_batching". ctx carries the real path, and
                        # session_id + cached_tokens say whether the
                        # serialization bought any prefix reuse.
                        backend=(
                            resolve_backend_label(ctx)
                            if runtime.response_generator is not None
                            else "generate"
                        ),
                        session_id=chat_id,
                        cached_tokens=metrics.cached_tokens,
                        sdpa_forced=metrics.sdpa_forced,  # Fork (M57)
                        sdpa_auto=metrics.sdpa_auto,  # Fork (M57)
                        verify_counters=metrics.verify_counters,  # Fork (M58)
                        apc_memory=getattr(metrics, "apc_memory", None),
                        draft_counters=draft_counters_of(
                            metrics
                        ),  # Fork (P426); (M87 s1) apc_memory
                        prompt_tokens=(
                            ctx.prompt_tokens
                            if runtime.response_generator is not None
                            else stream_prompt_tokens
                        ),
                        completion_tokens=completion_tokens,
                        generated_tokens=output_tokens,
                        request_elapsed_s=time.perf_counter() - request_start,
                        request_started_s=request_start,
                        token_times=metrics.token_times,
                        prompt_tps=metrics.prompt_tps,
                        generation_tps=metrics.generation_tps,
                        decode_elapsed_s=(
                            metrics.decode_progress.elapsed
                            if metrics.decode_progress is not None
                            else None
                        ),
                        peak_memory_gb=metrics.peak_memory or None,
                        finish_reason=finish_reason,
                        image_count=len(images),
                        audio_count=len(audio),
                        structured_output=bool(gen_args.logits_processors),
                        thinking_enabled=bool(gen_args.enable_thinking),
                        tool_parser=tool_parser_type,
                        tool_calls=tool_calls_made,
                    )
                    runtime.metrics.record_success(envelope)
                    metrics_finalized = True

                    # Signal stream end
                    yield "data: [DONE]\n\n"

                    elapsed = time.perf_counter() - request_start
                    logger.debug(
                        "chat/completions stream done: tokens=%d total_time=%.2fs",
                        output_tokens,
                        elapsed,
                    )

                except Exception as e:
                    if not metrics_finalized:
                        runtime.metrics.record_failure(
                            endpoint="/chat/completions",
                            model=request.model,
                            stream=True,
                            error=str(e),
                        )
                        metrics_finalized = True
                    logger.exception("Chat completion stream generation failed: %s", e)
                    if isinstance(e, APCColdCapacityUnavailable):
                        error = e.as_error()
                    elif isinstance(e, ToolCallParseError):
                        error = _tool_call_error(e)
                    else:
                        error = {"message": str(e), "type": "server_error"}
                    error_data = json.dumps({"error": error})
                    yield f"data: {error_data}\n\n"

                finally:
                    # The request can close before the submission thread returns.
                    if token_iter is not None:
                        try:
                            token_iter.close()
                        except Exception:
                            pass
                    elif gen_args.serial_cancel is not None:
                        gen_args.serial_cancel.set()
                    if not metrics_finalized:
                        runtime.metrics.record_failure(
                            endpoint="/chat/completions",
                            model=request.model,
                            stream=True,
                            error="stream_closed_before_completion",
                        )
                    logger.debug("Chat completion stream closed.")

            return StreamingResponse(
                _with_keepalives(stream_generator()),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    **(
                        {"X-Request-ID": gen_args.serial_request_id}
                        if serial_prefix
                        else {}
                    ),
                },
            )

        else:
            # Non-streaming response
            runtime.metrics.begin_request(
                endpoint="/chat/completions",
                model=request.model,
                stream=False,
            )
            try:
                full_text = ""
                prompt_tokens = 0
                output_tokens = 0
                metrics = GenerationMetrics()
                finish_reason = None

                collected_logprobs: List[
                    Tuple[int, float, Optional[List[Tuple[int, float]]]]
                ] = []

                if runtime.response_generator is not None:

                    def _blocking_generate():
                        metrics = GenerationMetrics()
                        logprobs: List[
                            Tuple[int, float, Optional[List[Tuple[int, float]]]]
                        ] = []
                        text = ""
                        pt = gt = 0
                        fr = None
                        _gen_extra = (
                            {"prompt_cache_state": prompt_cache_state}
                            if prompt_cache_state is not None
                            else {}
                        )
                        if (
                            has_prefix_policy
                            and kwargs.get("session_retention") is not None
                        ):
                            _gen_extra["session_retention"] = kwargs[
                                "session_retention"
                            ]  # Fork (M48)
                        if (
                            has_prefix_policy
                            and kwargs.get("is_asymmetric_rendering") is not None
                        ):
                            _gen_extra["is_asymmetric_rendering"] = kwargs[
                                "is_asymmetric_rendering"
                            ]  # Fork (P369 round-6 F23)
                        if videos:
                            _gen_extra["videos"] = videos
                        ctx, token_iter = runtime.response_generator.generate(
                            prompt=formatted_prompt,
                            images=images if images else None,
                            audio=audio if audio else None,
                            args=gen_args,
                            **_gen_extra,
                        )
                        pt = ctx.prompt_tokens
                        try:
                            for token in token_iter:
                                text += token.text
                                gt += getattr(token, "token_count", 1)
                                metrics.record_chunk(token)
                                if (
                                    request.logprobs
                                    and token.finish_reason != "stop"
                                    and getattr(token, "token_count", 1)
                                    > 0  # Fork (P369 round-6 F21)
                                ):
                                    logprobs.append(
                                        (
                                            token.token,
                                            token.logprobs,
                                            token.top_logprobs,
                                        )
                                    )
                                if token.finish_reason:
                                    fr = token.finish_reason
                                    break
                        finally:
                            with suppress(Exception):
                                token_iter.close()
                        # Fork: the trailing element is the path the GPU worker
                        # actually took. ctx is local to this closure, so the
                        # label has to ride out with the rest of the results.
                        return (
                            pt,
                            text,
                            gt,
                            fr,
                            metrics,
                            logprobs,
                            resolve_backend_label(ctx),
                        )

                    (
                        prompt_tokens,
                        full_text,
                        output_tokens,
                        finish_reason,
                        metrics,
                        collected_logprobs,
                        backend,
                    ) = await (
                        _wait_for_serial_chat(
                            http_request, _blocking_generate, gen_args.serial_cancel
                        )
                        if serial_prefix
                        else asyncio.to_thread(_blocking_generate)
                    )
                else:
                    gen_result = generate(
                        model=model,
                        processor=processor,
                        prompt=formatted_prompt,
                        image=images,
                        audio=audio,
                        video=videos,
                        verbose=logger.isEnabledFor(logging.DEBUG),
                        vision_cache=runtime.model_cache.get("vision_cache"),
                        apc_manager=runtime.apc_manager,
                        **gen_args.to_generate_kwargs(),
                        **kwargs,
                    )
                    full_text = gen_result.text
                    prompt_tokens = gen_result.prompt_tokens
                    output_tokens = gen_result.generation_tokens
                    metrics.record_result(gen_result)
                    finish_reason = getattr(gen_result, "finish_reason", None) or "stop"
                    # Fork: no daemon ran this request; the endpoint called
                    # generate() itself.
                    backend = "generate"

                mx.clear_cache()
                gc.collect()

                # Fork (C461 fix round 2): one split, shared with retention.
                template_response, reasoning, content = _chat_visible_content(
                    full_text, processor, formatted_prompt, gen_args
                )

                # Count raw generated tokens minus thinking tag tokens (clamped,
                # like the streaming sibling and both Anthropic sites)
                completion_tokens = max(
                    0,
                    output_tokens
                    - _count_thinking_tag_tokens(
                        full_text,
                        gen_args.thinking_start_token,
                        gen_args.thinking_end_token,
                    ),
                )

                usage_stats = UsageStats.from_metrics(
                    metrics, prompt_tokens, completion_tokens
                )

                # Parse tool calls from generated output
                parsed_tool_calls = None
                if tool_module is not None:
                    tc = parse_tools(full_text, finish_reason=finish_reason)
                    if tc.calls:
                        parsed_tool_calls = tc.calls
                        clean_remaining = tc.remaining_text or ""
                        if template_response is not None:
                            # Preserve successfully decoded template content;
                            # message-wide call markers can erase it from the
                            # raw extractor's remainder. Keep the original
                            # remainder when template parsing falls back.
                            clean_remaining = ToolCallStreamState(
                                tool_module.tool_call_start, tool_module.tool_call_end
                            ).feed(content, last=True)
                        content = (
                            strip_protocol_markers(
                                clean_remaining or "",
                                tool_module,
                                gen_args.thinking_start_token,
                                gen_args.thinking_end_token,
                            )
                            or None
                        )

                if parsed_tool_calls and finish_reason != "length":
                    finish_reason = "tool_calls"
                finish_reason = finish_reason or "stop"

                response_logprobs = None
                if request.logprobs and collected_logprobs:
                    tokenizer = (
                        processor.tokenizer
                        if hasattr(processor, "tokenizer")
                        else processor
                    )
                    req_top_k = int(request.top_logprobs or 0)
                    response_logprobs = ChatLogprobs(
                        content=[
                            _make_logprob_content(
                                tokenizer,
                                tid,
                                lp,
                                top_logprobs=top_lps,
                                top_k=req_top_k,
                            )
                            for tid, lp, top_lps in collected_logprobs
                        ]
                    )

                # Repair model-emitted strict-JSON that slipped a trailing
                # comma / unquoted key past the logits processor (or when no
                # structured constraint was active but a JSON response is
                # expected). No-op on plain prose.
                content = sanitize_strict_json(content) if content else content

                choices = [
                    ChatChoice(
                        finish_reason=finish_reason,
                        message=ChatMessage(
                            role="assistant",
                            content=content if content else None,
                            reasoning=reasoning,
                            tool_calls=parsed_tool_calls,
                        ),
                        logprobs=response_logprobs,
                    )
                ]
                result = ChatResponse(
                    id=gen_args.serial_request_id or f"chatcmpl-{uuid.uuid4()}",
                    created=int(time.time()),
                    model=request.model,
                    usage=usage_stats,
                    choices=choices,
                    timings=GenerationTimings.from_metrics(
                        metrics, prompt_tokens, output_tokens
                    ),
                )

                elapsed = time.perf_counter() - request_start
                logger.debug(
                    "chat/completions done: prompt_tokens=%d completion_tokens=%d "
                    "total_time=%.2fs peak_memory=%.2fGB",
                    prompt_tokens,
                    completion_tokens,
                    elapsed,
                    metrics.peak_memory,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    resp_text = content or ""
                    logger.debug(
                        "  response: %s",
                        resp_text[:200] + ("..." if len(resp_text) > 200 else ""),
                    )

                envelope = _build_metrics_envelope(
                    endpoint="/chat/completions",
                    model=request.model,
                    stream=False,
                    # Fork: threaded out of the blocking closure above rather
                    # than inferred from `runtime.response_generator is not
                    # None`, which only says a daemon is loaded. See the
                    # streaming site for the full note.
                    backend=backend,
                    session_id=chat_id,
                    cached_tokens=metrics.cached_tokens,
                    sdpa_forced=metrics.sdpa_forced,  # Fork (M57)
                    sdpa_auto=metrics.sdpa_auto,  # Fork (M57)
                    verify_counters=metrics.verify_counters,  # Fork (M58)
                    apc_memory=getattr(metrics, "apc_memory", None),
                    draft_counters=draft_counters_of(
                        metrics
                    ),  # Fork (P426); (M87 s1) apc_memory
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    generated_tokens=output_tokens,
                    request_elapsed_s=elapsed,
                    request_started_s=request_start,
                    token_times=metrics.token_times,
                    prompt_tps=metrics.prompt_tps,
                    generation_tps=metrics.generation_tps,
                    peak_memory_gb=metrics.peak_memory or None,
                    finish_reason=finish_reason,
                    image_count=len(images),
                    audio_count=len(audio),
                    structured_output=bool(gen_args.logits_processors),
                    thinking_enabled=bool(gen_args.enable_thinking),
                    tool_parser=tool_parser_type,
                    tool_calls=bool(parsed_tool_calls),
                )
                runtime.metrics.record_success(envelope)

                return result

            except PromptTooLongError as e:
                runtime.metrics.record_failure(
                    endpoint="/chat/completions",
                    model=request.model,
                    stream=False,
                    error=str(e),
                )
                mx.clear_cache()
                gc.collect()
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                runtime.metrics.record_failure(
                    endpoint="/chat/completions",
                    model=request.model,
                    stream=False,
                    error=str(e),
                )
                logger.exception("Chat completion generation failed: %s", e)
                mx.clear_cache()
                gc.collect()
                if isinstance(e, APCColdCapacityUnavailable):
                    return JSONResponse(
                        status_code=503, content={"error": e.as_error()}
                    )
                if isinstance(e, ToolCallParseError):
                    return JSONResponse(
                        status_code=500, content={"error": _tool_call_error(e)}
                    )
                raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    except HTTPException as http_exc:
        # Re-raise HTTP exceptions (like model loading failure)
        raise http_exc
    except Exception as e:
        # Catch unexpected errors
        logger.exception("Unexpected error in /chat/completions endpoint: %s", e)
        mx.clear_cache()
        gc.collect()
        raise HTTPException(
            status_code=500, detail=f"An unexpected error occurred: {e}"
        )


# Fork: everything from here to the end of the file is the fork-only legacy
# /v1/completions (text) endpoint and its helpers (b49708d9). Upstream serves no
# such route.
async def completions_endpoint(request: Request):
    """Legacy OpenAI text-completions endpoint (``/v1/completions``).

    The crucial difference from ``/chat/completions``: the ``prompt`` string is
    fed to the model **verbatim**. There is NO ``apply_chat_template`` call, NO
    thinking-token injection, and NO tool-call parsing — the raw continuation is
    returned. It reuses the same generation machinery as chat: ``get_cached_model``,
    ``_build_gen_args`` for sampling params, ``ResponseGenerator.generate`` (or the
    ``generate`` fallback), the metrics envelope, and the usage builder.

    Honors ``stop`` (truncate at first match, finish_reason="stop"), ``echo``
    (prepend the prompt), and streaming. Only ``n==1`` is supported.
    """
    request_start = time.perf_counter()
    body = await request.json()
    try:
        completion_request = CompletionRequest(**body)
    except Exception as e:
        # Never raise on bad input — return a proper OpenAI-style error body.
        raise HTTPException(status_code=400, detail=f"Invalid request body: {e}")

    if completion_request.n is not None and completion_request.n != 1:
        raise HTTPException(
            status_code=400,
            detail=(
                f"n={completion_request.n} is not supported; this endpoint only "
                "serves a single completion (n=1)."
            ),
        )

    # The prompt is fed to the model verbatim — no chat template.
    raw_prompt = completion_request.first_prompt()
    stop_sequences = _normalize_stop_sequences(completion_request.stop)
    echo = bool(completion_request.echo)

    try:
        model, processor, config = get_cached_model(
            completion_request.model, _adapter_path_or_inherit(completion_request)
        )

        try:
            gen_args = _build_gen_args(
                completion_request, processor, tenant_id=_read_tenant_id(request)
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        # Completions are a raw continuation: force thinking OFF so no thinking
        # budget / wrapper machinery engages and the output is never split.
        gen_args.enable_thinking = False
        gen_args.thinking_budget = None

        logger.debug(
            "completions request: model=%s prompt_len=%d max_tokens=%s temp=%s "
            "stream=%s echo=%s stops=%d",
            completion_request.model,
            len(raw_prompt),
            gen_args.max_tokens,
            gen_args.temperature,
            completion_request.stream,
            echo,
            len(stop_sequences),
        )

        created = int(time.time())
        request_id = f"cmpl-{uuid.uuid4().hex}"
        name_request_for_policy(gen_args, request_id)  # Fork (M87 s2)

        if completion_request.stream:
            runtime.metrics.begin_request(
                endpoint="/v1/completions",
                model=completion_request.model,
                stream=True,
            )
            await _preflight_stream_context_budget(
                endpoint="/v1/completions",
                model=completion_request.model,
                prompt=raw_prompt,
                images=None,
                audio=None,
                args=gen_args,
            )

            async def stream_generator():
                token_iterator = None
                token_iter = None
                metrics_finalized = False
                metrics = GenerationMetrics()
                finish_reason = None
                prompt_tokens = 0
                output_tokens = 0
                full_output = ""
                emitted = ""  # what we've already streamed to the client
                echo_emitted = not echo  # prompt prefix already sent?
                try:
                    if runtime.response_generator is not None:
                        ctx, token_iter = await asyncio.to_thread(
                            runtime.response_generator.generate,
                            raw_prompt,
                            None,  # images
                            None,  # audio
                            gen_args,
                        )
                        prompt_tokens = ctx.prompt_tokens
                        # Fork: was the "continuous_batching" literal, which is
                        # wrong whenever the worker is on the diffusion or
                        # speculative loop. This endpoint never passes a
                        # prompt_cache_state, so it cannot hit cached_session.
                        backend = resolve_backend_label(ctx)

                        def _next_token():
                            try:
                                return next(token_iter)
                            except StopIteration:
                                return None

                    else:
                        token_iterator = stream_generate(
                            model=model,
                            processor=processor,
                            prompt=raw_prompt,
                            vision_cache=runtime.model_cache.get("vision_cache"),
                            apc_manager=runtime.apc_manager,
                            **gen_args.to_generate_kwargs(),
                        )
                        backend = "generate"

                        def _next_token():
                            try:
                                return next(token_iterator)
                            except StopIteration:
                                return None

                    if not echo_emitted:
                        echo_emitted = True
                        chunk = CompletionStreamChunk(
                            id=request_id,
                            created=created,
                            model=completion_request.model,
                            choices=[CompletionStreamChoice(text=raw_prompt, index=0)],
                        )
                        yield f"data: {chunk.to_sse_json()}\n\n"

                    stop_hit = False
                    while True:
                        if await request.is_disconnected():
                            if token_iter is not None:
                                token_iter.close()
                            break
                        token = await asyncio.to_thread(_next_token)
                        if token is None:
                            break
                        if not hasattr(token, "text"):
                            continue
                        # GenerationResult.generation_tokens is cumulative;
                        # StreamingToken lacks it and is counted per-token.
                        gen_count = getattr(token, "generation_tokens", None)
                        if gen_count is not None:
                            output_tokens = int(gen_count)
                        else:
                            output_tokens += getattr(token, "token_count", 1)
                        if prompt_tokens == 0:
                            prompt_tokens = int(getattr(token, "prompt_tokens", 0) or 0)
                        metrics.record_chunk(token)
                        full_output += token.text

                        # Honor stop sequences: stream only up to the first
                        # occurrence, then finish. The matched sequence and any
                        # trailing text are withheld from the output.
                        truncated, matched = _truncate_at_stop(
                            full_output, stop_sequences
                        )
                        if matched is not None:
                            stop_hit = True
                            delta = truncated[len(emitted) :]
                            emitted = truncated
                            finish_reason = "stop"
                        else:
                            # Fork: hold back a trailing PARTIAL stop sequence. A
                            # `_truncate_at_stop` check alone only fires once the whole
                            # sequence is in `full_output`, by which point its leading
                            # bytes have already been streamed as earlier tokens —
                            # `stop="END"` arriving as "EN" + "D" emitted "EN" to the
                            # client and then withheld nothing, because by the time the
                            # match existed the delta was empty. Same failure the
                            # thinking-marker code above documents, same helper.
                            # `max()` because `emitted` must never shrink: a partial
                            # can start before bytes already sent, and those cannot be
                            # unstreamed.
                            safe_end = len(full_output)
                            partial_at = _partial_tag_start_pos(
                                full_output, tuple(stop_sequences)
                            )
                            if partial_at is not None:
                                safe_end = max(len(emitted), partial_at)
                            delta = full_output[len(emitted) : safe_end]
                            emitted = full_output[:safe_end]

                        if delta:
                            chunk = CompletionStreamChunk(
                                id=request_id,
                                created=created,
                                model=completion_request.model,
                                choices=[CompletionStreamChoice(text=delta, index=0)],
                            )
                            yield f"data: {chunk.to_sse_json()}\n\n"

                        if stop_hit:
                            break
                        if getattr(token, "finish_reason", None):
                            finish_reason = token.finish_reason
                            break

                    # Fork: flush whatever the partial-stop hold-back above is still
                    # sitting on. A generation ending in "EN" with stop="END" never
                    # completes the sequence, so those bytes are real output — without
                    # this they are silently dropped, which is a worse bug than the
                    # leak the hold-back fixes.
                    if not stop_hit and len(emitted) < len(full_output):
                        tail = full_output[len(emitted) :]
                        emitted = full_output
                        chunk = CompletionStreamChunk(
                            id=request_id,
                            created=created,
                            model=completion_request.model,
                            choices=[CompletionStreamChoice(text=tail, index=0)],
                        )
                        yield f"data: {chunk.to_sse_json()}\n\n"

                    finish_reason = finish_reason or "stop"
                    yield (
                        "data: "
                        f"{_completion_final_chunk(request_id, completion_request.model, created, finish_reason, metrics).to_sse_json()}"
                        "\n\n"
                    )

                    completion_tokens = max(0, output_tokens)
                    envelope = _build_metrics_envelope(
                        endpoint="/v1/completions",
                        model=completion_request.model,
                        stream=True,
                        backend=backend,
                        cached_tokens=metrics.cached_tokens,
                        sdpa_forced=metrics.sdpa_forced,  # Fork (M57)
                        sdpa_auto=metrics.sdpa_auto,  # Fork (M57)
                        verify_counters=metrics.verify_counters,  # Fork (M58)
                        apc_memory=getattr(metrics, "apc_memory", None),
                        draft_counters=draft_counters_of(
                            metrics
                        ),  # Fork (P426); (M87 s1) apc_memory
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        generated_tokens=output_tokens,
                        request_elapsed_s=time.perf_counter() - request_start,
                        request_started_s=request_start,
                        token_times=metrics.token_times,
                        prompt_tps=metrics.prompt_tps,
                        generation_tps=metrics.generation_tps,
                        peak_memory_gb=metrics.peak_memory or None,
                        finish_reason=finish_reason,
                    )
                    runtime.metrics.record_success(envelope)
                    metrics_finalized = True

                    yield (
                        "data: "
                        f"{_completion_usage_chunk(request_id, completion_request.model, created, metrics, prompt_tokens, output_tokens).to_sse_json()}"
                        "\n\n"
                    )
                    yield "data: [DONE]\n\n"

                except Exception as e:
                    if not metrics_finalized:
                        runtime.metrics.record_failure(
                            endpoint="/v1/completions",
                            model=completion_request.model,
                            stream=True,
                            error=str(e),
                        )
                        metrics_finalized = True
                    logger.exception("Completion stream generation failed: %s", e)
                    error_data = json.dumps(
                        {
                            "error": (
                                e.as_error()  # Fork (M87 s2): as the chat endpoint
                                if isinstance(e, APCColdCapacityUnavailable)
                                else str(e)
                            )
                        }
                    )
                    yield f"data: {error_data}\n\n"
                finally:
                    if token_iter is not None:
                        try:
                            token_iter.close()
                        except Exception:
                            pass
                    if not metrics_finalized:
                        runtime.metrics.record_failure(
                            endpoint="/v1/completions",
                            model=completion_request.model,
                            stream=True,
                            error="stream_closed_before_completion",
                        )
                    mx.clear_cache()
                    gc.collect()

            return StreamingResponse(
                stream_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        # Non-streaming response
        runtime.metrics.begin_request(
            endpoint="/v1/completions",
            model=completion_request.model,
            stream=False,
        )
        try:
            full_text = ""
            prompt_tokens = 0
            output_tokens = 0
            metrics = GenerationMetrics()
            finish_reason = None

            if runtime.response_generator is not None:

                def _blocking_generate():
                    metrics = GenerationMetrics()
                    text = ""
                    ot = 0
                    fr = None
                    ctx, token_iter = runtime.response_generator.generate(
                        prompt=raw_prompt,
                        images=None,
                        audio=None,
                        args=gen_args,
                    )
                    for tok in token_iter:
                        text += tok.text
                        ot += getattr(tok, "token_count", 1)
                        metrics.record_chunk(tok)
                        if tok.finish_reason:
                            fr = tok.finish_reason
                            break
                    try:
                        token_iter.close()
                    except Exception:
                        pass
                    # Fork: the trailing element is the path the GPU worker
                    # actually took; ctx is local to this closure.
                    return (
                        ctx.prompt_tokens,
                        text,
                        ot,
                        fr,
                        metrics,
                        resolve_backend_label(ctx),
                    )

                (
                    prompt_tokens,
                    full_text,
                    output_tokens,
                    finish_reason,
                    metrics,
                    backend,
                ) = await asyncio.to_thread(_blocking_generate)
            else:
                gen_result = generate(
                    model=model,
                    processor=processor,
                    prompt=raw_prompt,
                    verbose=logger.isEnabledFor(logging.DEBUG),
                    vision_cache=runtime.model_cache.get("vision_cache"),
                    apc_manager=runtime.apc_manager,
                    **gen_args.to_generate_kwargs(),
                )
                full_text = gen_result.text
                prompt_tokens = gen_result.prompt_tokens
                output_tokens = gen_result.generation_tokens
                metrics.record_result(gen_result)
                finish_reason = getattr(gen_result, "finish_reason", None) or "stop"
                backend = "generate"

            mx.clear_cache()
            gc.collect()

            # Honor stop sequences: truncate at the first occurrence.
            completion_text, matched_stop = _truncate_at_stop(full_text, stop_sequences)
            if matched_stop is not None:
                finish_reason = "stop"
            output_text = (raw_prompt + completion_text) if echo else completion_text

            completion_tokens = max(0, output_tokens)
            usage_stats = UsageStats.from_metrics(
                metrics, prompt_tokens, completion_tokens
            )

            result = CompletionResponse(
                id=request_id,
                created=created,
                model=completion_request.model,
                choices=[
                    CompletionChoice(
                        text=output_text,
                        index=0,
                        finish_reason=finish_reason or "stop",
                        logprobs=None,
                    )
                ],
                usage=usage_stats,
                timings=GenerationTimings.from_metrics(
                    metrics, prompt_tokens, output_tokens
                ),
            )

            envelope = _build_metrics_envelope(
                endpoint="/v1/completions",
                model=completion_request.model,
                stream=False,
                backend=backend,
                cached_tokens=metrics.cached_tokens,
                sdpa_forced=metrics.sdpa_forced,  # Fork (M57)
                sdpa_auto=metrics.sdpa_auto,  # Fork (M57)
                verify_counters=metrics.verify_counters,  # Fork (M58)
                apc_memory=getattr(metrics, "apc_memory", None),
                draft_counters=draft_counters_of(
                    metrics
                ),  # Fork (P426); (M87 s1) apc_memory
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                generated_tokens=output_tokens,
                request_elapsed_s=time.perf_counter() - request_start,
                request_started_s=request_start,
                token_times=metrics.token_times,
                prompt_tps=metrics.prompt_tps,
                generation_tps=metrics.generation_tps,
                peak_memory_gb=metrics.peak_memory or None,
                finish_reason=finish_reason or "stop",
            )
            runtime.metrics.record_success(envelope)
            return result

        except PromptTooLongError as e:
            runtime.metrics.record_failure(
                endpoint="/v1/completions",
                model=completion_request.model,
                stream=False,
                error=str(e),
            )
            mx.clear_cache()
            gc.collect()
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            runtime.metrics.record_failure(
                endpoint="/v1/completions",
                model=completion_request.model,
                stream=False,
                error=str(e),
            )
            logger.exception("Completion generation failed: %s", e)
            mx.clear_cache()
            gc.collect()
            if isinstance(e, APCColdCapacityUnavailable):  # Fork (M87 s2)
                return JSONResponse(status_code=503, content={"error": e.as_error()})
            raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        logger.exception("Unexpected error in /completions endpoint: %s", e)
        mx.clear_cache()
        gc.collect()
        raise HTTPException(
            status_code=500, detail=f"An unexpected error occurred: {e}"
        )
