"""Normalize compatible API requests into server generation arguments."""

import json
import logging  # Fork: for the resolved-sampling log in _build_gen_args
import os  # Fork: MLX_VLM_CHAT_COMPACTION switch
import re  # Fork: _strip_assistant_thinking's tag-regex stripping
from typing import Any, List, Optional, Tuple, Union

from pydantic import Field, TypeAdapter  # Fork: gated context_management validation
from typing_extensions import Annotated

from ..generate import DEFAULT_REPETITION_CONTEXT_SIZE
from ..generate.common import resolve_sampling_defaults
from ..prompt_utils import (  # Fork: THINKING_FORMATS registry for the assistant-thinking strip
    THINKING_FORMATS,
    detect_thinking_format,
    extract_text_from_content,
    normalize_image_content,
)
from ..structured import build_json_schema_logits_processor
from .generation import (  # Fork: the registry generation_defaults overlay in _build_gen_args.
    GenerationArguments,
    get_server_enable_thinking,
    get_server_generation_defaults,
    get_server_max_tokens,
    get_server_thinking_budget,
    get_server_thinking_end_token,
    get_server_thinking_start_token,
)
from .runtime import runtime

# Fork: `mlx_vlm.server`, not this module's dotted name, so the resolved-sampling
# line below stays on the logger operators already configure for the server.
logger = logging.getLogger("mlx_vlm.server")

_DISABLED_REASONING_EFFORTS = {"none", "off", "disabled", "false", "0"}

# Fork: chat compaction switch. Default OFF so a chat request is served exactly as
# before the v0.7.6 sync; see chat_compaction_enabled().
CHAT_COMPACTION_ENV = "MLX_VLM_CHAT_COMPACTION"
_ENABLED_VALUES = {"1", "on", "true", "yes"}


def chat_compaction_enabled() -> bool:
    # Fork: read per request so the CLI flag (exported to the env) and the env agree.
    """Whether /v1/chat/completions may honour ``context_management`` (default off)."""
    return os.environ.get(CHAT_COMPACTION_ENV, "off").strip().lower() in _ENABLED_VALUES


def _context_management_adapter():
    # Fork: upstream's ChatRequest field type, applied only when the switch is on.
    from .schemas import CompactionControl

    return TypeAdapter(
        Optional[Annotated[List[CompactionControl], Field(max_length=1)]]
    )


def validate_chat_context_management(value: Any):
    # Fork: strict upstream validation for the gated chat path; raises ValidationError.
    """Validate a chat request's ``context_management`` as upstream's schema does."""
    return _context_management_adapter().validate_python(value)


def model_thinking_formats(processor) -> Optional[Tuple[Any, ...]]:
    # Fork (C461 fix round 2): the thinking markers of THIS model's template.
    """The THINKING_FORMATS families the model's chat template itself uses.

    ``(family,)`` when the template contains one of the registry's openers,
    ``()`` when it has a template but no thinking markers (nothing to strip),
    ``None`` when no template is available (the caller then falls back to the
    registry families).
    """
    for owner in (processor, getattr(processor, "tokenizer", None)):
        template = getattr(owner, "chat_template", None)
        if isinstance(template, dict):
            template = template.get("default") or next(
                (t for t in template.values() if isinstance(t, str)), None
            )
        if isinstance(template, str) and template:
            fmt = detect_thinking_format(template)
            return (fmt,) if fmt is not None else ()
    return None


def _strip_assistant_thinking(content: str, formats=None) -> str:
    # Fork: moved from server/openai.py at the v0.7.6 sync (one normalizer path).
    # Fork (C461): only reasoning the server can identify -- a LEADING
    # ``opener...closer`` block of the MODEL'S OWN thinking family (``formats``,
    # from model_thinking_formats) -- is removed. Blocks elsewhere, a closer
    # without an opener, and other families' spellings are visible text the
    # client sent (``Print </think> exactly.`` used to reach the model as
    # ``exactly.``, ``Print <channel|> exactly.`` too on V); the separate
    # reasoning field is the template's business.
    """Remove a leading reasoning block from a prior assistant message's content.

    A block is recognised for the families in ``formats`` (the model's own,
    see :func:`model_thinking_formats`; ``None``: every family in
    THINKING_FORMATS, for callers without a template): the content, after
    leading whitespace, starts with one of the family's openers and a closer of
    the same family follows. Trailing newlines after the closer go with it.
    Anything else is left as written.
    """
    body = content.lstrip()
    for fmt in THINKING_FORMATS if formats is None else formats:
        for op in fmt.openers:
            if not body.startswith(op):
                continue
            closers = [
                (idx, cl) for cl in fmt.closers if (idx := body.find(cl, len(op))) >= 0
            ]
            if not closers:
                continue
            idx, cl = min(closers)
            body = re.sub(r"^\n*", "", body[idx + len(cl) :])
            return body.strip()
    return content.strip()


def _chat_message_to_prompt(message, *, strip=None):
    # Fork (C461 fix round 2): ``strip`` is the assistant-thinking strip to apply
    # (a callable; default: the registry-wide one, for callers without a
    # template; False: none -- the chat endpoint strips once the model, and so
    # its thinking family, is known). Passed explicitly, never patched in.
    content = message.get("content")
    if isinstance(content, list):
        content = (
            normalize_image_content(content)
            if message["role"] == "user"
            else extract_text_from_content(content)
        )
    # Fork: strip thinking blocks from prior assistant turns (token bloat across
    # multi-turn chats). Done here so the endpoint and compaction's renderer share
    # one path; pinned by tests/test_chat_request_contracts.py.
    if strip is None:
        strip = _strip_assistant_thinking
    if strip and message["role"] == "assistant" and isinstance(content, str):
        content = strip(content)
    msg = {"role": message["role"], "content": content}
    # Preserve tool-calling metadata.
    # Ensure arguments are dicts (not JSON strings) for Jinja templates
    # that iterate them with |items (e.g. Qwen3.5).
    if message.get("tool_calls") is not None:
        normalized_calls = []
        for tc in message.get("tool_calls"):
            tc = dict(tc) if isinstance(tc, dict) else tc
            if isinstance(tc, dict) and "function" in tc:
                fn = dict(tc["function"])
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        fn["arguments"] = {}
                tc["function"] = fn
            normalized_calls.append(tc)
        msg["tool_calls"] = normalized_calls
    if message.get("tool_call_id") is not None:
        msg["tool_call_id"] = message.get("tool_call_id")
    if message.get("name") is not None:
        msg["name"] = message.get("name")
    if message.get("reasoning_content") is not None:
        msg["reasoning_content"] = message.get("reasoning_content")
        msg["reasoning"] = message.get("reasoning_content")

    return msg


def assistant_thinking_stripped_view(messages):
    # Fork (C461 fix round 4): the pre-load input check's view.
    """``messages`` with each assistant string content passed through the
    family-agnostic leading-block strip (every registry family), as new dicts;
    ``messages`` is not changed. Needs no model: the chat endpoint decides its
    effective-input rejection on this before loading anything."""
    out = []
    for message in messages or []:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("content"), str)
        ):
            message = {
                **message,
                "content": _strip_assistant_thinking(message["content"]),
            }
        out.append(message)
    return out


def strip_prior_assistant_thinking(message_lists, formats) -> None:
    # Fork (C461 fix round 2): the chat endpoint's deferred strip.
    """Apply the model's thinking strip to every assistant message (string
    content) in ``message_lists``, in place, once per message object."""
    seen = set()
    for messages in message_lists:
        for message in messages or []:
            if id(message) in seen or not isinstance(message, dict):
                continue
            seen.add(id(message))
            if message.get("role") == "assistant" and isinstance(
                message.get("content"), str
            ):
                message["content"] = _strip_assistant_thinking(
                    message["content"], formats
                )


def _normalize_instruction_messages(
    chat_messages: List[dict],
    instructions: Optional[str] = None,
) -> Optional[str]:
    """Combine API instructions into the leading system message for templates."""
    instruction_parts = [instructions] if instructions else []
    conversation = []

    for message in chat_messages:
        if message.get("role") in ("system", "developer"):
            content = message.get("content")
            if content:
                instruction_parts.append(str(content))
        else:
            conversation.append(message)

    normalized_instructions = "\n\n".join(instruction_parts) or None
    if normalized_instructions:
        conversation.insert(
            0,
            {"role": "system", "content": normalized_instructions},
        )
    chat_messages[:] = conversation
    return normalized_instructions


def _request_field_is_set(request, field_name: str) -> bool:
    fields_set = getattr(request, "model_fields_set", None)
    if fields_set is not None:
        return field_name in fields_set
    return getattr(request, field_name, None) is not None


def _request_field_or_default(request, field_name: str, default, *, config=None):
    fields_set = getattr(request, "model_fields_set", None)
    if fields_set is None or field_name in fields_set:
        value = getattr(request, field_name, None)
        if value is not None:
            return value
    if default is not None:
        return default
    return getattr(config, field_name, None)


def _reasoning_effort_enabled(effort) -> Tuple[Optional[bool], Optional[str]]:
    if effort is None:
        return None, None
    normalized = str(effort).strip().lower()
    if not normalized:
        return None, None
    return normalized not in _DISABLED_REASONING_EFFORTS, normalized


def _standard_reasoning_control(
    request,
) -> Tuple[Optional[bool], Optional[str], bool]:
    """Normalize OpenAI reasoning fields into a thinking-mode decision."""
    if _request_field_is_set(request, "reasoning"):
        reasoning = getattr(request, "reasoning", None)
        if hasattr(reasoning, "model_dump"):
            reasoning = reasoning.model_dump(exclude_none=True)
        if isinstance(reasoning, dict):
            enabled, effort = _reasoning_effort_enabled(reasoning.get("effort"))
            return (True if enabled is None else enabled), effort, True
        if isinstance(reasoning, bool):
            return reasoning, None, True
        enabled, effort = _reasoning_effort_enabled(reasoning)
        if enabled is not None:
            return enabled, effort, True

    if _request_field_is_set(request, "reasoning_effort"):
        enabled, effort = _reasoning_effort_enabled(
            getattr(request, "reasoning_effort", None)
        )
        if enabled is not None:
            return enabled, effort, True

    return None, None, False


def _as_plain_dict(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    return value


def _extract_response_format_schema(request) -> Optional[Union[str, dict]]:
    response_format = _as_plain_dict(getattr(request, "response_format", None))

    text_config = _as_plain_dict(getattr(request, "text", None))
    if response_format is None and isinstance(text_config, dict):
        response_format = _as_plain_dict(text_config.get("format"))

    if response_format is None:
        return None

    format_type = response_format.get("type")
    if format_type in (None, "text"):
        return None
    if format_type in ("json_object", "object"):
        return {"type": "object"}
    if format_type != "json_schema":
        raise ValueError(f"Unsupported response_format type: {format_type!r}")

    json_schema = _as_plain_dict(response_format.get("json_schema"))
    if json_schema is None:
        # Responses API text.format places schema directly on the format object.
        json_schema = response_format

    schema = json_schema.get("schema") if isinstance(json_schema, dict) else None
    if schema is None:
        raise ValueError("response_format json_schema must include a schema field")
    return schema


def _build_structured_logits_processors(
    request,
    processor,
    logits_processor_factory=build_json_schema_logits_processor,
):
    schema = _extract_response_format_schema(request)
    if schema is None:
        return None

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    return [logits_processor_factory(tokenizer, schema)]


def _build_gen_args(
    request,
    processor=None,
    tenant_id: Optional[str] = None,
    structured_logits_processor_builder=_build_structured_logits_processors,
) -> GenerationArguments:
    """Build generation arguments from a compatible API request."""
    config = getattr(processor, "config", None) if processor is not None else None
    max_tokens = getattr(request, "max_completion_tokens", None)
    if max_tokens is None:
        max_tokens = getattr(request, "max_tokens", None)
    if max_tokens is None:
        max_tokens = getattr(request, "max_output_tokens", None)
    if max_tokens is None:
        max_tokens = get_server_max_tokens()
    logit_bias = getattr(request, "logit_bias", None)
    if logit_bias is not None and isinstance(logit_bias, dict):
        logit_bias = {int(k): v for k, v in logit_bias.items()}
    # Fork: accept Ollama-style `repeat_penalty` as an alias for
    # `repetition_penalty`. OpenWebUI's Advanced Params slider uses the Ollama name
    # on every endpoint, so without this alias the UI knob is silently dropped on
    # OpenAI targets. Extra fields are allowed by FlexibleBaseModel, so the alias
    # arrives as an attribute when set. Upstream reads `repetition_penalty` only.
    repetition_penalty = getattr(request, "repetition_penalty", None) or getattr(
        request, "repeat_penalty", None
    )
    standard_reasoning, reasoning_effort, has_standard_reasoning = (
        _standard_reasoning_control(request)
    )
    server_enable_thinking = get_server_enable_thinking()
    if _request_field_is_set(request, "enable_thinking"):
        enable_thinking = bool(getattr(request, "enable_thinking", False))
        template_reasoning = enable_thinking
    elif has_standard_reasoning:
        enable_thinking = bool(standard_reasoning)
        template_reasoning = enable_thinking
    else:
        enable_thinking = server_enable_thinking
        # Preserve a model template's native default when the server default is
        # off and the request did not express a reasoning preference.
        template_reasoning = True if server_enable_thinking else None
    temperature, top_p, top_k = resolve_sampling_defaults(
        config if config is not None else runtime.model_cache.get("config"),
        temperature=_request_field_or_default(request, "temperature", None),
        top_p=_request_field_or_default(request, "top_p", None),
        top_k=_request_field_or_default(request, "top_k", None),
    )
    image_defaults = runtime.config.image_pixel_limits()
    args = GenerationArguments(
        max_tokens=max_tokens,
        min_pixels=_request_field_or_default(
            request, "min_pixels", image_defaults["min_pixels"]
        ),
        max_pixels=_request_field_or_default(
            request, "max_pixels", image_defaults["max_pixels"]
        ),
        resize_shape=getattr(request, "resize_shape", None),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=getattr(request, "min_p", 0.0),
        top_n_sigma=getattr(request, "top_n_sigma", 0.0),
        p_less=getattr(request, "p_less", False),
        typical_p=getattr(request, "typical_p", 1.0),
        seed=getattr(request, "seed", None),
        logprobs=bool(getattr(request, "logprobs", False)),
        repetition_penalty=repetition_penalty,
        repetition_context_size=_request_field_or_default(
            request,
            "repetition_context_size",
            DEFAULT_REPETITION_CONTEXT_SIZE,
        ),
        presence_penalty=getattr(request, "presence_penalty", None),
        presence_context_size=_request_field_or_default(
            request,
            "presence_context_size",
            DEFAULT_REPETITION_CONTEXT_SIZE,
        ),
        frequency_penalty=getattr(request, "frequency_penalty", None),
        frequency_context_size=_request_field_or_default(
            request,
            "frequency_context_size",
            DEFAULT_REPETITION_CONTEXT_SIZE,
        ),
        max_denoising_steps=_request_field_or_default(
            request, "max_denoising_steps", None
        ),
        block_length=_request_field_or_default(request, "block_length", None),
        num_to_transfer=_request_field_or_default(request, "num_to_transfer", None),
        max_transfer_per_step=_request_field_or_default(
            request, "max_transfer_per_step", None
        ),
        editing_threshold=_request_field_or_default(request, "editing_threshold", None),
        max_post_steps=_request_field_or_default(request, "max_post_steps", None),
        stability_steps=_request_field_or_default(request, "stability_steps", None),
        diffusion_full_canvas=_request_field_or_default(
            request, "diffusion_full_canvas", None
        ),
        diffusion_min_canvas_length=_request_field_or_default(
            request, "diffusion_min_canvas_length", None
        ),
        diffusion_max_canvas_length=_request_field_or_default(
            request, "diffusion_max_canvas_length", None
        ),
        diffusion_sampler=_request_field_or_default(request, "diffusion_sampler", None),
        threshold=_request_field_or_default(request, "threshold", None),
        min_threshold=_request_field_or_default(request, "min_threshold", None),
        logit_bias=logit_bias,
        enable_thinking=enable_thinking,
        reasoning=template_reasoning,
        reasoning_effort=reasoning_effort,
        thinking_budget=_request_field_or_default(
            request, "thinking_budget", get_server_thinking_budget()
        ),
        thinking_start_token=_request_field_or_default(
            request,
            "thinking_start_token",
            get_server_thinking_start_token(),
            config=config,
        ),
        thinking_end_token=_request_field_or_default(
            request,
            "thinking_end_token",
            get_server_thinking_end_token(),
            config=config,
        ),
        tenant_id=tenant_id,
    )
    # Fork: registry-side generation defaults (the opaque `generation_defaults`
    # block, forwarded by mlx-serve as --generation-defaults). Overlay each entry as
    # a default ONLY when the request omits it -> precedence
    # request > yaml > checkpoint > hardcoded. Detectable only for Pydantic requests
    # (model_fields_set); non-Pydantic callers (tests/SimpleNamespace) are left at
    # the base build. max_tokens/max_output_tokens are aliases, so a request setting
    # either counts as explicit. Upstream has no equivalent.
    defaults = get_server_generation_defaults()
    fields_set = getattr(request, "model_fields_set", None)
    if defaults and fields_set is not None:
        for key, value in defaults.items():
            explicit = key in fields_set or (
                key == "max_tokens" and "max_output_tokens" in fields_set
            )
            if not explicit:
                setattr(args, key, value)
    if processor is not None:
        args.logits_processors = structured_logits_processor_builder(request, processor)
    # Fork: log the RESOLVED sampling so runtime pass-through is observable (which
    # registry generation_defaults / request overrides actually took effect).
    logger.info(
        "resolved sampling: temperature=%s top_p=%s top_k=%s min_p=%s presence_penalty=%s "
        "max_tokens=%s thinking_budget=%s enable_thinking=%s",
        args.temperature,
        args.top_p,
        args.top_k,
        args.min_p,
        args.presence_penalty,
        args.max_tokens,
        args.thinking_budget,
        args.enable_thinking,
    )
    return args
