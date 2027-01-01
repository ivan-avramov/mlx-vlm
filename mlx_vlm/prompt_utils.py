import json
import logging  # Fork: warning in _encode_retrying_on_borrow_error

# Fork: `threading` and `dataclass` (and Optional/Tuple) are imported for the
# fork-only registries below — CACHE_ALIGNMENT_KWARGS, THINKING_FORMATS and
# USER_TURN_OPEN_MARKERS. Upstream's import list has neither.
import threading
import time  # Fork: backoff in _encode_retrying_on_borrow_error
import warnings
import weakref  # Fork: weak-keyed _TOKEN_ENCODE_CACHE
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import (  # Fork: Optional/Tuple are for the registries below
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

logger = logging.getLogger(__name__)  # Fork: warning in the borrow-error retry

# ---------------------------------------------------------------------------
# Chat-template kwargs for prefix-cache-friendly multi-turn rendering.
#
# Some chat templates render the LATEST assistant turn differently from
# PRIOR assistant turns in the conversation history. For example, the
# unsloth-modified Qwen 3.6 template injects an empty `<think>\n\n</think>\n\n`
# block in the latest-assistant header but renders prior assistant turns as
# bare `<|im_start|>assistant\n{content}` — i.e. without the think wrapper.
#
# That asymmetry breaks prefix-cache reuse: turn N's CACHED tokens (which
# contain the think wrapper because it was in the prefill prompt) won't
# match turn N+1's RENDERED tokens (which omit the wrapper for the now-
# "prior" assistant turn). Hybrid models (DeltaNet, Mamba, etc.) — whose
# non-trimmable recurrent state can't be safely rewound across the divergence
# point without a snapshot — fall back to full re-prefill on every multi-turn
# request, costing ~10x in prefill time.
#
# Templates that are aware of this issue expose escape-hatch kwargs that
# force symmetric rendering across turns. This registry is the canonical
# list of such kwargs; the server merges them into apply_chat_template
# calls when a per-chat PromptCacheState is active.
#
# Invariant: every kwarg here has been verified to be a TRUE NO-OP on
# templates that don't reference it. Jinja's `{% if X is defined %}` guard
# is what makes that work — passing an undefined kwarg silently does
# nothing. Verification was done empirically by rendering identical
# multi-turn conversations with and without each kwarg on canonical
# templates (Qwen3-Next, Qwen3-32B): tokens were byte-identical.
#
# Adding a new entry:
#   1. Discover a chat template that breaks cache reuse via a new
#      asymmetric pattern.
#   2. Confirm the template exposes a kwarg that toggles symmetric
#      rendering (search the template source for `is defined` patterns).
#   3. Verify the new kwarg is a no-op on the official templates we care
#      about by tokenizing a multi-turn conversation with and without it
#      and checking the token sequences are identical.
#   4. Add the entry below with a comment naming the template family it
#      addresses.
# ---------------------------------------------------------------------------
CACHE_ALIGNMENT_KWARGS: Dict[str, Any] = {
    # Unsloth Qwen 3.x ports (e.g. `unsloth/Qwen3.6-27B-UD-MLX-6bit`):
    # latest-assistant header injects `<think>\n\n</think>\n\n` while prior
    # assistants render bare. `preserve_thinking=True` forces the same
    # wrapper on prior assistants. No-op on official Qwen templates
    # (Qwen3-Next, Qwen3-32B, Qwen3-30B-A3B-2507, Qwen3-235B-A22B-2507) —
    # they don't reference the kwarg.
    "preserve_thinking": True,
}


def get_cache_alignment_kwargs() -> Dict[str, Any]:
    """Return chat-template kwargs known to enable cache-friendly rendering.

    Callers pass these to `apply_chat_template` whenever a per-chat
    PromptCacheState is active. See CACHE_ALIGNMENT_KWARGS for the
    invariant and entry-addition criteria.
    """
    return dict(CACHE_ALIGNMENT_KWARGS)


# ---------------------------------------------------------------------------
# Thinking-format registry.
#
# Different model families wrap their reasoning blocks in different tag
# pairs. The streaming SSE state machine (`server.py:chat_completions_endpoint`)
# uses these tags to split outgoing tokens between `delta.reasoning`
# (thinking content) and `delta.content` (visible output). The same tags
# also drive `_compute_thinking_budget`, `_count_thinking_tag_tokens`,
# `_split_thinking`, and `_has_prefilled_opener`.
#
# Centralizing the tags here avoids the drift bug we hit before (multiple
# call sites hardcoding their own subsets — e.g. `_detect_thinking_format`
# recognized Gemma's `<|think|>` opener but `_split_thinking` and the
# streaming state machine looked only for `<think>`/`</think>` and
# `<|channel>thought`/`<channel|>`, so Gemma's reasoning block leaked
# into `delta.content` and the leading content token was eaten at the
# `</think>` boundary).
#
# Adding a new format:
#   1. Inspect the model's chat template + a sample completion to identify
#      the opener and closer literals.
#   2. List any prefixes the streaming state machine should buffer
#      mid-token to avoid leaking partial-tag bytes into delta.content
#      (typically the `<` or `<|` prefix of each tag).
#   3. Estimate `tag_token_count` — the per-turn token cost of the
#      opener+closer pair, used to debit `completion_tokens`. For most
#      formats this is 2 (one token each); gpt-oss splits the channel
#      marker, hence its higher count.
#   4. Add an entry to THINKING_FORMATS, ordered most-specific first.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThinkingFormat:
    """Tag literals for one model family's reasoning-block wrapper.

    All consumers (detection, streaming state machine, splitter, budget
    enforcer, prefilled-opener guard) read the same tag tuples here so
    they can't drift out of sync.
    """

    name: str
    openers: Tuple[str, ...]
    closers: Tuple[str, ...]
    # Substrings to suppress mid-token in the streaming state machine.
    # Without this, a single token like `</think>` (or its byte-prefix
    # split across two tokens) leaks into delta.content while the state
    # machine is still deciding whether it's a tag. Each entry should
    # be the longest unambiguous prefix of an opener or closer.
    partial_buffers: Tuple[str, ...]
    # Estimated token count consumed by one opener+closer pair on this
    # family's tokenizer. Used to subtract from `completion_tokens` so
    # the count reflects user-visible content only.
    tag_token_count: int


THINKING_FORMATS: Tuple[ThinkingFormat, ...] = (
    # Gemma 4: the chat template injects `<|think|>` at the system
    # block when enable_thinking=True (a global "thinking on" marker,
    # not a per-turn delimiter). The model's actual per-turn thinking
    # content is bracketed by `<|channel>thought ... <channel|>` —
    # same syntax as gpt-oss. Empirically the model also emits a bare
    # `</think>` as a closer in some samples, so both closer literals
    # are listed. The streaming state machine matches ANY listed opener
    # to enter thinking and ANY listed closer to exit.
    ThinkingFormat(
        name="gemma",
        openers=("<|think|>", "<|channel>thought"),
        closers=("</think>", "<channel|>"),
        partial_buffers=("<|think", "<|channel", "</think", "<channel"),
        tag_token_count=2,
    ),
    # Qwen 3.x family + most generic `<think>...</think>` thinkers.
    # Distinct opener from Gemma; the registry's first-match-wins
    # ordering puts Gemma above Qwen so prompts containing both
    # literals resolve to the more specific one.
    ThinkingFormat(
        name="qwen",
        openers=("<think>",),
        closers=("</think>",),
        partial_buffers=("<think", "</think"),
        tag_token_count=2,
    ),
    # gpt-oss / OpenAI-style channeled thought. Distinct from Gemma
    # in detection only (it doesn't use the `<|think|>` global marker).
    # Tag literals overlap with Gemma's per-turn syntax — both are
    # listed so the streaming state machine works either way once the
    # family is identified.
    ThinkingFormat(
        name="gpt-oss",
        openers=("<|channel>thought",),
        closers=("<channel|>",),
        partial_buffers=("<|channel>", "<channel"),
        tag_token_count=4,
    ),
)


USER_TURN_OPEN_MARKERS: Tuple[str, ...] = (
    # Gemma 4 — uses `<|turn>user\n` (no `<` because the family's chat
    # template renders the role inside the bespoke turn delimiter).
    "<|turn>user\n",
    # Gemma 3 — uses the older `<start_of_turn>user\n` form.
    "<start_of_turn>user\n",
    # Qwen 2.x / 3.x and most ChatML-style templates.
    "<|im_start|>user\n",
    # gpt-oss / OpenAI-style channeled chat template.
    "<|start|>user<|message|>",
    # Llama 3.x family.
    "<|start_header_id|>user<|end_header_id|>\n",
    # Phi / DeepSeek-Chat-style.
    "<|user|>\n",
)
"""Per-template literals that mark the start of a user turn in the
rendered prompt. Used by the asymmetric-cache anchoring path to find
the position BEFORE the latest user message — the cache is anchored
there so subsequent re-renders of that user message (e.g. OpenWebUI
wrapping the latest user query with a RAG `<context>` block once a
search-style tool returns citation-worthy content) don't trigger a
backward trim of the cache.

Ordered first-match-wins: callers should iterate and use the LAST
position of any marker in the rendered prompt. Each entry is a
distinct literal — there's no overlap between families' user-turn
delimiters.
"""


# Keyed by the tokenizer OBJECT, weakly, not by `id(tokenizer)`.
#
# An earlier version used `(id(tokenizer), text)`. That is unsafe on a server
# that swaps models on demand -- and mlx-serve does, evicting on an inactivity
# timeout -- because CPython recycles the address of a collected object almost
# immediately, so a surviving entry would hand the NEXT model's requests the
# PREVIOUS model's token ids. The failure is silent and worse than the crash
# this cache exists to prevent: ThinkingBudgetCriteria would force a wrong
# closing token and the budget clip would corrupt output rather than raise.
#
# A weak key both fixes that (an entry cannot outlive the tokenizer it
# describes) and bounds the cache across reloads. Verified safe for the key
# type before adopting it: neither transformers' `TokenizersBackend` nor a
# concrete `Qwen2Tokenizer` defines `__eq__` or `__hash__`, so both inherit
# `object`'s identity semantics -- there is no `__eq__`-without-`__hash__`
# trap, and two separately-loaded tokenizers with identical vocabularies stay
# distinct keys instead of colliding.
_TOKEN_ENCODE_CACHE: "weakref.WeakKeyDictionary[Any, Dict[str, List[int]]]" = (
    weakref.WeakKeyDictionary()
)
_TOKEN_ENCODE_CACHE_LOCK = threading.Lock()


def cached_special_token_encode(tokenizer, text: str) -> List[int]:
    """Thread-safe, cached ``tokenizer.encode(text, add_special_tokens=False)``.

    HF's fast (Rust-backed) tokenizer mutates internal truncation/padding
    state on every ``.encode()`` call, which is not safe under concurrent
    calls from multiple request threads: continuous batching shares ONE
    tokenizer instance across all in-flight requests, so two requests
    calling this at the same moment can panic with "Already borrowed"
    (a Rust RefCell double-borrow) -- and since the tokenizer is shared,
    that panic can corrupt state for whatever OTHER request happens to be
    running at the same moment, not just the one that triggered it.

    Callers here only ever pass a small, fixed set of format/default token
    strings (opener/closer literals from THINKING_FORMATS, or a request's
    explicit thinking-token override) -- never arbitrary per-request user
    text -- so the encoded result is deterministic for a given
    (tokenizer, text) pair and safe to compute once and reuse.

    The cache alone does not close the race, which is why the retry below
    exists. ``_TOKEN_ENCODE_CACHE_LOCK`` only serialises *this* helper's
    callers against each other; the borrow that actually collides is held by
    whatever else is inside the Rust tokenizer at that moment -- typically a
    processor's long padded/truncated encode during ``prepare_inputs``, which
    releases the GIL while holding a shared borrow. So the first (cold-miss)
    encode per (tokenizer, text) can still fail even with the cache in place.
    Retrying is safe because the ``borrow_mut()`` fails *before* mutating
    anything, so the failed encode had no effect, and the holder's borrow is
    released as soon as its Rust call returns.

    A tokenizer that cannot be a weak key (unhashable, or ``__slots__`` without
    ``__weakref__``) is simply not cached. Correctness must not depend on the
    key being cacheable: such a caller still gets the right ids, via the retry,
    and is never served another object's entry.
    """
    try:
        per_tokenizer = _TOKEN_ENCODE_CACHE.get(tokenizer)
    except TypeError:
        return _encode_retrying_on_borrow_error(tokenizer, text)
    if per_tokenizer is not None:
        cached = per_tokenizer.get(text)
        if cached is not None:
            return cached
    with _TOKEN_ENCODE_CACHE_LOCK:
        per_tokenizer = _TOKEN_ENCODE_CACHE.get(tokenizer)
        if per_tokenizer is None:
            per_tokenizer = {}
            _TOKEN_ENCODE_CACHE[tokenizer] = per_tokenizer
        cached = per_tokenizer.get(text)
        if cached is not None:
            return cached
        result = _encode_retrying_on_borrow_error(tokenizer, text)
        per_tokenizer[text] = result
        return result


def prewarm_special_token_encodes(tokenizer) -> None:
    """Populate the encode cache for every known thinking delimiter.

    ``cached_special_token_encode`` removes the *steady-state* race but not the
    first, cold-miss encode per (tokenizer, text) -- and that one still runs on
    a request thread, so it can still collide with a concurrent processor
    encode. Under sustained concurrent tokenization the retry cannot find a
    free window at all, which a real-tokenizer test in
    ``tests/test_tokenizer_concurrency.py`` demonstrates.

    Calling this once at model-load time, while the tokenizer is provably
    single-threaded, moves every cold miss for the standard delimiters off the
    request path entirely. A request that overrides the thinking tokens with a
    string not listed here still takes one cold miss, which is what the retry
    covers.

    Best-effort by design: a tokenizer that cannot encode one of these
    literals must not make model loading fail.
    """
    # Mirrors generate/dispatch.py's DEFAULT_THINKING_{START,END}_TOKEN, which
    # cannot be imported here -- dispatch.py imports this module.
    texts = {"<think>", "</think>", "\n"}
    for fmt in THINKING_FORMATS:
        texts.update(fmt.openers)
        texts.update(fmt.closers)
    for text in texts:
        try:
            cached_special_token_encode(tokenizer, text)
        except Exception:  # noqa: BLE001 - warming is advisory, never fatal
            continue


def _encode_retrying_on_borrow_error(
    tokenizer, text: str, attempts: int = 8, backoff: float = 0.005
) -> List[int]:
    """``tokenizer.encode`` retried past a transient Rust borrow collision.

    Only ``RuntimeError`` whose message is pyo3's borrow-failure text is
    retried; anything else propagates untouched, and so does the borrow error
    itself once ``attempts`` are exhausted -- a permanent failure must not be
    silently swallowed into a wrong token id.
    """
    for attempt in range(attempts):
        try:
            return tokenizer.encode(text, add_special_tokens=False)
        except RuntimeError as exc:
            if "borrowed" not in str(exc).lower() or attempt == attempts - 1:
                raise
            # Fork: each retry is logged (operator, 2026-10-23); the prompt is
            # user data and stays out of the record.
            logger.warning(
                "Tokenizer borrow collision, retrying: attempt %d of %d on %s",
                attempt + 1,
                attempts,
                type(tokenizer).__name__,
            )
            time.sleep(backoff * (attempt + 1))
    raise AssertionError("unreachable")  # pragma: no cover


def detect_thinking_format(text: str) -> Optional[ThinkingFormat]:
    """Match a chat-template prompt or model output against the registry.

    Returns the first format whose opener literal appears in `text`, or
    None if no known thinking format is detected. First-match-wins
    ordering is determined by the THINKING_FORMATS tuple — most-specific
    formats appear first.

    Used both at request time (against the rendered prompt) and at
    output time (against accumulated generation, e.g. by `_split_thinking`
    when the format wasn't already known).
    """
    for fmt in THINKING_FORMATS:
        for opener in fmt.openers:
            if opener in text:
                return fmt
    return None


def prompt_is_inside_thinking(text: str) -> bool:
    """True if a rendered prompt ends inside an unclosed thinking block,
    per ANY registered ThinkingFormat.

    Locate the latest opener and latest closer across all families; the
    prompt is inside-thinking iff an opener exists and no closer follows
    it. Captures both tail-prefilled openers (unsloth Qwen ``<think>\\n``)
    and global openers (Gemma 4 ``<|think|>`` in the system block when
    enable_thinking=True).

    This is the canonical detector the thinking-budget enforcer and the
    streaming SSE state machine must share so they cannot drift (see the
    ThinkingFormat docstring). The budget path previously scanned only for
    the hardcoded ``<think>``, which silently disabled the budget for
    families that open with anything else (Gemma's ``<|think|>``).
    """
    last_opener = max(
        (text.rfind(op) for fmt in THINKING_FORMATS for op in fmt.openers),
        default=-1,
    )
    if last_opener < 0:
        return False
    last_closer = max(
        (text.rfind(cl) for fmt in THINKING_FORMATS for cl in fmt.closers),
        default=-1,
    )
    return last_closer < last_opener


class MessageFormat(Enum):
    """Enum for different message format types."""

    LIST_WITH_IMAGE = "list_with_image"
    LIST_WITH_IMAGE_FIRST = "list_with_image_first"
    LIST_WITH_IMAGE_URL_FIRST = "list_with_image_url_first"
    LIST_WITH_IMAGE_TYPE = "list_with_image_type"
    LIST_WITH_IMAGE_TYPE_TEXT = "list_with_image_type_text"
    LIST_WITH_IMAGE_TYPE_TEXT_IMAGE_LAST = "list_with_image_type_text_image_last"
    IMAGE_TOKEN = "image_token"
    IMAGE_TOKEN_PIPE = "image_token_pipe"
    IMAGE_PATCH_TOKEN = "image_patch_token"
    START_IMAGE_TOKEN = "start_image_token"
    IMAGE_TOKEN_SPACE = "image_token_space"
    IMAGE_TOKEN_NEWLINE = "image_token_newline"
    IMAGE_TOKEN_NEWLINE_INLINE = "image_token_newline_inline"
    SINGLE_IMAGE_TOKEN = "single_image_token"
    IMAGE_TOKEN_WRAPPED = "image_token_wrapped"
    NUMBERED_IMAGE_TOKENS = "numbered_image_tokens"
    PROMPT_ONLY = "prompt_only"
    TEXT_ONLY = "text_only"
    PROMPT_WITH_IMAGE_TOKEN = "prompt_with_image_token"
    PROMPT_WITH_START_IMAGE_TOKEN = "prompt_with_start_image_token"
    VIDEO_WITH_TEXT = "video_with_text"


# Model configuration mapping
MODEL_CONFIG = {
    # List with image format models
    "jina_vlm": MessageFormat.IMAGE_TOKEN_PIPE,
    "jvlm": MessageFormat.IMAGE_TOKEN_PIPE,
    "idefics2": MessageFormat.LIST_WITH_IMAGE,
    "idefics3": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "granite_docling": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "lfm2-vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "lfm2_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "lfm3_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "lfm3_audio": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "lfm3_omni": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "lfm3": MessageFormat.TEXT_ONLY,
    "aya_vision": MessageFormat.LIST_WITH_IMAGE,
    "cohere2_vision": MessageFormat.LIST_WITH_IMAGE,
    "cohere_compass": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "paddleocr_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen2_vl": MessageFormat.LIST_WITH_IMAGE,
    "qwen2_5_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "mimo_v2": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "zaya1_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen3_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen3_vl_moe": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "mage_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "llava_onevision2": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen3_5": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "sensenova_loop": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "prism_hadamard_qwen35": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen3_5_moe": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen4_exp": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen4": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen4_moe": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "qwen3_omni_moe": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "minicpmo": MessageFormat.IMAGE_TOKEN,
    "minicpmv4_6": MessageFormat.IMAGE_TOKEN_WRAPPED,
    "minicpmv4_7": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "minicpm_ocr": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "mistral3": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "mistral5": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "mistral_large4": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "glm4v": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "glm4v_moe": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "glm5_next": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "glm_ocr": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "dots_ocr": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "oxr": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "ernie4_5_moe_vl": MessageFormat.LIST_WITH_IMAGE_URL_FIRST,
    "internvl_chat": MessageFormat.LIST_WITH_IMAGE_TYPE,
    "internvl": MessageFormat.LIST_WITH_IMAGE_TYPE,
    "llmjpvl": MessageFormat.IMAGE_TOKEN,
    "nemotron_h_nano_omni": MessageFormat.LIST_WITH_IMAGE_TYPE,
    "nemotron_h_omni": MessageFormat.LIST_WITH_IMAGE_TYPE,
    "nemotronh_nano_omni_reasoning_v3": MessageFormat.LIST_WITH_IMAGE_TYPE,
    "kimi_vl": MessageFormat.LIST_WITH_IMAGE,
    "kimi_k25": MessageFormat.LIST_WITH_IMAGE,
    "kimi_k3": MessageFormat.LIST_WITH_IMAGE,
    "locateanything": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "gemma3": MessageFormat.START_IMAGE_TOKEN,
    "gemma3n": MessageFormat.LIST_WITH_IMAGE_TYPE_TEXT,
    "gemma4": MessageFormat.LIST_WITH_IMAGE_TYPE_TEXT,
    "gemma4_unified": MessageFormat.LIST_WITH_IMAGE_TYPE_TEXT,
    "diffusion_gemma": MessageFormat.LIST_WITH_IMAGE_TYPE_TEXT,
    "llama4": MessageFormat.LIST_WITH_IMAGE,
    "smolvlm": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "llava": MessageFormat.LIST_WITH_IMAGE,
    "llava_next": MessageFormat.LIST_WITH_IMAGE,
    "llava_onevision": MessageFormat.LIST_WITH_IMAGE,
    "granite_vision": MessageFormat.LIST_WITH_IMAGE,
    "granite4_vision": MessageFormat.LIST_WITH_IMAGE,
    "mllama": MessageFormat.LIST_WITH_IMAGE,
    "pixtral": MessageFormat.LIST_WITH_IMAGE_TYPE_TEXT,
    "molmo2": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "molmo3": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "molmo_point": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "step3p7": MessageFormat.IMAGE_PATCH_TOKEN,
    "minimax_m3_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "muse_glimmer": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "muse_spark": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "muse_spark_open": MessageFormat.LIST_WITH_IMAGE_FIRST,
    # Token-based models
    "llava-qwen2": MessageFormat.IMAGE_TOKEN_NEWLINE,
    "llava_qwen2": MessageFormat.IMAGE_TOKEN_NEWLINE,  # fastvlm
    "bunny-llama": MessageFormat.IMAGE_TOKEN_NEWLINE,
    "phi3_v": MessageFormat.NUMBERED_IMAGE_TOKENS,
    "phi4mm": MessageFormat.NUMBERED_IMAGE_TOKENS,
    "multi_modality": MessageFormat.IMAGE_TOKEN,
    "deepseek_vl_v2": MessageFormat.IMAGE_TOKEN_NEWLINE,
    "deepseekocr_2": MessageFormat.IMAGE_TOKEN_NEWLINE,
    "deepseekocr": MessageFormat.IMAGE_TOKEN_NEWLINE_INLINE,
    "unlimited_svg": MessageFormat.IMAGE_TOKEN_SPACE,
    "unlimited-ocr": MessageFormat.SINGLE_IMAGE_TOKEN,
    "phi4-siglip": MessageFormat.IMAGE_TOKEN_NEWLINE,
    "hunyuan_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "youtu_vl": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "inkling": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "inkling_mm_model": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "inkling2": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "inkling2_loop": MessageFormat.LIST_WITH_IMAGE_FIRST,
    # Prompt-only models
    "florence2": MessageFormat.PROMPT_ONLY,
    "plamo2vl": MessageFormat.PROMPT_ONLY,
    "molmo": MessageFormat.TEXT_ONLY,
    "moondream2": MessageFormat.PROMPT_ONLY,
    "moondream3": MessageFormat.PROMPT_ONLY,
    "falcon_ocr": MessageFormat.PROMPT_ONLY,
    "paligemma": MessageFormat.PROMPT_WITH_IMAGE_TOKEN,
    "laguna": MessageFormat.TEXT_ONLY,
    "nemotron_labs_diffusion": MessageFormat.TEXT_ONLY,
    "deepseek_v4": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "deepseek_v41": MessageFormat.LIST_WITH_IMAGE_FIRST,
    "ernie5_5_moe": MessageFormat.TEXT_ONLY,
    "hrm_text": MessageFormat.TEXT_ONLY,
    "minimax_m3": MessageFormat.TEXT_ONLY,
    "qwen3_5_text": MessageFormat.TEXT_ONLY,
    "qwen4_text": MessageFormat.TEXT_ONLY,
    "qwen4_moe_text": MessageFormat.TEXT_ONLY,
    "limite": MessageFormat.TEXT_ONLY,
}

# Models that don't support multi-image
SINGLE_IMAGE_ONLY_MODELS = {
    "llava_next",
    "llava-qwen2",
    "bunny-llama",
    "paligemma",
    "multi_modality",
    "mllama",
    "falcon_ocr",
}


def extract_text_from_content(content: Any, *, strip: bool = True) -> str:
    """
    Extract text from multimodal content.

    When using OpenAI-compatible multimodal API, content can be a list like:
    [
        {"type": "text", "text": "Describe this image"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    ]

    This function extracts only the text parts, preventing base64 image data
    from being tokenized as text (which would cause token explosion).

    Args:
        content: Either a string or a list of content items
        strip: Trim surrounding whitespace from joined text parts.

    Returns:
        A string containing only the text content
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict):
                item_type = item.get("type", "")
                # Extract text from text-type items
                if item_type in ("text", "input_text", "output_text"):
                    text = item.get("text", "") or item.get("content", "")
                    if text:
                        text_parts.append(text)
                # Skip image_url, input_image, input_audio - these are handled separately
        text = " ".join(text_parts)
        return text.strip() if strip else text

    # Fallback: convert to string (shouldn't happen in normal usage)
    return str(content) if content else ""


_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")


def _get_role_content(item: Any) -> Union[tuple[str, Any], None]:
    """Return (role, content) for a message-like item (dict or object with .role/.content), else None."""
    if isinstance(item, dict):
        return item.get("role", "user"), item.get("content")
    if hasattr(item, "role") and hasattr(item, "content"):
        return getattr(item, "role", "user"), getattr(item, "content", "")
    return None


_VIDEO_PARTS = ("video", "video_url", "input_video")
_AUDIO_PARTS = ("audio", "input_audio", "audio_url")


# Fork: the formats apply_chat_template returns the last message of.
_LAST_MESSAGE_ONLY = ("paligemma", "florence2", "falcon_ocr")


# Fork: upstream's test for a message that goes to the template as it is,
# except that a user turn with empty tool fields is a user turn like any other.
def _is_tool_message(message: Any, role: str) -> bool:
    if not isinstance(message, dict):
        return False
    if role == "user":
        return bool(message.get("tool_calls")) or (
            message.get("tool_call_id") is not None
        )
    return "tool_calls" in message or "tool_call_id" in message or role == "tool"


# Fork: whether a format adds a placeholder for one image, sound or clip to a
# turn of this role. Read off the format itself, so it holds for every one.
def _format_places(model_type: str, role: str, kind: str) -> bool:
    media = {
        "image": {"num_images": 1},
        "sound": {"num_audios": 1},
        "video": {"video": ["clip"]},
    }[kind]

    def parts(message):
        content = message.get("content") if isinstance(message, dict) else message
        if not isinstance(content, list):
            return [("text", content)]
        return [
            (part.get("type"), part.get("text") if part.get("type") == "text" else "")
            for part in content
        ]

    try:
        return parts(get_message_json(model_type, "x", role, **media)) != parts(
            get_message_json(model_type, "x", role)
        )
    except Exception:  # a warning must not fail a render
        return True


# Fork: media given beside the messages needs a turn that shows it. Nearly
# every format adds a placeholder on a user turn only, so a prompt without one
# loses the media, and upstream says nothing. ``role`` is the role of the turn
# that took it; None: no turn did, or one the prompt does not show it on (a
# tool message, or not the last message of a format that renders only that).
def _warn_media_without_placeholder(
    model_type: str, role: Optional[str], images: int, audios: int, videos: int
) -> None:
    left = [
        f"{count} {kind}(s)"
        for count, kind in ((images, "image"), (audios, "sound"), (videos, "video"))
        if count
        # A format that marks no such media leaves it to its processor.
        and _format_places(model_type, "user", kind)
        and not (role is not None and _format_places(model_type, role, kind))
    ]
    if left:
        logger.warning(
            "The prompt has no placeholder for the %s given beside the "
            "messages: no turn of it can carry them.",
            ", ".join(left),
        )


def _content_media_count(content: Any, media_types: tuple[str, ...]) -> int:
    if not isinstance(content, list):
        return 0
    return sum(
        1
        for item in content
        if isinstance(item, dict) and item.get("type") in media_types
    )


def normalize_image_content(content: Any) -> Union[str, List[Dict[str, Any]]]:
    """Keep ordered text/media parts, with media payloads carried separately."""
    if not isinstance(content, list):
        return extract_text_from_content(content)
    parts = []
    for item in content:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind in ("image", "image_url", "input_image"):
            parts.append({"type": "image"})
        elif kind in ("text", "input_text", "output_text"):
            text = item.get("text") or item.get("content", "")
            if text:
                parts.append({"type": "text", "text": text})
        elif kind in _VIDEO_PARTS:
            video = item.get("video") or item.get("video_url")
            if video.get("url") if isinstance(video, dict) else video:
                parts.append({"type": "video"})
        elif kind in _AUDIO_PARTS:
            parts.append({"type": "audio"})
    if any(part["type"] != "text" for part in parts):
        return parts
    return " ".join(part["text"] for part in parts).strip()


def _dots_ocr_role_text(model_type: str, role: str, content: Any) -> Union[str, None]:
    # The dots.ocr template concatenates these roles directly into the prompt.
    if model_type.lower() == "dots_ocr" and role in ("system", "assistant"):
        return extract_text_from_content(content, strip=False)
    return None


def _normalize_tool_message(message: Dict[str, Any]) -> Dict[str, Any]:
    """Copy a tool message and normalize fields consumed by chat templates."""
    normalized = dict(message)
    tool_calls = normalized.get("tool_calls")
    if (
        normalized.get("role") == "assistant"
        and tool_calls
        and normalized.get("content") is None
    ):
        normalized["content"] = ""

    if tool_calls is None:
        return normalized

    normalized_calls = []
    for tool_call in tool_calls:
        tool_call = dict(tool_call) if isinstance(tool_call, dict) else tool_call
        if isinstance(tool_call, dict) and "function" in tool_call:
            function = dict(tool_call["function"])
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments)
                except (json.JSONDecodeError, TypeError):
                    function["arguments"] = {}
            tool_call["function"] = function
        normalized_calls.append(tool_call)

    normalized["tool_calls"] = normalized_calls
    return normalized


def _format_tool_message(message: Dict[str, Any], model_type: str) -> Dict[str, Any]:
    normalized = _normalize_tool_message(message)
    text = _dots_ocr_role_text(
        model_type, normalized.get("role", "user"), normalized.get("content")
    )
    if text is not None:
        normalized["content"] = text
    return normalized


class MessageBuilder:
    """Builder for creating messages in various formats."""

    @staticmethod
    def text_message(text: str) -> Dict[str, str]:
        """Create a simple text message."""
        return {"type": "text", "text": text, "content": text}

    @staticmethod
    def content_message(content: str) -> Dict[str, str]:
        """Create a content-type text message."""
        return {"type": "text", "text": content, "content": content}

    @staticmethod
    def image_message() -> Dict[str, str]:
        """Create an image message."""
        return {"type": "image"}

    @staticmethod
    def image_url_message() -> Dict[str, str]:
        """Create an image_url message (for models like ERNIE that expect this format)."""
        return {"type": "image_url"}

    @staticmethod
    def audio_message() -> Dict[str, str]:
        """Create an audio message."""
        return {"type": "audio"}

    @staticmethod
    def video_message(
        video_path: str, max_pixels: int = 224 * 224, fps: int = 1
    ) -> Dict[str, Any]:
        """Create a video message."""
        return {
            "type": "video",
            "video": video_path,
            "max_pixels": max_pixels,
            "fps": fps,
        }


class MessageFormatter:
    """Handles formatting messages for different model types."""

    def __init__(self, model_name: str):
        self.model_name = model_name.lower()
        self.format_type = MODEL_CONFIG.get(self.model_name)
        # Fork: upstream raises for a model_name absent from MODEL_CONFIG. Pure
        # text models (Qwen 2.5, gemma3_text) load via the mlx_lm fallback and are
        # not in that map, so they must degrade to plain text formatting rather
        # than fail. See tests/test_prompt_utils.py
        # ::TestMessageFormatterTextOnlyFallback.
        if not self.format_type:
            self.format_type = None

    def format_message(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        role: str = "user",
        skip_image_token: bool = False,
        skip_audio_token: bool = False,
        num_images: int = 1,
        num_audios: int = 1,
        **kwargs,
    ) -> Union[str, Dict[str, Any]]:
        """Format a message based on the model type."""

        text = _dots_ocr_role_text(self.model_name, role, prompt)
        if text is not None:
            return {"role": role, "content": text}

        if isinstance(prompt, list):
            explicit_images = _content_media_count(
                prompt, ("image", "image_url", "input_image")
            )
            if not explicit_images:
                prompt = extract_text_from_content(prompt)
            elif role == "user" and not skip_image_token:
                num_images = max(num_images, explicit_images)

        # Check multi-image support
        if num_images > 1 and self.model_name in SINGLE_IMAGE_ONLY_MODELS:
            raise ValueError(
                f"Model {self.model_name} does not support multi-image chat. "
                f"Please only use 1 image."
            )

        # Handle video format for specific models
        if self.model_name in [
            "molmo3",
            "qwen2_vl",
            "qwen2_5_vl",
            "mimo_v2",
            "qwen3_vl",
            "mage_vl",
            "llava_onevision2",
            "qwen3_vl_moe",
            "qwen3_5",
            "prism_hadamard_qwen35",
            "qwen3_5_moe",
            "qwen4_exp",
            "qwen4",
            "qwen4_moe",
            "qwen3_omni_moe",
            "gemma4",
            "gemma4_unified",
            "diffusion_gemma",
            "minicpmv4_6",
            "minicpmv4_7",
            "minimax_m3_vl",
            "muse_glimmer",
            "muse_spark",
            "muse_spark_open",
            "llava_onevision",
            "glm5_next",
            "nemotron_h_omni",
            "nemotron_h_nano_omni",
            "nemotronh_nano_omni_reasoning_v3",
            "lfm3_vl",
            "lfm3_omni",
        ] and kwargs.get("video"):
            return self._format_video_message(
                prompt,
                role,
                skip_image_token,
                skip_audio_token,
                num_images,
                num_audios,
                **kwargs,
            )

        # Route to appropriate formatter
        formatter_map = {
            MessageFormat.LIST_WITH_IMAGE: self._format_list_with_image,
            MessageFormat.LIST_WITH_IMAGE_FIRST: partial(
                self._format_list_with_image, image_first=True
            ),
            MessageFormat.LIST_WITH_IMAGE_URL_FIRST: partial(
                self._format_list_with_image, image_first=True, use_image_url=True
            ),
            MessageFormat.LIST_WITH_IMAGE_TYPE: self._format_list_with_image_type,
            MessageFormat.LIST_WITH_IMAGE_TYPE_TEXT: partial(
                self._format_list_with_image_type, message_type="text"
            ),
            MessageFormat.LIST_WITH_IMAGE_TYPE_TEXT_IMAGE_LAST: partial(
                self._format_list_with_image_type,
                message_type="text",
                image_first=False,
            ),
            MessageFormat.IMAGE_TOKEN: partial(
                self._format_with_token, token="<image>"
            ),
            MessageFormat.IMAGE_TOKEN_PIPE: partial(
                self._format_with_token, token="<|image|>"
            ),
            MessageFormat.IMAGE_PATCH_TOKEN: partial(
                self._format_with_token, token="<im_patch>"
            ),
            MessageFormat.START_IMAGE_TOKEN: partial(
                self._format_with_token, token="<start_of_image>", image_first=False
            ),
            MessageFormat.IMAGE_TOKEN_SPACE: partial(
                self._format_with_token, token="<image> ", preserve_inline_images=True
            ),
            MessageFormat.IMAGE_TOKEN_NEWLINE: partial(
                self._format_with_token, token="<image>\n"
            ),
            MessageFormat.IMAGE_TOKEN_NEWLINE_INLINE: partial(
                self._format_with_token, token="<image>\n", preserve_inline_images=True
            ),
            MessageFormat.SINGLE_IMAGE_TOKEN: partial(
                self._format_with_token, token="<image>", repeat_image_token=False
            ),
            MessageFormat.IMAGE_TOKEN_WRAPPED: partial(
                self._format_with_token, token="(<image>./</image>)\n"
            ),
            MessageFormat.NUMBERED_IMAGE_TOKENS: self._format_numbered_tokens,
            MessageFormat.PROMPT_ONLY: lambda *args, **kw: extract_text_from_content(
                prompt
            ),
            MessageFormat.TEXT_ONLY: self._format_text_only,
            MessageFormat.PROMPT_WITH_IMAGE_TOKEN: lambda *args, **kw: "<image>"
            * num_images
            + extract_text_from_content(prompt),
            MessageFormat.PROMPT_WITH_START_IMAGE_TOKEN: lambda *args, **kw: extract_text_from_content(
                prompt
            )
            + "<start_of_image>" * num_images,
            MessageFormat.VIDEO_WITH_TEXT: self._format_video_message,
        }

        formatter = formatter_map.get(self.format_type)
        if formatter is None:
            # Unknown model type — return plain text message
            return {"role": role, "content": prompt}
        return formatter(
            prompt,
            role,
            skip_image_token,
            skip_audio_token,
            num_images,
            num_audios,
            **kwargs,
        )

    @staticmethod
    def _content_parts(prompt, text_builder, image_builder, include_images):
        """Render content directly with the model's text and image markers."""
        if not isinstance(prompt, list) or not include_images:
            return [text_builder(extract_text_from_content(prompt))], 0
        parts, image_count = [], 0
        for item in prompt:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind in ("image", "image_url", "input_image"):
                parts.append(image_builder(image_count))
                image_count += 1
            elif kind in ("text", "input_text", "output_text"):
                text = item.get("text") or item.get("content", "")
                if text:
                    parts.append(text_builder(text))
        return parts, image_count

    def _format_list_with_image(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        role: str,
        skip_image_token: bool,
        skip_audio_token: bool,
        num_images: int,
        num_audios: int,
        image_first: bool = False,
        use_image_url: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Format as a list with image tokens."""
        image_builder = (
            MessageBuilder.image_url_message
            if use_image_url
            else MessageBuilder.image_message
        )
        content, explicit_images = self._content_parts(
            prompt,
            MessageBuilder.text_message,
            lambda _: image_builder(),
            role == "user" and not skip_image_token,
        )

        if role == "user" and not skip_image_token and num_images > 0:
            image_tokens = [image_builder()] * (num_images - explicit_images)
            content = image_tokens + content if image_first else content + image_tokens

        if role == "user" and not skip_audio_token and num_audios > 0:
            audio_tokens = [MessageBuilder.audio_message()] * num_audios
            if self.model_name in ("lfm3_audio", "lfm3_omni"):
                # Keep audio before trailing text, or after all media when
                # there is no trailing text. Images may be interleaved with text.
                split = len(content)
                if content and content[-1].get("type") == "text":
                    split -= 1
                content = content[:split] + audio_tokens + content[split:]
            else:
                content = (
                    audio_tokens + content if image_first else content + audio_tokens
                )

        return {"role": role, "content": content}

    def _format_text_only(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        role: str,
        skip_image_token: bool,
        skip_audio_token: bool,
        num_images: int,
        num_audios: int,
        **kwargs,
    ) -> Dict[str, Any]:
        """Format a regular text-only chat message."""
        return {"role": role, "content": extract_text_from_content(prompt)}

    def _format_list_with_image_type(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        role: str,
        skip_image_token: bool,
        skip_audio_token: bool,
        num_images: int,
        num_audios: int,
        message_type: str = "content",
        image_first: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        """Format as a list with typed messages."""
        msg_func = (
            MessageBuilder.content_message
            if message_type == "content"
            else MessageBuilder.text_message
        )
        content, explicit_images = self._content_parts(
            prompt,
            msg_func,
            lambda _: MessageBuilder.image_message(),
            role == "user" and not skip_image_token,
        )
        message = {"role": role, "content": content}

        if role == "user":
            if not skip_image_token and num_images > 0:
                message["content"] = (
                    [MessageBuilder.image_message()] * (num_images - explicit_images)
                    + message["content"]
                    if image_first
                    else message["content"]
                    + [MessageBuilder.image_message()] * (num_images - explicit_images)
                )
            if not skip_audio_token and num_audios > 0:
                message["content"] = (
                    message["content"] + [MessageBuilder.audio_message()] * num_audios
                )

        if role == "assistant":
            message["content"] = message["content"][0].get(
                "content", message["content"][0].get("text")
            )

        return message

    def _format_with_token(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        role: str,
        skip_image_token: bool,
        skip_audio_token: bool,
        num_images: int,
        num_audios: int,
        token: str,
        image_first: bool = True,
        repeat_image_token: bool = True,
        preserve_inline_images: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Format with image tokens in the text."""
        # A literal placeholder can accompany the corresponding image part.
        inline_images = (
            extract_text_from_content(prompt).count(token.rstrip())
            if preserve_inline_images
            else 0
        )
        parts, explicit_images = self._content_parts(
            prompt,
            str,
            lambda i: (
                token if i >= inline_images and (repeat_image_token or i == 0) else ""
            ),
            role == "user" and not skip_image_token,
        )
        content = "".join(parts)
        explicit_images = max(explicit_images, inline_images)

        if role == "user" and not skip_image_token and num_images > 0:
            missing = num_images - explicit_images
            prefix = (
                token * missing
                if repeat_image_token
                else token if not explicit_images else ""
            )
            content = f"{prefix}{content}" if image_first else f"{content}{prefix}"

        if role == "user" and not skip_audio_token and num_audios > 0:
            audio_offset = kwargs.get("audio_offset", 0)
            audio_prefix = "".join(
                [f"<|audio_{audio_offset+i+1}|>" for i in range(num_audios)]
            )
            content = f"{audio_prefix}{content}"

        return {"role": role, "content": content}

    def _format_numbered_tokens(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        role: str,
        skip_image_token: bool,
        skip_audio_token: bool,
        num_images: int,
        num_audios: int,
        **kwargs,
    ) -> Dict[str, Any]:
        """Format with numbered image/audio tokens.

        Order follows Phi-4 convention: <|image_N|> before <|audio_N|>.
        ``image_offset`` is the number of images in earlier messages, so the
        numbering runs across the whole conversation.
        """
        offset = kwargs.get("image_offset", 0)
        audio_offset = kwargs.get("audio_offset", 0)
        explicit_images = _content_media_count(
            prompt, ("image", "image_url", "input_image")
        )
        missing = max(num_images - explicit_images, 0)
        parts, explicit_images = self._content_parts(
            prompt,
            str,
            lambda i: f"<|image_{offset+missing+i+1}|>",
            role == "user" and not skip_image_token,
        )
        content = "".join(parts)

        if role == "user":
            # Build prefix: images first, then audio (matches HF model format)
            prefix_parts = []
            if not skip_image_token and num_images > 0:
                prefix_parts.append(
                    "".join(
                        [
                            f"<|image_{offset+i+1}|>"
                            for i in range(num_images - explicit_images)
                        ]
                    )
                )
            if not skip_audio_token and num_audios > 0:
                prefix_parts.append(
                    "".join(
                        [f"<|audio_{audio_offset+i+1}|>" for i in range(num_audios)]
                    )
                )
            if prefix_parts:
                content = f"{''.join(prefix_parts)}{content}"

        return {"role": role, "content": content}

    def _format_video_message(
        self,
        prompt: Union[str, List[Dict[str, Any]]],
        role: str = "user",
        skip_image_token: bool = False,
        skip_audio_token: bool = False,
        num_images: int = 0,
        num_audios: int = 0,
        **kwargs,
    ) -> Dict[str, Any]:
        """Format a video message with text.

        Accepts either a single path in ``video=`` or a list of paths; emits
        one ``{"type": "video", ...}`` content item per video, followed by the
        text. ``fps`` may be a scalar (applied to all) or a list of the same
        length as the videos.
        """
        videos = kwargs["video"]
        if not isinstance(videos, list):
            videos = [videos]

        max_pixels = kwargs.get("max_pixels", 224 * 224)
        fps = kwargs.get("fps", 1)
        fps_list = fps if isinstance(fps, list) else [fps] * len(videos)
        if len(fps_list) != len(videos):
            raise ValueError(
                f"Got {len(fps_list)} fps values for {len(videos)} videos."
            )

        # the videos belong to the user turn, not to a system prompt
        content = [
            MessageBuilder.video_message(v, max_pixels, f)
            for v, f in zip(videos, fps_list)
            if role == "user"
        ]
        prompt_parts, explicit_images = self._content_parts(
            prompt,
            MessageBuilder.text_message,
            lambda _: MessageBuilder.image_message(),
            role == "user" and not skip_image_token,
        )
        if role == "user" and not skip_image_token:
            content = [MessageBuilder.image_message()] * (
                num_images - explicit_images
            ) + content
        if role == "user" and not skip_audio_token and num_audios > 0:
            content.extend([MessageBuilder.audio_message()] * num_audios)
        content.extend(prompt_parts)
        return {"role": role, "content": content}


def get_message_json(
    model_name: str,
    prompt: Union[str, List[Dict[str, Any]]],
    role: str = "user",
    skip_image_token: bool = False,
    skip_audio_token: bool = False,
    num_images: int = 0,
    num_audios: int = 0,
    **kwargs,
) -> Union[str, Dict[str, Any]]:
    """
    Get the appropriate JSON message based on the specified model.

    Args:
        model_name: The model for which to generate the message
        prompt: Text or ordered text/image content parts for the message
        role: The role of the message (default: "user")
        skip_image_token: Whether to skip adding image tokens
        skip_audio_token: Whether to skip adding audio tokens
        num_images: Number of image tokens to add
        num_audios: Number of audio tokens to add
        **kwargs: Additional arguments (e.g., video path, max_pixels, fps)

    Returns:
        A dictionary or string representing the message for the specified model
    """
    formatter = MessageFormatter(model_name)

    return formatter.format_message(
        prompt,
        role,
        skip_image_token,
        skip_audio_token,
        num_images,
        num_audios,
        **kwargs,
    )


def _sort_tool_schema_keys(value):
    if isinstance(value, dict):
        return {key: _sort_tool_schema_keys(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return type(value)(_sort_tool_schema_keys(item) for item in value)
    return value


def get_chat_template(
    processor,
    messages: List[Dict[str, Any]],
    add_generation_prompt: bool,
    tokenize: bool = False,
    **kwargs,
) -> Any:
    """Apply chat template using processor's tokenizer."""

    def _get_image_token() -> str:
        if processor is None:
            return "<image>"

        image_token = getattr(processor, "image_token", None)
        if isinstance(image_token, str) and image_token:
            return image_token

        tokenizer = getattr(processor, "tokenizer", None)
        image_token = getattr(tokenizer, "image_token", None)
        if isinstance(image_token, str) and image_token:
            return image_token

        return "<image>"

    def _get_video_token() -> str:
        if processor is None:
            return "<video>"

        video_token = getattr(processor, "video_token", None)
        if isinstance(video_token, str) and video_token:
            return video_token

        tokenizer = getattr(processor, "tokenizer", None)
        video_token = getattr(tokenizer, "video_token", None)
        if isinstance(video_token, str) and video_token:
            return video_token

        return "<video>"

    def _flatten_content(content: Any, image_token: str, video_token: str) -> str:
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []
            audio_marker = kwargs.get("audio_token", "<audio>")
            multimodal_markers = {
                image_token,
                video_token,
                audio_marker,
                "<audio>",
                "<video>",
            }
            for item in content:
                if isinstance(item, dict):
                    item_type = item.get("type", "")
                    if item_type in ("text", "input_text"):
                        text = item.get("text", "") or item.get("content", "")
                        if text:
                            parts.append(str(text))
                    elif item_type in ("image", "image_url", "input_image"):
                        parts.append(image_token)
                    elif item_type in ("audio", "input_audio"):
                        parts.append("<audio>")
                    elif item_type in ("video", "input_video", "video_url"):
                        parts.append(video_token)
                    else:
                        text = item.get("text", "") or item.get("content", "")
                        if text:
                            parts.append(str(text))
                elif item is not None:
                    parts.append(str(item))

            stitched_parts = []
            prev_is_marker = False
            for part in parts:
                if not part:
                    continue
                current_is_marker = part in multimodal_markers
                if prev_is_marker and not current_is_marker and not part[0].isspace():
                    stitched_parts.append(" ")
                stitched_parts.append(part)
                prev_is_marker = current_is_marker

            return "".join(stitched_parts).strip()

        if isinstance(content, dict):
            text = content.get("text", "") or content.get("content", "")
            return str(text) if text else ""

        return str(content) if content is not None else ""

    def _messages_to_plain_prompt(messages=messages) -> str:
        image_token = _get_image_token()
        video_token = _get_video_token()
        normalized = []

        for message in messages:
            if isinstance(message, str):
                normalized.append({"role": "user", "content": message})
                continue

            if isinstance(message, dict):
                normalized.append(
                    {
                        "role": message.get("role", "user"),
                        "content": _flatten_content(
                            message.get("content", ""), image_token, video_token
                        ),
                    }
                )
                continue

            normalized.append({"role": "user", "content": str(message)})

        if not normalized:
            return ""

        if len(normalized) == 1 and normalized[0]["role"] == "user":
            return normalized[0]["content"]

        lines = []
        for message in normalized:
            role = message.get("role", "user")
            content = message.get("content", "")
            if role in ("system", "user", "assistant", "tool"):
                prefix = role.capitalize()
                lines.append(f"{prefix}: {content}" if content else f"{prefix}:")
            else:
                lines.append(content if content else "")

        if add_generation_prompt:
            lines.append("Assistant:")

        return "\n".join(lines).strip()

    def _plain_prompt() -> str:
        # Fork (C461 fix round 4): the plain fallback (no chat template) warns on
        # a quoted special-token spelling like an unaudited template does.
        from .prompt_provenance import warn_unaudited_plain

        return warn_unaudited_plain(
            _messages_to_plain_prompt(),
            processor=processor,
            messages=messages,
            render=_messages_to_plain_prompt,
        )

    def _missing_template_error(error: Exception) -> bool:
        message = str(error)
        return (
            "chat_template is not set" in message
            or "no template argument was passed" in message
        )

    chat_template_override = kwargs.get("chat_template", None)

    def _template_references_kw(template_processor: Any, name: str) -> bool:
        templates = [
            chat_template_override,
            getattr(template_processor, "chat_template", None),
            getattr(
                getattr(template_processor, "tokenizer", None),
                "chat_template",
                None,
            ),
        ]

        for template in templates:
            if isinstance(template, str) and name in template:
                return True
            if isinstance(template, dict) and any(
                isinstance(value, str) and name in value for value in template.values()
            ):
                return True
        return False

    try:
        template_processor = None
        if (
            processor is not None
            and hasattr(processor, "apply_chat_template")
            and (
                chat_template_override is not None
                or getattr(processor, "chat_template", None) is not None
            )
        ):
            template_processor = processor
        elif (
            processor is not None
            and hasattr(processor, "tokenizer")
            and hasattr(processor.tokenizer, "apply_chat_template")
            and (
                chat_template_override is not None
                or getattr(processor.tokenizer, "chat_template", None) is not None
            )
        ):
            template_processor = processor.tokenizer
        elif processor is not None and hasattr(processor, "apply_chat_template"):
            # Handles tokenizers passed directly.
            if (
                chat_template_override is not None
                or getattr(processor, "chat_template", None) is not None
            ):
                template_processor = processor

        if template_processor is None:
            return _plain_prompt()

        template_kwargs = dict(kwargs)
        if "tools" in template_kwargs:
            # Equivalent schemas must render the same token prefix for APC.
            template_kwargs["tools"] = _sort_tool_schema_keys(template_kwargs["tools"])
        # Omission (or None) preserves both Python and Jinja template defaults.
        if template_kwargs.get("enable_thinking") is None:
            template_kwargs.pop("enable_thinking", None)
        if (
            "thinking_mode" not in template_kwargs
            and isinstance(template_kwargs.get("enable_thinking"), bool)
            and _template_references_kw(template_processor, "thinking_mode")
        ):
            template_kwargs["thinking_mode"] = (
                "enabled" if template_kwargs["enable_thinking"] else "disabled"
            )

        # Fork (C461 scope 5): an audited profile may hand its template prepared
        # copies of the messages (a quoted '</think>' / '<think>' in assistant
        # content stays content: the think-split templates' split,
        # NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit's history truncation, whose
        # content goes in as a sentinel and is put back into the render);
        # ``messages`` itself for V and outside every profile.
        from .prompt_provenance import prepare_render

        sent = messages
        messages, restores = prepare_render(
            messages,
            template_processor=template_processor,
            processor=processor,
            template_kwargs=template_kwargs,
        )
        if restores and tokenize:
            messages, restores = sent, ()  # a sentinel never reaches the tokenizer
        try:
            rendered = template_processor.apply_chat_template(
                messages,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                **template_kwargs,
            )
            if tokenize:
                return rendered
            # Fork (C461): the render carries the provenance of its characters
            # (payload vs template output vs real media placeholders) so a quoted
            # special-token spelling is encoded as text. Unannotated it equals
            # today's render; outside an audited profile it is returned as is.
            from .prompt_provenance import annotate_prepared_render, annotate_render

            if restores:
                annotated = annotate_prepared_render(
                    rendered,
                    restores=restores,
                    template_processor=template_processor,
                    processor=processor,
                    messages=messages,
                    template_kwargs=template_kwargs,
                    add_generation_prompt=add_generation_prompt,
                )
                if annotated is not None:
                    return annotated
                messages = sent  # rendered as sent (today), annotated as usual
                rendered = template_processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    **template_kwargs,
                )
            return annotate_render(
                rendered,
                template_processor=template_processor,
                processor=processor,
                messages=messages,
                template_kwargs=template_kwargs,
                add_generation_prompt=add_generation_prompt,
            )
        except ValueError as e:
            if chat_template_override is None and _missing_template_error(e):
                return _plain_prompt()
            raise
    except AttributeError:
        return _plain_prompt()


def apply_chat_template(
    processor,
    config: Union[Dict[str, Any], Any],
    prompt: Union[str, Dict[str, Any], List[Any]],
    add_generation_prompt: bool = True,
    return_messages: bool = False,
    num_images: int = 0,
    num_audios: int = 0,
    **kwargs,
) -> Union[List[Dict[str, Any]], str, Any]:
    """
    Apply chat template to prompts.

    Args:
        processor: The processor with chat template functionality
        config: Model configuration
        prompt: Single prompt string, dict, or list of prompts
        add_generation_prompt: Whether to add generation prompt
        return_messages: Whether to return messages list instead of template
        num_images: Number of images in the input
        num_audios: Number of audio files in the input
        **kwargs: Additional arguments for message formatting, including:
            video: Video path or list of paths. Adds one video placeholder per
                video for models with native video support. There is no
                ``num_videos`` argument; pass the paths here instead.
            fps: Frames per second to sample, a scalar or one value per video
                (default 1).
            max_pixels: Maximum pixels per video frame (default 224 * 224).

    Returns:
        Formatted messages or chat template
    """
    if "num_videos" in kwargs:
        warnings.warn(
            "apply_chat_template does not use num_videos; pass video=<path or "
            "list of paths> to add video placeholders.",
            stacklevel=2,
        )

    config = config if isinstance(config, dict) else config.__dict__
    model_type = config["model_type"]
    if "UnlimitedSVGForCausalLM" in (config.get("architectures") or ()):
        model_type = "unlimited_svg"
    elif model_type.lower() == "deepseek_vl_v2":
        from .utils import get_model_type

        model_type = get_model_type(config)

    # Use standard formatting for text-only models.
    if model_type.lower() not in MODEL_CONFIG:
        if isinstance(prompt, str):
            messages = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, dict):
            msg = _normalize_tool_message(prompt)
            msg["content"] = extract_text_from_content(msg.get("content", ""))
            messages = [msg]
        elif isinstance(prompt, list):
            messages = []
            for item in prompt:
                if isinstance(item, str):
                    messages.append({"role": "user", "content": item})
                elif (role_content := _get_role_content(item)) is not None:
                    role, content = role_content
                    msg = (
                        _normalize_tool_message(item)
                        if isinstance(item, dict)
                        else {"role": role}
                    )
                    if role != "tool":
                        msg["content"] = extract_text_from_content(content)
                    messages.append(msg)
        else:
            messages = [{"role": "user", "content": str(prompt)}]

        if return_messages:
            return messages
        return get_chat_template(processor, messages, add_generation_prompt, **kwargs)

    # Build messages from prompts
    messages = []

    if isinstance(prompt, str):
        # Single string prompt
        messages.append(
            get_message_json(
                model_type,
                prompt,
                num_images=num_images,
                num_audios=num_audios,
                **kwargs,
            )
        )
    elif isinstance(prompt, dict):
        # Single dict prompt
        role = prompt.get("role", "user")
        is_tool_message = _is_tool_message(prompt, role)  # Fork
        if is_tool_message or role != "user":  # Fork: not a user's turn; say so.
            videos = kwargs.get("video") or []
            _warn_media_without_placeholder(
                model_type,
                None if is_tool_message else role,
                num_images,
                num_audios,
                len(videos) if isinstance(videos, (list, tuple)) else 1,
            )
        if is_tool_message:
            messages.append(_format_tool_message(prompt, model_type))
        else:
            messages.append(
                get_message_json(
                    model_type,
                    prompt["content"],
                    role,
                    num_images=num_images,
                    num_audios=num_audios,
                    **kwargs,
                )
            )
    elif isinstance(prompt, list):
        # Preserve explicit media markers on their originating user message.
        # Any legacy side-channel media without markers remains attached to the
        # last user message for backward compatibility.
        last_user_idx = -1
        # Fork: upstream takes the last turn that is not a system, assistant or
        # tool turn. That can be a developer turn or a tool message of a user,
        # and nearly every format adds no placeholder there. The last turn a
        # user's own formatting applies to takes the media instead; upstream's
        # choice stands where there is none, and for the formats that render
        # their last message only (docs/upstream-bugs.md, item 25).
        formatted_user_idx = -1
        explicit_image_counts = [0] * len(prompt)
        explicit_video_counts = [0] * len(prompt)
        explicit_audio_counts = [0] * len(prompt)
        for i, p in enumerate(prompt):
            if isinstance(p, str):
                last_user_idx = i
                formatted_user_idx = i  # Fork
            elif (rc := _get_role_content(p)) is not None:
                role, content = rc
                if role not in ("system", "assistant", "tool"):
                    last_user_idx = i
                if role == "user" and not _is_tool_message(p, role):  # Fork
                    formatted_user_idx = i
                # Tool content is passed through, but its image markers still
                # consume side-channel images and must not be added to a user turn.
                if role not in ("system", "assistant") or (
                    isinstance(p, dict) and ("tool_calls" in p or "tool_call_id" in p)
                ):
                    explicit_image_counts[i] = _content_media_count(
                        content, ("image", "image_url", "input_image")
                    )
                if role == "user" and isinstance(content, list):
                    explicit_video_counts[i] = _content_media_count(
                        content, _VIDEO_PARTS
                    )
                    explicit_audio_counts[i] = _content_media_count(
                        content, _AUDIO_PARTS
                    )

        # Fork: see formatted_user_idx above.
        if formatted_user_idx >= 0 and model_type not in _LAST_MESSAGE_ONLY:
            last_user_idx = formatted_user_idx

        def _allocate_media_counts(explicit_counts, total_count):
            remaining = max(total_count - sum(explicit_counts), 0)
            allocated = list(explicit_counts)
            if remaining and last_user_idx >= 0:
                allocated[last_user_idx] += remaining
            return allocated

        image_counts = _allocate_media_counts(explicit_image_counts, num_images)
        audio_counts = _allocate_media_counts(explicit_audio_counts, num_audios)
        videos = kwargs.get("video") or []
        videos = list(videos) if isinstance(videos, (list, tuple)) else [videos]
        video_counts = _allocate_media_counts(explicit_video_counts, len(videos))
        # Fork: say so where the turn that took the unmarked media does not
        # show it. The role is None where the prompt cannot (see the helper).
        shows_taker = last_user_idx >= 0 and (
            model_type not in _LAST_MESSAGE_ONLY or last_user_idx == len(prompt) - 1
        )
        if not (shows_taker and last_user_idx == formatted_user_idx):
            taker_role = None
            if shows_taker:
                taker = prompt[last_user_idx]
                taker_role = (
                    "user" if isinstance(taker, str) else _get_role_content(taker)[0]
                )
                if _is_tool_message(taker, taker_role):
                    taker_role = None
            _warn_media_without_placeholder(
                model_type,
                taker_role,
                max(num_images - sum(explicit_image_counts), 0),
                max(num_audios - sum(explicit_audio_counts), 0),
                max(len(videos) - sum(explicit_video_counts), 0),
            )
        fps = kwargs.get("fps")
        if videos and isinstance(fps, list) and len(fps) != len(videos):
            raise ValueError(f"Got {len(fps)} fps values for {len(videos)} videos.")

        image_offset = audio_offset = video_offset = 0
        for i, p in enumerate(prompt):
            # A marker without a matching audio payload must not add a placeholder.
            audio_count = min(audio_counts[i], num_audios - audio_offset)
            message_kwargs = {
                **kwargs,
                "image_offset": image_offset,
                "audio_offset": audio_offset,
            }
            image_offset += image_counts[i]
            audio_offset += audio_count
            if videos:
                own = slice(video_offset, video_offset + video_counts[i])
                video_offset += video_counts[i]
                message_kwargs["video"] = videos[own] or None
                if isinstance(fps, list):
                    message_kwargs["fps"] = fps[own]
            if isinstance(p, str):
                messages.append(
                    get_message_json(
                        model_type,
                        p,
                        skip_image_token=image_counts[i] == 0,
                        skip_audio_token=audio_count == 0,
                        num_images=image_counts[i],
                        num_audios=audio_count,
                        **message_kwargs,
                    )
                )
            elif (role_content := _get_role_content(p)) is not None:
                role, content = role_content
                # Tool-calling messages: pass through as-is to preserve
                # tool_calls, tool_call_id, name for the Jinja template.
                has_tool_metadata = _is_tool_message(p, role)  # Fork
                if has_tool_metadata:
                    messages.append(_format_tool_message(p, model_type))
                else:
                    message = get_message_json(
                        model_type,
                        content,
                        role,
                        skip_image_token=image_counts[i] == 0
                        or role in ["system", "assistant"],
                        skip_audio_token=audio_count == 0
                        or role in ["system", "assistant"],
                        num_images=image_counts[i],
                        num_audios=audio_count,
                        **message_kwargs,
                    )
                    if isinstance(p, dict) and isinstance(message, dict):
                        # Templates replay earlier reasoning, e.g. with preserve_thinking
                        message.update({k: p[k] for k in _REASONING_KEYS if k in p})
                    messages.append(message)

    if return_messages:
        return messages

    # Some models only need the last message
    if model_type in ["paligemma", "florence2", "falcon_ocr"]:
        return messages[-1]

    return get_chat_template(processor, messages, add_generation_prompt, **kwargs)
