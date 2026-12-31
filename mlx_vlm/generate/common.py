from __future__ import annotations

import contextlib
import logging
import os  # Fork: configured logger and session-retirement toggle
from dataclasses import dataclass
from typing import Any, List, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_reduce

from .. import _generation_stream
from ..kv_quant import from_legacy as kv_quant_from_legacy
from ..models import cache
from ..models.cache import (  # Fork: prealloc caches are fork-only
    PreallocKVCache,
    PreallocQuantizedKVCache,
)
from ..turboquant import HybridQuantKVCache, TurboQuantKVCache, turboquant_enabled

DEFAULT_KV_GROUP_SIZE = 64
DEFAULT_KV_QUANT_SCHEME = "uniform"
DEFAULT_QUANTIZED_KV_START = 5000

# Fork: namespaceable logger so an embedding host can route our records.
_LOG_NAME = os.environ.get("MLX_VLM_LOG_NAME", "mlx_vlm")
logger = logging.getLogger(f"{_LOG_NAME}.generate")

DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_TOP_K = 0
DEFAULT_MIN_P = 0.0
DEFAULT_REPETITION_CONTEXT_SIZE = 20
DEFAULT_PREFILL_STEP_SIZE = 2048
DEFAULT_COMPLETION_BATCH_SIZE = 32
DEFAULT_PREFILL_BATCH_SIZE = 8
DEFAULT_DIFFUSION_MIN_CANVAS_LENGTH = 64
DEFAULT_DIFFUSION_MAX_DENOISING_STEPS = 48


# Fork: share lazy stream resolution with the AR and speculative entry points.
_get_generation_stream = _generation_stream._get_generation_stream
_thread_local_streams = _generation_stream._thread_local_streams


# ---------------------------------------------------------------------------
# Cache trimming / inspection utilities.
#
# These power the prompt-cache reuse path (trim cached state to the common
# prefix before resuming forward) and the post-generation anchor path (trim
# the just-generated assistant turn back off so the persisted cache always
# ends at an end-of-user-turn boundary).
# ---------------------------------------------------------------------------
def _kv_seq_axis(shape) -> int:
    """Return the sequence-length axis for a KV cache tensor.

    MLX convention is [B, H, L, D] (axis 2).  Some models use [B, L, H, D]
    (axis 1).  We disambiguate by checking ndim and falling back to 2 when the
    two middle dims are equal (which is the common MLX layout).
    """
    if len(shape) < 3:
        return 1
    # Unambiguous cases
    if shape[1] > shape[2]:
        return 1
    if shape[2] > shape[1]:
        return 2
    # Equal dims — default to the standard MLX layout [B, H, L, D]
    return 2


def _cache_kind_names(c) -> frozenset:
    """Every class name in ``type(c)``'s MRO.

    Cache-type dispatch here is by class *name* rather than ``isinstance`` so
    the fork does not have to import cache classes that only exist in some
    mlx_lm versions. Matching against the whole MRO instead of
    ``type(c).__name__`` is what makes that safe for subclasses: our own
    ``BufferedRotatingKVCache(RotatingKVCache)`` is a rotating ring buffer and
    must be treated as one everywhere, but an exact-name check silently
    classifies it as a plain flat cache.
    """
    return frozenset(t.__name__ for t in type(c).__mro__)


def _trim_cache(c, target_len):
    """Recursively trim a KV cache (or nested container of caches) so its
    logical sequence length is exactly ``target_len``.

    Handles list / tuple containers, hybrid wrappers exposing ``.caches``,
    and the common per-layer cache shapes. Preallocated and static caches
    (TurboQuant, Rotating SWA) manage their internal structure via ``.trim()`` /
    ``.truncate()``; standard caches additionally need a physical slice
    on the K/V tensors so ghost tokens / step-padding don't desync RoPE
    on the next forward pass.

    Used in two places: (1) start-of-generation prefix-cache reuse —
    trim cached state to the common prefix before resuming forward;
    (2) end-of-generation discard of the assistant turn — trim back to
    prefill length so the persisted cache state always ends at an
    end-of-user-turn boundary, sidestepping the asymmetric-rendering
    problem (thinking content present in cache but absent in next
    request's echoed assistant message).
    """
    if isinstance(c, (list, tuple)):
        for sub_c in c:
            _trim_cache(sub_c, target_len)
        return
    if hasattr(c, "caches"):
        for sub_c in c.caches:
            _trim_cache(sub_c, target_len)
        return
    if not hasattr(c, "offset"):
        return
    current_offset = int(c.offset.item() if hasattr(c.offset, "item") else c.offset)
    if current_offset <= target_len:
        return
    # Update MLX native state pointers
    if hasattr(c, "trim"):
        c.trim(current_offset - target_len)
    elif hasattr(c, "truncate"):
        c.truncate(target_len)
    else:
        c.offset = target_len

    # Caches that own their internal storage layout — leave the K/V
    # structure alone after the trim/truncate above moved the offset.
    #   - PreallocKVCache: retain the allocation floor; a short view still owns
    #     the full buffer but hides its capacity from shrink_to_offset().
    #   - TurboQuantKVCache, RotatingKVCache, BatchRotatingKVCache:
    #     ring/static-sized buffers; physical slicing would corrupt
    #     them.
    #   - QuantizedKVCache, BatchQuantizedKVCache: `.keys` and
    #     `.values` are 3-element lists `[quantized_uint32, scales,
    #     biases]` (a single layer of state, not a chunked sequence).
    #     The chunked-list branch below would treat the 3 components
    #     as 3 sequence chunks and silently strip scales+biases —
    #     producing a 1-element list that breaks the next call to
    #     `mx.quantized_matmul(queries, *q_keys, ...)` with a "missing
    #     scales argument" TypeError.
    #   Matched against the full MRO: BufferedRotatingKVCache subclasses
    #   RotatingKVCache, and slicing its ring buffer physically while
    #   ``.trim()`` above already moved the offset logically leaves the ring
    #   index desynced from ``offset`` -- silent wrong output, or a broadcast
    #   crash on the next update.
    if _cache_kind_names(c) & {
        "PreallocKVCache",
        "TurboQuantKVCache",
        "RotatingKVCache",
        "BatchRotatingKVCache",
        "QuantizedKVCache",
        "BatchQuantizedKVCache",
    }:
        return

    k_attr = "keys" if hasattr(c, "keys") else "k" if hasattr(c, "k") else None
    v_attr = "values" if hasattr(c, "values") else "v" if hasattr(c, "v") else None
    if not (k_attr and v_attr):
        return
    k_arr = getattr(c, k_attr)
    v_arr = getattr(c, v_attr)
    if k_arr is None or v_arr is None:
        return

    if isinstance(k_arr, mx.array):
        seq_axis = _kv_seq_axis(k_arr.shape)
        if seq_axis == 1:
            setattr(c, k_attr, k_arr[:, :target_len, ...])
            setattr(c, v_attr, v_arr[:, :target_len, ...])
        else:
            setattr(c, k_attr, k_arr[:, :, :target_len, ...])
            setattr(c, v_attr, v_arr[:, :, :target_len, ...])
    elif isinstance(k_arr, list):
        # ChunkedKVCache list slicing
        new_k, new_v = [], []
        current_len = 0
        for k, v in zip(k_arr, v_arr):
            seq_axis = _kv_seq_axis(k.shape)
            chunk_len = k.shape[seq_axis]
            if current_len + chunk_len <= target_len:
                new_k.append(k)
                new_v.append(v)
                current_len += chunk_len
            elif current_len < target_len:
                sl = target_len - current_len
                if seq_axis == 1:
                    new_k.append(k[:, :sl, ...])
                    new_v.append(v[:, :sl, ...])
                else:
                    new_k.append(k[:, :, :sl, ...])
                    new_v.append(v[:, :, :sl, ...])
                break
            else:
                break
        setattr(c, k_attr, new_k)
        setattr(c, v_attr, new_v)

    # Force execution to clean graph
    mx.eval(getattr(c, k_attr), getattr(c, v_attr))


def _first_kv_offset(entries) -> int:
    """Return the offset of the first cache layer that exposes an
    ``offset`` attribute, recursing into nested ``.caches`` containers.

    Hybrid topologies (Qwen 3.5/3.6 GatedDeltaNet, Mamba-style) mix
    ``ArraysCache`` (recurrent state, no ``offset``) with attention
    KV layers (``KVCache``/``RotatingKVCache``/``TurboQuantKVCache``,
    which do have ``offset``). All KV layers advance in lockstep
    during prefill, so reading any one is correct — but the first
    layer is not guaranteed to be one of them. Returns 0 for empty
    input or all-recurrent topologies.
    """
    for c in entries:
        if hasattr(c, "offset"):
            return int(c.offset.item() if hasattr(c.offset, "item") else c.offset)
        if hasattr(c, "caches"):
            inner = _first_kv_offset(c.caches)
            if inner:
                return inner
        elif isinstance(c, (list, tuple)):
            inner = _first_kv_offset(c)
            if inner:
                return inner
    return 0


def validate_pixel_limits(min_pixels: int | None, max_pixels: int | None) -> None:
    """Check explicit image bounds without changing processor defaults."""
    if min_pixels is not None and min_pixels <= 0:
        raise ValueError("min_pixels must be positive")
    if max_pixels is not None and max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    if min_pixels is not None and max_pixels is not None and min_pixels > max_pixels:
        raise ValueError("min_pixels must not exceed max_pixels")


class DiffusionRNG:
    """Request-owned PRNG keys using the same split order as MLX's global RNG."""

    def __init__(self, seed=None):
        if seed is None:
            seed = int(mx.random.randint(0, 2**31 - 1).item())
        self.key = mx.random.key(seed)

    def __call__(self):
        self.key, key = mx.random.split(self.key)
        return key


def consume_generator(iterator):
    """Drain a generator and return its final value, closing it on failure."""
    try:
        while True:
            try:
                next(iterator)
            except StopIteration as done:
                return done.value
    finally:
        iterator.close()


def resolve_sampling_defaults(
    config,
    *,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
):
    """Resolve explicit values, then checkpoint defaults, then library defaults.

    ``do_sample=False`` makes the checkpoint's default temperature greedy;
    an explicit temperature (or a caller-supplied sampler) still takes precedence.
    Missing and null checkpoint fields both use the library defaults.
    """

    def config_value(name, default):
        value = getattr(config, name, None)
        return default if value is None else value

    if temperature is None:
        temperature = (
            0.0
            if config_value("do_sample", None) is False
            else config_value("temperature", DEFAULT_TEMPERATURE)
        )
    return (
        temperature,
        config_value("top_p", DEFAULT_TOP_P) if top_p is None else top_p,
        config_value("top_k", DEFAULT_TOP_K) if top_k is None else top_k,
    )


def _policy_enabled(policy) -> bool:
    return bool(getattr(policy, "enabled", policy))


def _default_prefill_step_size_for_offload(
    model, prefill_step_size: Optional[int], draft_model, default: int
) -> Optional[int]:
    """A one-shot lazy prefill pins every touched expert in a single graph
    until the final eval, defeating ``ExpertStore``'s LRU budget regardless
    of ``prefill_step_size``'s own chunked-prefill benefits elsewhere -- so
    an explicit ``None`` (chunking off) against an expert-offload model is a
    footgun, not a valid choice, unless a drafter already has its own reason
    to require an unchunked prefill."""
    if (
        prefill_step_size is None
        and draft_model is None
        and getattr(model, "moe_offload_store", None) is not None
    ):
        logger.warning(
            "prefill_step_size=None with an expert-offload model: falling "
            "back to prefill_step_size=%d instead of pinning every touched "
            "expert resident until the final eval.",
            default,
        )
        return default
    return prefill_step_size


def _chunked_prefill_enabled(
    model,
    *,
    input_ids=None,
    inputs_embeds=None,
    prompt_cache=None,
    draft_model=None,
    draft_kind=None,
    prefill_kwargs=None,
) -> bool:
    prefill_kwargs = prefill_kwargs or {}
    candidates = [model]
    language_model = getattr(model, "language_model", None)
    if language_model is not None and language_model is not model:
        candidates.append(language_model)

    for candidate in candidates:
        policy = getattr(candidate, "chunked_prefill_policy", None)
        if callable(policy):
            return _policy_enabled(
                policy(
                    input_ids=input_ids,
                    inputs_embeds=inputs_embeds,
                    prompt_cache=prompt_cache,
                    draft_model=draft_model,
                    draft_kind=draft_kind,
                    prefill_kwargs=prefill_kwargs,
                )
            )

    if any(getattr(candidate, "no_chunked_prefill", False) for candidate in candidates):
        return False

    # Hidden-state speculative prefill is model-contract dependent. Keep unknown
    # target models conservative unless they expose a chunked_prefill_policy.
    return draft_model is None


def maybe_quantize_kv_cache(
    prompt_cache,
    quantized_kv_start,
    kv_group_size,
    kv_bits,
    kv_quant_scheme: str = DEFAULT_KV_QUANT_SCHEME,
    max_kv_size: Optional[int] = None,
    serialize_kv_quantization: bool = False,
    kv_prealloc_tokens: Optional[int] = None,
    kv_key_bits: Optional[float] = None,
    kv_value_bits: Optional[float] = None,
    kv_key_scheme: Optional[str] = None,
    kv_value_scheme: Optional[str] = None,
):
    # Fork: the hybrid and TurboQuant branches below are upstream's, including the
    # last-layer skip and its comment (#909) and the split key/value bit widths — an
    # earlier version of this marker claimed both as fork work and was wrong on both.
    # What actually diverges:
    #   * three extra parameters — max_kv_size, kv_prealloc_tokens (7de8f7f1) and
    #     serialize_kv_quantization;
    #   * the TurboQuant branch also accepts SimpleKVCache / ChunkedKVCache and reads
    #     `offset` via getattr, so a cache without one is treated as empty;
    #   * both quantizing loops can mx.eval each layer as it converts
    #     (serialize_kv_quantization), so MLX does not build one fp32 graph across all
    #     layers and spike multi-GB.
    if kv_bits is None:
        return

    policy = kv_quant_from_legacy(
        kv_bits,
        kv_quant_scheme,
        kv_group_size,
        kv_key_bits,
        kv_value_bits,
        kv_key_scheme,
        kv_value_scheme,
    )
    if policy is not None and not policy.is_homogeneous:

        def hybridize(entry):
            if isinstance(entry, (HybridQuantKVCache, cache.RotatingKVCache)):
                return entry
            if getattr(entry, "preserve_auxiliary_kv_state", False):
                return entry
            if isinstance(entry, cache.KVCache):
                if entry.offset >= quantized_kv_start or entry.offset == 0:
                    built = HybridQuantKVCache(policy)
                    if entry.offset:
                        built.update_and_fetch(*entry.state)
                    return built
                return entry
            if isinstance(entry, cache.CacheList):
                entry.caches = [hybridize(sub) for sub in entry.caches]
                return entry
            if isinstance(entry, list):
                for i, sub in enumerate(entry):
                    entry[i] = hybridize(sub)
                return entry
            if isinstance(entry, tuple):
                return tuple(hybridize(sub) for sub in entry)
            return entry

        last_idx = len(prompt_cache) - 1 if len(prompt_cache) > 2 else -1
        for index, layer_cache in enumerate(prompt_cache):
            if index == last_idx:
                continue
            prompt_cache[index] = hybridize(layer_cache)
        return

    if turboquant_enabled(kv_bits, kv_quant_scheme):

        def quantize_entry(entry):
            if isinstance(entry, TurboQuantKVCache):
                return entry
            if isinstance(entry, cache.RotatingKVCache):
                return entry
            if getattr(entry, "preserve_auxiliary_kv_state", False):
                return entry
            # Support SimpleKVCache and ChunkedKVCache in addition to KVCache
            if isinstance(
                entry, (cache.KVCache, cache.SimpleKVCache, cache.ChunkedKVCache)
            ):
                current_offset = getattr(entry, "offset", 0)
                if current_offset == 0:
                    # Empty: replace so update_and_fetch quantizes on the fly
                    return TurboQuantKVCache(
                        bits=kv_bits,
                        max_kv_size=max_kv_size,
                        prealloc_tokens=kv_prealloc_tokens,
                        key_bits=kv_key_bits,
                        value_bits=kv_value_bits,
                    )
                if current_offset < quantized_kv_start:
                    return entry
                return TurboQuantKVCache.from_cache(
                    entry,
                    bits=kv_bits,
                    max_kv_size=max_kv_size,
                    prealloc_tokens=kv_prealloc_tokens,
                    key_bits=kv_key_bits,
                    value_bits=kv_value_bits,
                )
            if isinstance(entry, cache.CacheList):
                entry.caches = [quantize_entry(sub_entry) for sub_entry in entry.caches]
                return entry
            if isinstance(entry, list):
                for i, sub_entry in enumerate(entry):
                    entry[i] = quantize_entry(sub_entry)
                return entry
            if isinstance(entry, tuple):
                return tuple(quantize_entry(sub_entry) for sub_entry in entry)
            return entry

        # Skip the last layer (before final norm/LM head) — it's highly
        # sensitive to quantization in deep models (e.g. gemma-4-31b).
        last_idx = len(prompt_cache) - 1 if len(prompt_cache) > 2 else -1
        for index, layer_cache in enumerate(prompt_cache):
            if index == last_idx:
                continue

            # Check if this layer is currently unquantized
            was_unquantized = isinstance(
                layer_cache,
                (cache.KVCache, cache.SimpleKVCache, cache.ChunkedKVCache),
            )

            prompt_cache[index] = quantize_entry(layer_cache)

            # Serialize Graph Compilation: evaluate each layer immediately after
            # conversion to prevent MLX from building one giant FP32 intermediate
            # graph for all layers at once (which causes multi-GB OOM spikes).
            if (
                serialize_kv_quantization
                and was_unquantized
                and isinstance(prompt_cache[index], TurboQuantKVCache)
            ):
                mx.eval(prompt_cache[index].keys, prompt_cache[index].values)
        return

    def quantize_uniform(entry):
        # Hybrid models wrap attention and recurrent state in CacheList. Visit
        # the attention leaves without replacing bounded windows. Model-specific
        # to_quantized methods remain responsible for their auxiliary state.
        if isinstance(entry, (cache.RotatingKVCache, cache.BatchRotatingKVCache)):
            return entry
        if isinstance(entry, cache.AttentionSinkKVCache) and entry.max_size is not None:
            return entry
        if isinstance(entry, cache.CacheList):
            entry.caches = tuple(quantize_uniform(sub) for sub in entry.caches)
            return entry
        if isinstance(entry, list):
            for i, sub in enumerate(entry):
                entry[i] = quantize_uniform(sub)
            return entry
        if isinstance(entry, tuple):
            return tuple(quantize_uniform(sub) for sub in entry)
        if hasattr(entry, "to_quantized") and entry.offset >= quantized_kv_start:
            entry = entry.to_quantized(
                group_size=kv_group_size,
                bits=int(kv_bits),
            )
            if serialize_kv_quantization:  # Fork: one layer's graph at a time.
                keys, values = entry.state
                if keys is not None:
                    mx.eval(keys, values)
        return entry

    for index, layer_cache in enumerate(prompt_cache):
        prompt_cache[index] = quantize_uniform(layer_cache)


def maybe_preallocate_kv_cache(prompt_cache, kv_prealloc_tokens):
    """Convert leftover plain fp16 / uniform-quantized caches to their pre-allocating
    variants (including non-empty ones — copies content). Runs AFTER
    maybe_quantize_kv_cache so it never fp16-pre-allocs a to-be-quantized layer.
    Idempotent: a cache already a Prealloc*/TQ variant is left as-is (only its floor
    is refreshed)."""
    if not kv_prealloc_tokens:
        return
    floor = int(kv_prealloc_tokens)
    for i, entry in enumerate(prompt_cache):
        # Fork: preserve auxiliary state introduced by model-specific caches.
        if getattr(entry, "preserve_auxiliary_kv_state", False):
            if not hasattr(entry, "prealloc_tokens"):
                raise NotImplementedError(
                    f"{type(entry).__name__} does not support full-cap preallocation "
                    "without losing auxiliary KV state"
                )
            entry.prealloc_tokens = floor
            continue
        # Already a pre-alloc variant → just refresh the floor (idempotent).
        if isinstance(entry, (PreallocKVCache, PreallocQuantizedKVCache)):
            entry.prealloc_tokens = floor
        # QuantizedKVCache first (PreallocQuantizedKVCache subclasses it, handled above).
        elif isinstance(entry, cache.QuantizedKVCache):
            prompt_cache[i] = PreallocQuantizedKVCache.from_quantized(entry, floor)
        # Plain KVCache last (PreallocKVCache subclasses it, handled above).
        # A RaggedKVCache keeps its type: speculative acceptance depends on it.
        elif isinstance(entry, cache.KVCache) and not isinstance(
            entry, cache.RaggedKVCache
        ):
            prompt_cache[i] = PreallocKVCache.from_kvcache(entry, floor)
        # TurboQuantKVCache, RotatingKVCache, ChunkedKVCache, linear-attn, CacheList: untouched.


@contextlib.contextmanager
# Fork: identical logic to upstream's; the [WARNING] print is a logger.warning with
# the same message, and the docstring gains the async-eval note.
def wired_limit(model: nn.Module, streams: Optional[List[mx.Stream]] = None):
    """Temporarily set the wired memory limit for generation.

    Note, the wired limit should not be changed during an async eval.  If an
    async eval could be running pass in the streams to synchronize with prior
    to exiting the context manager.
    """
    if not mx.metal.is_available():
        yield
        return

    model_bytes = tree_reduce(
        lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc, model, 0
    )
    max_rec_size = mx.device_info()["max_recommended_working_set_size"]
    if model_bytes > 0.9 * max_rec_size:
        model_mb = model_bytes // 2**20
        max_rec_mb = max_rec_size // 2**20
        logger.warning(
            "Generating with a model that requires %d MB "
            "which is close to the maximum recommended size of %d "
            "MB. This can be slow. See the documentation for possible work-arounds: "
            "https://github.com/ml-explore/mlx-lm/tree/main#large-models",
            model_mb,
            max_rec_mb,
        )
    old_limit = mx.set_wired_limit(max_rec_size)
    try:
        yield
    finally:
        if streams is not None:
            for stream in streams:
                mx.synchronize(stream)
        else:
            mx.synchronize()
        mx.set_wired_limit(old_limit)


@dataclass
class GenerationResult:
    # Fork: upstream's fields plus the diffusion/speculative telemetry the fork's
    # streaming surfaces report (diffusion_block_complete, is_draft, cached_tokens,
    # token_count, emitted_at).

    text: str = ""
    token: Optional[int] = None
    logprobs: Optional[List[float]] = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    total_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    peak_memory: float = 0.0
    cached_tokens: int = 0
    # Populated only on the terminal chunk yielded by ``stream_generate``:
    #   "stop"   - tokenizer.stopping_criteria matched (EOS / chat-template stop)
    #   "length" - max_tokens reached without a stop token
    #   None     - mid-stream chunk; no terminal signal yet
    finish_reason: Optional[str] = None
    diffusion_canvas_tokens: int = 0
    diffusion_denoising_steps: int = 0
    diffusion_work_tokens: int = 0
    diffusion_canvas_tps: float = 0.0
    diffusion_work_tps: float = 0.0
    is_draft: bool = False
    draft_text: str = ""
    text_already_printed: bool = False
    diffusion_step: int = 0
    diffusion_total_steps: int = 0
    diffusion_canvas_index: int = 0
    diffusion_block_complete: bool = False
    token_ids: Optional[List[int]] = None


# ---------------------------------------------------------------------------
# Fork: D6 session-cache shrink-on-retire.
#
# A per-chat PromptCacheState (mlx_vlm/server/session_manager.py) retained in
# the server's LRU session pool holds its KV cache floored at
# kv_prealloc_tokens (up to the full context cap, per-model) even when the
# conversation used a fraction of it -- the floor exists for the ACTIVE
# session to avoid a mid-generation double-buffer realloc OOM, but it is
# needless dead weight on every OTHER retained session sitting idle. Off by
# default (no behavior change) -- see docs/handoff.md D6 for the audit that
# motivated this (58GB + heavy swap at the default session cap of 8).
# ---------------------------------------------------------------------------
_SESSION_SHRINK_ON_RETIRE: bool = os.environ.get(
    "MLX_VLM_SESSION_SHRINK_ON_RETIRE", "off"
).strip().lower() not in ("off", "0", "false", "no", "")


def set_session_shrink_on_retire(enabled: bool) -> None:
    """Toggle shrink-on-retire for ``PromptCacheState.update()``.

    Called by ``server.session_manager.configure()`` after CLI-arg/env-var
    precedence resolution, mirroring ``_session_cache_max``'s pattern.
    Direct callers of ``PromptCacheState`` that never run ``cli.main()``
    (``chat.py``, ``chat_ui.py``) see the env-var-resolved default above --
    off unless the operator explicitly exports the env var.
    """
    global _SESSION_SHRINK_ON_RETIRE
    _SESSION_SHRINK_ON_RETIRE = bool(enabled)


# Fork: M48 / C102(b) — retain the latest user turn across requests.
#
# On asymmetric-rendering sessions the worker used to retire the cache at the
# snapshot BEFORE the latest user message, so every request re-prefilled its own
# last user turn once (a pasted file or a big tool result = one full prefill of
# it). With this on, generate_step captures the cache state at PROMPT END, the
# retire path restores it (instead of the before-user anchor), then prefills the
# CANONICAL history rendering of the assistant turn the server predicts the
# client will echo, and stores token_ids[:prompt_end + canonical_len]. The
# before-user anchor is kept in the snapshot ring so an edited last user turn
# still rewinds there; a diverging assistant echo rewinds to prompt_end.
# ---------------------------------------------------------------------------
_SESSION_RETAIN_PROMPT_END: bool = os.environ.get(
    "MLX_VLM_SESSION_RETAIN_PROMPT_END", "on"
).strip().lower() not in ("off", "0", "false", "no", "")


class SessionRetention:
    """Fork (M48): per-REQUEST retention plan computed by the server.

    ``boundary`` — absolute token index (into the rendered prompt ids) up to which
    the live prompt and the client's NEXT rendering are token-identical: the
    longest common token prefix between the generation prompt and the history
    form of the same conversation (P5: on the shipped Qwen thinking template the
    generation tail ``<think>\n`` re-tokenises as ``\n\n`` once content follows,
    so the boundary is one token short of prompt end). The session retires at
    the boundary (never at a token that the next request will not reproduce).
    ``canonical_suffix_fn(answer_text, prompt_ids)`` — ids of the history
    rendering of the generated turn FROM the boundary, or None.
    ``text_ids`` (M87 s2, scope 5): set for a plan of a request with media,
    whose boundary counts the render's text ids; ``in_positions`` maps it
    through the admitted ids, where the processor expanded the media.
    """

    __slots__ = ("boundary", "canonical_suffix_fn", "text_ids")

    def __init__(self, boundary: int, canonical_suffix_fn=None, text_ids=None):
        self.boundary = int(boundary)
        self.canonical_suffix_fn = canonical_suffix_fn
        self.text_ids = text_ids

    def in_positions(self, ids, media_ids) -> Optional["SessionRetention"]:
        """The plan in positions (itself when it has no ``text_ids``), or None
        when the render does not map or the boundary is not after every
        medium: such a turn gets no plan.  The replay is the text rendering
        after the boundary, and never holds a placeholder."""
        text = self.text_ids
        if text is None:
            return self
        media_ids = {int(t) for t in media_ids}
        boundary = text_offset_in_positions(text, ids, self.boundary, media_ids)
        if boundary is None or any(int(t) in media_ids for t in ids[boundary:]):
            return None
        fn = self.canonical_suffix_fn

        def positioned(answer_text, _prompt_ids):
            out = fn(answer_text, text)
            return None if out is None or media_ids & set(out) else out

        return SessionRetention(boundary, positioned if fn is not None else None)


def text_offset_in_positions(text_ids, ids, offset, media_ids) -> Optional[int]:
    """Fork (M87 s2, scope 5): where ``offset`` into the text encoding of a
    render lands in the admitted ``ids``, in which the processor expanded each
    media placeholder.  Before the first placeholder the two agree; after the
    last one they share their tail.  None when the render does not map there."""
    text, ids = list(text_ids), list(ids)
    media_ids = {int(t) for t in media_ids}
    marks = [i for i, t in enumerate(text) if int(t) in media_ids]
    if not marks:
        return int(offset) if text == ids else None
    if offset <= marks[0]:
        return int(offset) if ids[:offset] == text[:offset] else None
    tail = text[marks[-1] + 1 :]
    start = len(ids) - len(tail)
    if offset < marks[-1] + 1 or start < 1 or ids[start:] != tail:
        return None
    if int(ids[start - 1]) not in media_ids:
        return None
    return int(offset) + start - (marks[-1] + 1)


def set_session_retain_prompt_end(enabled: bool) -> None:
    """Toggle prompt-end retention (M48). Called by ``session_manager.configure()``."""
    global _SESSION_RETAIN_PROMPT_END
    _SESSION_RETAIN_PROMPT_END = bool(enabled)


def session_retain_prompt_end() -> bool:
    return _SESSION_RETAIN_PROMPT_END


def _shrink_cache_entries(entries) -> None:
    """Recursively shrink cache leaves that expose ``shrink_to_offset()``.

    Only ``PreallocKVCache``, ``PreallocQuantizedKVCache``
    (``models/cache.py``) and ``TurboQuantKVCache`` (``turboquant.py``)
    define the method -- the three single-sequence cache classes that
    apply a ``prealloc_tokens`` floor for the per-chat session path. Every
    other cache type (plain ``KVCache``/``QuantizedKVCache``, the
    continuous-batching ``Batch*`` variants, ``ArraysCache``/DeltaNet
    state, ``RotatingKVCache``) has no such method and is silently
    skipped -- this is deliberately duck-typed rather than an isinstance
    allow-list so a future prealloc-floor cache class is covered for free.
    Traversal mirrors ``_trim_cache``'s recursion into list/tuple
    containers and ``.caches``-bearing composites (``CacheList``).
    """
    if isinstance(entries, (list, tuple)):
        for sub in entries:
            _shrink_cache_entries(sub)
        return
    if hasattr(entries, "caches"):
        for sub in entries.caches:
            _shrink_cache_entries(sub)
        return
    shrink = getattr(entries, "shrink_to_offset", None)
    if shrink is None:
        return
    # Fork: apply the native retirement threshold to the base method, including
    # inherited uses. Custom shrink methods retain their zero-argument call.
    if (
        isinstance(entries, PreallocKVCache)
        and getattr(shrink, "__self__", None) is entries
        and getattr(shrink, "__func__", None) is PreallocKVCache.shrink_to_offset
    ):
        before, after = entries._shrink_to_offset(retiring=True)
    else:
        before, after = shrink()
    if after < before:
        logger.info(
            "Session cache shrink-on-retire: %s offset=%s reduced owned "
            "buffers by %.2f MiB (%.2f -> %.2f MiB)",
            type(entries).__name__,
            getattr(entries, "offset", "?"),
            (before - after) / (1024**2),
            before / (1024**2),
            after / (1024**2),
        )


class PromptCacheState:
    # Fork: beyond upstream's token, KV and video timing state, this fork adds the
    # snapshot ring (mid-prefill anchors for rotating/SWA caches), the asymmetric
    # rendering flag for templates that strip prior thinking, and DeltaNet state
    # capture — all to make multi-turn prefix reuse safe on non-plain-KV caches.

    """Holds KV cache and token history across conversation turns.

    Pass this to stream_generate via the ``prompt_cache_state`` kwarg to
    reuse the KV cache from previous turns.  Only the new tokens (after
    the common prefix) are processed, avoiding redundant prefill.

    For hybrid models with non-trimmable layers (Qwen 3.5/3.6 GatedDeltaNet,
    Mamba-style, etc.), a ``snapshot_ring`` (auto-created by default) enables
    rewind support. Without one, mid-conversation rewinds (regenerate, edit)
    fall back to full re-prefill since the standard ``_trim_cache`` path can't
    safely rewind recurrent state.

    ``rewind_enabled`` is the master toggle for the snapshot-restore code
    path. ``False`` means snapshots are still captured (cheap; future
    sessions might toggle on) but never used to restore — the rewind guard
    falls through to full re-prefill. Useful for A/B testing or when an
    operator wants to disable the restore path without rebuilding sessions.

    ``is_asymmetric_rendering`` is set by the server after asymmetry detection
    on the (processor, template_kwargs) pair. When True, post-generation cache
    anchors at end-of-user via rotating-layer snapshot+restore. When False
    (default), cache anchors at end-of-asst (forward extension on next
    request).
    """

    def __init__(self, snapshot_ring=None, rewind_enabled: bool = True):
        self.cache: Optional[List[Any]] = None
        self.token_ids: Optional[List[int]] = None
        self.video_timing: tuple[float, ...] = ()
        # Fork (C493): the content of the images, audio and video in the cache.
        self.media_key: Optional[int] = None
        self.serial_apc_hash: Optional[int] = None
        self.rewind_enabled = rewind_enabled
        self.is_asymmetric_rendering: bool = False
        # Local import so this module stays importable without snapshot.py
        # being touched by callers that don't need it.
        if snapshot_ring is None:
            from ..snapshot import DeltaNetSnapshotRing

            snapshot_ring = DeltaNetSnapshotRing()
        self.snapshot_ring = snapshot_ring

    def clear(self) -> None:
        """Retire cache ownership and rewind history while keeping session options."""
        self.cache = None
        self.token_ids = None
        self.video_timing = ()
        self.media_key = None
        self.serial_apc_hash = None
        if self.snapshot_ring is not None:
            self.snapshot_ring.clear()

    def find_prefix_length(
        self, new_ids: list, *, video_timing: tuple[float, ...] = ()
    ) -> int:
        """Return the matching token prefix when video timing also agrees."""
        if self.token_ids is None or self.video_timing != video_timing:
            return 0
        max_len = min(len(self.token_ids), len(new_ids))
        for i in range(max_len):
            if self.token_ids[i] != new_ids[i]:
                return i
        return max_len

    def update(
        self, token_ids: list, kv_cache: list, *, video_timing: tuple[float, ...] = ()
    ):
        """Store the full token sequence and corresponding KV cache.

        Also captures a DeltaNet state snapshot at this offset (the current
        turn boundary) when a snapshot ring is attached and the cache
        contains non-trimmable layers. A timing change invalidates the prefix
        even when the tokens match. The capture is refcount-cheap.

        Snapshot invariant: each ``DeltaNetSnapshot`` represents the
        recurrent state after processing the cached token sequence's
        first ``offset`` tokens. When the new ``token_ids`` diverges from
        the previously-cached sequence at position ``d``, every snapshot
        with ``offset > d`` references state conditioned on tokens that
        are no longer in the live cache (e.g. the prior turn's assistant
        message was edited or replaced). Restoring such a snapshot would
        produce a DeltaNet state inconsistent with the trimmed KV layers
        and silently drift generation. Drop them eagerly here.
        """
        new_ids = list(token_ids)

        if (
            self.token_ids is not None
            and self.snapshot_ring is not None
            and self.snapshot_ring.enabled
        ):
            divergence = self.find_prefix_length(new_ids, video_timing=video_timing)
            # If the new sequence is shorter than the cached one OR diverges
            # mid-prefix, snapshots past `divergence` are stale.
            if divergence < len(self.token_ids):
                dropped = self.snapshot_ring.drop_after(divergence)
                if dropped:
                    logger.debug(
                        "Snapshot ring: dropped %d stale snapshot(s) past "
                        "token-sequence divergence at offset %d (cached len=%d, "
                        "new len=%d).",
                        dropped,
                        divergence,
                        len(self.token_ids),
                        len(new_ids),
                    )

        self.token_ids = new_ids
        self.cache = kv_cache
        self.video_timing = video_timing
        if self.snapshot_ring is not None and self.snapshot_ring.enabled:
            self.snapshot_ring.capture(offset=len(self.token_ids), cache=kv_cache)

        # Fork: D6 shrink-on-retire. This turn just finished (the daemon is
        # serial per chat_id -- see _process_cached_request's docstring), so
        # the cache being stored back here is never the one an in-flight
        # generation is writing to; shrinking now can never race an active
        # turn. Off by default -- see _SESSION_SHRINK_ON_RETIRE above.
        if _SESSION_SHRINK_ON_RETIRE:
            _shrink_cache_entries(kv_cache)


# ---------------------------------------------------------------------------
# SWA / rotating / hybrid-cache rewind guards + asymmetric-template anchoring.
#
# These guard silent-correctness invariants on multi-turn cache reuse:
#   * RotatingKVCache (SWA) ring buffers lose history once they wrap; rewinding
#     into the overwritten region produces ghost tokens.
#   * Hybrid models (GatedDeltaNet / Mamba via ArraysCache) advance recurrent
#     state monotonically with no rewind primitive — restore from a snapshot
#     or fall back to full re-prefill.
#   * Asymmetric chat templates (Gemma 4 thinking strip, OpenWebUI RAG-wrap)
#     re-render the latest user message differently per turn; anchoring the
#     cache BEFORE the latest user message keeps reuse safe.
# ---------------------------------------------------------------------------
def _rotating_rewind_safe(entries, target_len) -> bool:
    """Return True if every RotatingKVCache in ``entries`` (recursing
    into nested ``.caches`` and list/tuple containers) can safely rewind
    to ``target_len``.

    Ring buffers lose historical context once they wrap (offset > max_size).
    Rewinding into the overwritten region creates a "Memory Hole" and ghost
    tokens that cause Softmax anomalies (hallucination loops). However,
    if the buffer hasn't wrapped, all positions are still valid and a
    rewind is safe — just trim the offset.
    """
    for c in entries:
        if hasattr(c, "caches"):
            if not _rotating_rewind_safe(c.caches, target_len):
                return False
            continue
        if isinstance(c, (list, tuple)):
            if not _rotating_rewind_safe(c, target_len):
                return False
            continue

        # Buffered / chunked caches evict by advancing start_position, so
        # anything before it is gone no matter what the ring arithmetic below
        # says. BufferedRotatingKVCache (what speculative decoding installs)
        # reports itself trimmable even after evicting, so this has to be
        # checked explicitly rather than inferred from .is_trimmable().
        start_position = getattr(c, "start_position", None)
        if start_position is not None:
            # The WHOLE window behind the rewind point must still be buffered,
            # not just the point itself (M48 review, P3: window 4, buffer 32,
            # tokens 0..36, rewind to 35 left [33,34] where [31..34] is needed).
            window = int(getattr(c, "max_size", 0) or 0)
            if max(0, target_len - window) < int(start_position):
                return False

        # Subclass-aware on purpose: a BufferedRotatingKVCache built directly
        # (rather than via .from_cache) keeps start_position at 0 while its ring
        # wraps, so the check above cannot be the only one that covers it.
        if _cache_kind_names(c) & {"RotatingKVCache", "BatchRotatingKVCache"}:
            offset = int(c.offset.item() if hasattr(c.offset, "item") else c.offset)
            max_size = getattr(c, "max_size", None)
            if max_size is not None and offset > max_size:
                # Buffer has wrapped — data before (offset - max_size) is gone
                if target_len < (offset - max_size):
                    return False
    return True


ROTATING_CACHE_KINDS = frozenset({"RotatingKVCache", "BatchRotatingKVCache"})


def _is_rotating_kv_layer(c) -> bool:
    """True if `c` is a rotating (sliding-window) KV cache, subclasses included.

    This is a *routing* predicate, not a label: the post-generation path uses it
    to decide whether a layer is rewound by snapshot restore (rotating) or by
    ``_trim_cache`` (flat). Matching on ``type(c).__name__`` sent
    ``BufferedRotatingKVCache`` down the flat path, where it was neither
    captured by ``_capture_rotating_layers_for_snapshot`` nor safe to trim --
    a wrapped ring rewound with no snapshot to restore from is exactly the
    "memory hole" this machinery exists to prevent.
    """
    return bool(_cache_kind_names(c) & ROTATING_CACHE_KINDS)


def _anchor_within_loop_range(
    initial_cache_offset: int,
    prompt_len: int,
    snapshot_at_offset: Optional[int],
) -> bool:
    """Return True iff ``snapshot_at_offset`` falls strictly inside the
    chunked-prefill loop's reachable range.

    The loop processes tokens in [initial_cache_offset,
    initial_cache_offset + prompt_len - 1) — the final token is
    reserved for the post-loop ``_step`` forward pass that produces
    the first generation logits, so it can't be a snapshot landing
    point. Anchors equal to ``initial_cache_offset`` are also
    excluded: the cache is already at that offset, no capture is
    needed (and the loop wouldn't iterate at that boundary anyway).

    Used to gate loop entry: when the prompt is shorter than
    ``prefill_step_size`` (typical after good cache reuse) the loop
    is normally skipped, but if an anchor target falls inside the
    range we MUST enter the loop or lose the asymmetric-rendering
    anchor for that turn — leading to a full re-prefill on the next
    turn when the client re-renders the user message differently.
    """
    if snapshot_at_offset is None:
        return False
    return (
        initial_cache_offset < snapshot_at_offset
        and snapshot_at_offset < initial_cache_offset + prompt_len - 1
    )


def _should_capture_anchor_pre_prefill(
    snapshot_at_offset: Optional[int],
    initial_cache_offset: int,
    prompt_cache_present: bool,
) -> bool:
    """Return True iff the anchor capture should fire BEFORE the
    chunked-prefill loop runs (capturing from the cache state at
    start of ``generate_step``).

    Fires when the cache state at start of this turn IS the anchor
    state we want to persist — i.e. the latest-user-turn marker is
    at or before the current cache offset. Two situations match:

      * **Equality** (``initial == snapshot``): typical OWUI tool-
        continuation steady state. The user-turn marker hasn't
        moved across multiple chat-completion calls, and the prior
        call already persisted at exactly that anchor.

      * **Strict-greater** (``initial > snapshot``): degenerate
        transient where a prior call's fallback advanced the cache
        past the anchor we'd ideally want. We can't go back to the
        original anchor (SWA ring may have wrapped past it), so we
        capture at ``initial`` as best-available.

    The in-loop capture won't fire in either case because
    ``_classify_snapshot_action`` returns ``"skip"`` once
    ``cumulative_offset > snapshot_at_offset``, which happens after
    the first chunk. Cold-start (``prompt_cache_present=False``) is
    excluded — there's no live cache state to capture.
    """
    if snapshot_at_offset is None:
        return False
    if not prompt_cache_present:
        return False
    return initial_cache_offset >= snapshot_at_offset


def _adjust_chunk_for_snapshot_landing(
    cumulative_offset: int,
    n_to_process: int,
    snapshot_at_offset: Optional[int],
    snapshot_done: bool,
) -> int:
    """Shrink ``n_to_process`` so the chunked-prefill loop lands EXACTLY
    on ``snapshot_at_offset`` when the about-to-process chunk would
    otherwise cross it. No-op when there's no target, the target was
    already captured, or the chunk doesn't cross the target.

    Pure function — the boundary-alignment math is unit-tested without
    driving the model. The ``> snapshot_at_offset`` (strict inequality)
    is deliberate: if the chunk would land EXACTLY on the target with no
    shrink, no adjustment is needed.
    """
    if snapshot_at_offset is None or snapshot_done:
        return n_to_process
    if (
        cumulative_offset < snapshot_at_offset
        and cumulative_offset + n_to_process > snapshot_at_offset
    ):
        return snapshot_at_offset - cumulative_offset
    return n_to_process


def _classify_snapshot_action(
    cumulative_offset: int,
    snapshot_at_offset: Optional[int],
    snapshot_done: bool,
) -> str:
    """At a chunked-prefill chunk boundary, classify what to do with
    the rotating-layer snapshot. Returns one of:

      * ``"skip"`` — no target set, target already captured, or we
        overshot the target without a usable boundary on this chunk.
      * ``"capture_and_finalize"`` — chunk landed EXACTLY on the
        target offset. Capture and stop scanning further boundaries.
      * ``"capture_as_fallback"`` — chunk ended at an offset before
        the target. Capture as the best-available approximation,
        replacing any prior fallback so the latest (closest-to-target)
        wins. Don't finalize — a later iteration may land closer or
        on-target.

    The fallback path matters when ``snapshot_at_offset`` can't be hit
    exactly during chunked prefill (BPE context-sensitivity makes the
    helper's prefix tokenization disagree by a few tokens with the
    prefill's cumulative tally).
    """
    if snapshot_at_offset is None or snapshot_done:
        return "skip"
    if cumulative_offset == snapshot_at_offset:
        return "capture_and_finalize"
    if cumulative_offset < snapshot_at_offset:
        return "capture_as_fallback"
    return "skip"


def _compute_anchor_before_latest_user_offset(
    formatted_prompt: str,
    tokenizer,
) -> Optional[int]:
    """Find the token offset just before the LATEST user-turn-open marker
    in ``formatted_prompt``. Returns None if no known user-turn marker
    is present.

    The asymmetric-rendering cache path uses this offset as the anchor:
    the cache is persisted holding tokens [0, offset), so the next
    request's prompt can re-render the latest user message in any
    shape (e.g. OpenWebUI's RAG ``<context>`` wrapping) without
    triggering a backward trim. The last user message itself is
    re-prefilled forward on every turn.

    Per-template markers come from ``prompt_utils.USER_TURN_OPEN_MARKERS``;
    we scan all of them and pick the LAST occurrence of ANY marker. The
    character position of that marker becomes the anchor's substring
    boundary; we re-tokenize just the prefix and return its token count.
    """
    from ..prompt_provenance import encode_prompt_ids, trusted_view
    from ..prompt_utils import USER_TURN_OPEN_MARKERS

    # Fork (C461): search the template's markers only (payload masked, same
    # length), and count the prefix with the served encoder, so a quoted
    # `<|im_start|>user\n` neither moves the anchor nor miscounts it.
    scan = trusted_view(formatted_prompt)
    last_pos = -1
    for marker in USER_TURN_OPEN_MARKERS:
        idx = scan.rfind(marker)
        if idx > last_pos:
            last_pos = idx
    if last_pos < 0:
        return None

    prefix = formatted_prompt[:last_pos]

    try:
        # Retried past pyo3's transient "Already borrowed" (M48 live find,
        # 2026-09-28: this exact call raised it on the GPU thread while the
        # HTTP thread tokenised the next request; the request 500'd).
        prefix_ids = encode_prompt_ids(tokenizer, prefix)
    except TypeError:
        # Some tokenizers (e.g. SentencePiece-only) don't accept
        # ``add_special_tokens``; fall back to plain encode.
        prefix_ids = tokenizer.encode(prefix)
    return len(prefix_ids)


def _capture_rotating_layers_for_snapshot(cache_list, capture_fn):
    """Walk a flat cache list and snapshot every rotating layer.

    Returns a list of ``RotatingKVSnapshot`` objects (one per rotating
    layer found). Each snapshot records its ``layer_index`` so the
    restore path can match it back to the same position.
    """
    snapshots = []
    for idx, c in enumerate(cache_list):
        if _is_rotating_kv_layer(c):
            snapshots.append(capture_fn(c, idx))
    return snapshots


def _restore_rotating_layers_from_snapshots(cache_list, snapshots) -> None:
    """Restore each snapshot back into its corresponding live layer."""
    from ..snapshot import restore_rotating

    by_idx = {s.layer_index: s for s in snapshots}
    for idx, c in enumerate(cache_list):
        snap = by_idx.get(idx)
        if snap is not None and _is_rotating_kv_layer(c):
            restore_rotating(c, snap)


def _capture_arrays_layers_for_snapshot(cache_list):
    """Walk a flat cache list and snapshot every ``ArraysCache`` layer.

    Returns a list aligned positionally with ``cache_list``: ``None`` for
    non-ArraysCache layers, ``list(c.state)`` (refcount-cheap copy of the
    layer's state list) for ArraysCache layers. Returns an empty list if
    no ArraysCache layers are present (pure-attention model — caller
    skips the restore step entirely).

    Used by the asymmetric-rendering anchor path on hybrid topologies
    (Qwen 3.5/3.6 GatedDeltaNet, Mamba) where recurrent (``ArraysCache``)
    state needs to be preserved at the before-latest-user boundary.
    """
    from mlx_vlm.models.cache import ArraysCache

    snapshots = []
    any_arrays = False
    for c in cache_list:
        if isinstance(c, ArraysCache):
            snapshots.append(list(c.state))
            any_arrays = True
        else:
            snapshots.append(None)
    return snapshots if any_arrays else []


def _restore_arrays_layers_from_snapshots(cache_list, snapshots) -> None:
    """Restore captured ``ArraysCache`` state back onto the live layers.

    Snapshots align positionally with ``cache_list`` — None entries
    correspond to non-ArraysCache layers (skipped). No-op when
    ``snapshots`` is empty (pure-attention model).
    """
    if not snapshots:
        return
    from mlx_vlm.models.cache import ArraysCache

    for c, s in zip(cache_list, snapshots):
        if s is not None and isinstance(c, ArraysCache):
            # COPY: ``ArraysCache.state`` returns the live list and the model
            # writes into it element-wise (``cache[i] = new``), so assigning the
            # captured list itself would let the next forward mutate the
            # snapshot (M48 review: a failed canonical prefill then restored a
            # half-overwritten prompt-end state).
            c.state = list(s)


def _capture_anchor_state(
    prompt_cache,
    offset: int,
    rotating_capture: Optional[List[Any]],
    arrays_capture: Optional[List[Optional[List[mx.array]]]],
    anchor_offset_list: Optional[List[int]],
) -> None:
    """Capture all three side-channels for an asymmetric-anchor landing:
    rotating-layer snapshots, ArraysCache snapshots, and the offset marker.

    Used at two sites: pre-prefill (cache state at start of generate_step)
    and in-loop (chunk boundary at or before ``snapshot_at_offset``).

    Each list is cleared before populating so latest-wins semantics hold
    across multiple in-loop calls (an exact landing replaces a prior
    fallback). ``None`` for any list means "this side-channel is not active
    for this request".
    """
    from ..snapshot import capture_rotating

    if rotating_capture is not None:
        captured_rot = _capture_rotating_layers_for_snapshot(
            prompt_cache, capture_rotating
        )
        if captured_rot:
            rotating_capture.clear()
            rotating_capture.extend(captured_rot)

    if arrays_capture is not None:
        captured_arr = _capture_arrays_layers_for_snapshot(prompt_cache)
        if captured_arr:
            arrays_capture.clear()
            arrays_capture.extend(captured_arr)

    if anchor_offset_list is not None:
        anchor_offset_list.clear()
        anchor_offset_list.append(offset)


def _retire_asymmetric_session(
    prompt_cache_state,
    tracked_cache,
    full_input_ids_list,
    *,
    anchor_rotating,
    anchor_arrays,
    anchor_offset,
    prompt_end_rotating,
    prompt_end_arrays,
    prompt_end_offset,
    canonical_ids,
    canonical_prefill,
    boundary=None,
    anchor_target=None,
    video_timing: tuple[float, ...] = (),
) -> int:
    """Fork (M48): retire an asymmetric-rendering session at prompt end, in
    canonical form. Returns the retired offset, or None when the session had to
    be dropped (rotating layout changed after capture).

    Steps: (1) restore the prompt-end snapshot (rotating + DeltaNet) and trim the
    KV layers to prompt_end; (2) drop ring entries past this request's divergence
    from the previously stored ids, then record the before-user anchor states in
    the ring (monotonic: anchor < prompt_end); (3) if ``canonical_ids`` is given,
    ``canonical_prefill(canonical_ids)`` extends the live cache by exactly those
    tokens — on any exception the prompt-end state is restored again and the
    canonical part is dropped; (4) ``prompt_cache_state.update`` stores the ids
    and captures the ring entry at the retired offset.
    """
    prompt_end = int(prompt_end_offset[0])
    ids = list(full_input_ids_list)
    if boundary is None:
        boundary = len(ids)
    if prompt_end != boundary or boundary > len(ids):
        # The captured offset must BE the planned boundary and the boundary must
        # index the prompt ids; anything else (e.g. media token expansion) means
        # ids and cache positions no longer correspond and no consistent session
        # can be published (P4).
        raise ValueError(
            f"prompt-end retention: captured offset {prompt_end} != boundary {boundary} "
            f"(prompt length {len(ids)})"
        )
    ids = ids[:boundary]

    def _restore_prompt_end():
        _restore_rotating_layers_from_snapshots(tracked_cache, prompt_end_rotating)
        _restore_arrays_layers_from_snapshots(tracked_cache, prompt_end_arrays)
        for c in tracked_cache:
            if not _is_rotating_kv_layer(c):
                _trim_cache(c, prompt_end)

    try:
        _restore_prompt_end()
    except TypeError as e:
        # Rotating layout changed after capture (MTP buffers SWA layers): the
        # snapshot cannot describe the live layer. Drop the session rather than
        # publish a cache whose ring metadata is wrong (P2).
        logger.warning(
            "Prompt-end retention: cannot restore prompt-end state (%s); "
            "session dropped.",
            e,
        )
        prompt_cache_state.clear()
        return None

    ring = getattr(prompt_cache_state, "snapshot_ring", None)
    if ring is not None and ring.enabled:
        if prompt_cache_state.token_ids is not None:
            divergence = prompt_cache_state.find_prefix_length(
                ids, video_timing=video_timing
            )
            if divergence < len(prompt_cache_state.token_ids):
                ring.drop_after(divergence)
            # The cache now holds exactly ``ids``; record that so the final
            # ``update()`` sees a pure extension and keeps the entries below.
            prompt_cache_state.token_ids = list(ids)
        prompt_cache_state.video_timing = video_timing
        if anchor_offset and anchor_arrays:
            # Pin ONLY an exact landing on the latest user marker. The
            # pre-prefill capture at the live cache offset (marker behind the
            # cache) is a best-available fallback, not the user anchor; pinning
            # it would evict the real one on repeated continuations (P10).
            exact = anchor_target is None or int(anchor_offset[0]) == int(anchor_target)
            ring.capture_states(int(anchor_offset[0]), anchor_arrays, pinned=exact)
        # prompt_end entry: a diverging assistant echo rewinds here (A1).
        ring.capture_states(prompt_end, prompt_end_arrays)

    retired = prompt_end
    stored = ids
    if canonical_ids:
        canonical = [int(t) for t in canonical_ids]
        try:
            canonical_prefill(canonical)
            retired = prompt_end + len(canonical)
            stored = ids + canonical
            logger.debug(
                "Prompt-end retention: canonical assistant turn prefilled "
                "(%d tokens); retiring at %d.",
                len(canonical),
                retired,
            )
        except Exception as e:  # never lose the session over the optional part
            logger.warning(
                "Prompt-end retention: canonical prefill failed (%s: %s); "
                "retiring at prompt_end %d.",
                type(e).__name__,
                e,
                prompt_end,
            )
            _restore_prompt_end()
            retired, stored = prompt_end, ids
    prompt_cache_state.update(stored, tracked_cache, video_timing=video_timing)
    return retired


def _rotating_post_gen_trim_safe(entries, target_len) -> bool:
    """Strict variant of ``_rotating_rewind_safe`` for the *post-generation*
    cache trim path.

    ``_rotating_rewind_safe`` only flags as unsafe the case where the trim
    target sits below the oldest-still-valid logical position
    (``offset - max_size``). That's correct for forward extension after a
    small backward trim — newly-prefilled tokens overwrite the slots near
    the trim point and the wraparound resolves itself.

    The post-gen trim is different: we trim AT the moment of persisting,
    before any further writes. If the ring buffer wrapped during generation
    (``offset > max_size``), the ring is no longer a coherent representation
    of the prefix [0, target_len), and the next request's attention will
    read garbage K/V from the misaligned slots. Empirically: Gemma 4 26B
    8-bit produced repetition loops on turn 2 when the lenient check passed
    but the strict invariant was violated.

    The strictly-safe condition is: the ring never wrapped at all
    (``offset <= max_size``).

    SUPERSEDED -- do not wire this into the post-generation path.
    ------------------------------------------------------------
    This helper has no production caller by design, and adding one would be a
    pessimization, not a fix. It predates the mid-prefill snapshot primitive,
    which solves the same problem strictly better:

      * The old plan was "if the ring wrapped, refuse to trim, persist the full
        end-of-asst state, and let the next request's rewind guard force a full
        re-prefill." Correct, but it gives up all prefix reuse.
      * The snapshot path instead captures rotating-layer state EXACTLY at the
        anchor offset *during* chunked prefill, so post-gen never has to trim a
        rotating layer at all -- it restores one. ``dispatch.py``'s asymmetric
        branch does that and trims only non-rotating layers; the symmetric
        branch does not trim.

    Wiring this in would reject the asymmetric anchoring path almost always: at
    the anchor offset the ring is typically already wrapped (Gemma 4's
    ``max_size`` is 1024, so any non-trivial conversation wraps well before the
    anchor), which is exactly the case the snapshot machinery was built to make
    reusable. The tests below are kept because they document the real SWA
    invariant -- the "repetition loops on turn 2" incident above -- not because
    the function is on a live path.
    """
    for c in entries:
        if hasattr(c, "caches"):
            if not _rotating_post_gen_trim_safe(c.caches, target_len):
                return False
            continue
        if isinstance(c, (list, tuple)):
            if not _rotating_post_gen_trim_safe(c, target_len):
                return False
            continue

        # Buffered/chunked rings evict by advancing start_position; a non-zero
        # watermark means the ring has already lost early tokens, which is the
        # same "not strictly safe" condition as a wrapped offset.
        start_position = getattr(c, "start_position", None)
        if start_position is not None and int(start_position) > 0:
            return False

        if _is_rotating_kv_layer(c):
            offset = int(c.offset.item() if hasattr(c.offset, "item") else c.offset)
            max_size = getattr(c, "max_size", None)
            if max_size is not None and offset > max_size:
                return False
    return True


def _has_non_trimmable(entries) -> bool:
    """Return True if any cache in ``entries`` (recursing into nested
    ``.caches`` and list/tuple containers) reports ``is_trimmable() ==
    False``.

    Hybrid models (Qwen 3.5/3.6 GatedDeltaNet via ``ArraysCache``,
    Mamba-style hybrids) advance recurrent state monotonically with no
    rewind primitive. ``_trim_cache`` only handles caches with an
    ``offset`` attribute, so non-trimmable layers would silently retain
    state past the rewind point. Callers use this signal to gate
    snapshot-restore-or-full-re-prefill.
    """
    for c in entries:
        if hasattr(c, "is_trimmable") and not c.is_trimmable():
            return True
        if hasattr(c, "caches"):
            if _has_non_trimmable(c.caches):
                return True
        elif isinstance(c, (list, tuple)):
            if _has_non_trimmable(c):
                return True
    return False


def _restore_deltanet_state(entries, snapshot_states) -> None:
    """Restore non-trimmable cache state from a snapshot list. The
    snapshot list aligns positionally with ``entries`` — None entries
    correspond to trimmable (KV) layers and are skipped here.
    """
    from mlx_vlm.models.cache import ArraysCache

    for c, s in zip(entries, snapshot_states):
        if s is not None and isinstance(c, ArraysCache):
            # COPY (M48 review): the ring keeps this list; the model writes into
            # ``c.state`` element-wise, so aliasing would corrupt the ring entry
            # the moment generation resumes after a rewind.
            c.state = list(s)


def __getattr__(name):
    """Backward-compat shim: ``generation_stream`` resolves lazily to the
    calling thread's stream rather than a frozen module-level singleton.
    """
    if name == "generation_stream":
        return _get_generation_stream()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
