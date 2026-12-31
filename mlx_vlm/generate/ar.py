from __future__ import annotations

import contextlib
import copy
import functools
import logging
import os
import sys
import time
import warnings
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from tqdm import tqdm

from .. import apc as _apc
from .. import prefill_profile  # Fork (M57): env-gated prefill profiler
from .._generation_stream import generation_stream_scope, on_generation_stream
from ..apc_serial import (
    process_peak_memory_gb as _process_peak_memory_gb,  # Fork (M87 s1): the process high-water accumulator
)
from ..kv_quant import from_legacy as kv_quant_from_legacy
from ..kv_quant import kv_bits_for_model
from ..models import cache
from ..models.epicache import EpiCacheKVCache  # Fork: EpiCache is fork-only
from ..prompt_utils import apply_chat_template
from ..sample_utils import apply_min_p  # Fork: deployed seeded sampler filter chain
from ..sample_utils import apply_top_p  # Fork: deployed seeded sampler filter chain
from ..sample_utils import (  # Fork: isort regrouping around the fork's sampler imports
    apply_p_less,
    apply_top_k,
    apply_top_n_sigma,
    apply_typical_p,
    clamp_temperature,
    greedy_argmax,
    make_logits_processors,
    make_sampler,
)
from ..sample_utils import (
    top_p_sampling as top_p_sampling,  # Fork: explicit compatibility re-export
)
from ..speculative.common import (
    SPECULATION_FALLBACKS as SPECULATION_FALLBACKS,  # Fork (P369): fallback counter
)
from ..speculative.utils import (
    SpeculativePrefill,
    make_speculative_batch,
    make_speculative_prompt_cache,
    run_speculative_rounds,
    run_speculative_server_rounds,
    speculative_hidden_state,
    speculative_prefill_kwargs,
)
from ..turboquant import (  # Fork: size packed storage on first prefill.
    BatchTurboQuantKVCache,
    TurboQuantKVCache,
    turboquant_enabled,
)
from ..utils import group_images_by_shape, prepare_inputs, should_add_special_tokens
from .common import (  # Fork: the 5e9b9503 engine port's own helpers
    DEFAULT_COMPLETION_BATCH_SIZE,
    DEFAULT_KV_GROUP_SIZE,
    DEFAULT_KV_QUANT_SCHEME,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_P,
    DEFAULT_PREFILL_BATCH_SIZE,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_QUANTIZED_KV_START,
    DEFAULT_REPETITION_CONTEXT_SIZE,
    _adjust_chunk_for_snapshot_landing,
    _capture_anchor_state,
    _chunked_prefill_enabled,
    _classify_snapshot_action,
    _default_prefill_step_size_for_offload,
    _first_kv_offset,
    _get_generation_stream,
    _should_capture_anchor_pre_prefill,
    maybe_preallocate_kv_cache,
    maybe_quantize_kv_cache,
    resolve_sampling_defaults,
    validate_pixel_limits,
    wired_limit,
)
from .types import GenerateKwargs, ProcessorLike, Unpack

# Fork: the logger name is namespaceable via MLX_VLM_LOG_NAME so an embedding host
# can route our records; upstream hard-codes "mlx_vlm.generate".
logger = logging.getLogger(f"{os.environ.get('MLX_VLM_LOG_NAME', 'mlx_vlm')}.generate")

DEFAULT_TOP_N_SIGMA = 0.0
DEFAULT_CACHE_EVAL_INTERVAL = 50


def _get_batch_cache_eval_interval() -> int:
    raw = os.environ.get("MLX_VLM_BATCH_CACHE_EVAL_INTERVAL")
    if raw is None:
        return DEFAULT_CACHE_EVAL_INTERVAL
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Ignoring invalid MLX_VLM_BATCH_CACHE_EVAL_INTERVAL=%r", raw)
        return DEFAULT_CACHE_EVAL_INTERVAL


def _prepare_image_prefill(model, input_ids, prefill_kwargs, left_padding=None):
    """Set the forward's modality hint and return image spans in padded batch columns."""
    token = getattr(model, "bidirectional_image_token_id", None)
    if not isinstance(token, int):
        return ()
    rows = input_ids.tolist() if isinstance(input_ids, mx.array) else input_ids
    spans = []
    for i, row in enumerate(rows):
        pad = left_padding[i] if left_padding is not None else 0
        for start, end in _apc.media_token_spans(row, {token}):
            spans.append((pad + start, pad + end))
    prefill_kwargs["has_image_tokens"] = bool(spans)
    return spans


def _can_split_prefill(spans, column):
    return not any(start < column < end for start, end in spans)


def _position_seed(seed: int, row_id: int, position: int) -> int:
    x = (int(seed) ^ 0x9E3779B9) & 0xFFFFFFFF
    x = (x + (int(row_id) + 1) * 0x85EBCA6B) & 0xFFFFFFFF
    x = (x ^ ((int(position) + 1) * 0xC2B2AE35)) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    return int(x & 0xFFFFFFFF)


def _position_keys(
    seeds: Union[int, List[int]], row_ids: List[int], positions: List[int]
) -> mx.array:
    # Fork (O30): ``seeds`` may be a single value broadcast across every row
    # (the original, still-default behavior — one shared seed for the whole
    # call) or a per-row list, so continuous batching can key each row's draw
    # by ITS OWN declared seed instead of the batch's first request's seed.
    seed_seq = seeds if isinstance(seeds, (list, tuple)) else [seeds] * len(row_ids)
    return mx.stack(
        [
            mx.random.key(_position_seed(seed, row, pos))
            for seed, row, pos in zip(seed_seq, row_ids, positions)
        ]
    )


class _PositionedTargetSampler:
    # Fork (C26/O30): retain the deployed top_p -> min_p -> top_k filter
    # order and per-request seeds. Server generation imports this shared class.
    # _filter supersedes upstream's temperature-scaled _sample_top_p_one.
    """Sampler with stateless target draws keyed by generated-token position.

    Applies top_p / min_p / top_k filtering on the full [B, vocab] batch, then
    draws per row with a position-keyed RNG so draws are reproducible by
    (seed, row_id, position) and invariant to how rows are grouped into batches.
    """

    def __init__(
        self,
        *,
        temperature: float,
        top_p: float,
        seed: Optional[int],
        top_k: int = 0,
        min_p: float = 0.0,
        top_n_sigma: float = 0.0,
        p_less: bool = False,
        typical_p: float = 1.0,
    ):
        self.top_n_sigma, self.p_less, self.typical_p = top_n_sigma, p_less, typical_p
        self.temperature = clamp_temperature(float(temperature))
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.min_p = float(min_p)
        # 0 mirrors dispatch.DEFAULT_SEED, which cannot be imported here
        # (dispatch imports this module).
        self.seed = 0 if seed is None else int(seed)

    def _apply_filters(self, logprobs: mx.array) -> mx.array:
        # Fork: apply every filter that is set, in the order of make_sampler.
        if self.top_n_sigma > 0.0:
            logprobs = apply_top_n_sigma(logprobs, self.top_n_sigma)
        if self.p_less:
            logprobs = apply_p_less(logprobs, self.temperature)
        if 0.0 < self.typical_p < 1.0:
            logprobs = apply_typical_p(logprobs, self.typical_p)
        return logprobs

    def _filter(self, logprobs: mx.array) -> mx.array:
        # Fork: preserve the deployed dtype/order for ordinary positioned samples.
        has_mode = self.top_n_sigma > 0.0 or self.p_less or 0.0 < self.typical_p < 1.0
        if has_mode:
            logprobs = self._apply_filters(logprobs)
        # No active filter -> return unchanged so the default path stays
        # byte-identical to a plain categorical draw.
        if not (0.0 < self.top_p < 1.0 or self.min_p != 0.0 or self.top_k > 0):
            return logprobs
        if logprobs.dtype == mx.bfloat16 and not has_mode:
            logprobs = logprobs.astype(mx.float32)
        if 0.0 < self.top_p < 1.0:
            logprobs = apply_top_p(logprobs, self.top_p)
        if self.min_p != 0.0:
            logprobs = apply_min_p(logprobs, self.min_p)
        if self.top_k > 0:
            logprobs = self._apply_top_k(logprobs)
        return logprobs

    def _apply_top_k(self, logprobs: mx.array) -> mx.array:
        return apply_top_k(logprobs, self.top_k) if self.top_k > 0 else logprobs

    def __call__(self, logprobs: mx.array) -> mx.array:
        return mx.random.categorical(self._filter(logprobs) * (1 / self.temperature))

    def sample_target(
        self,
        logprobs: mx.array,
        *,
        row_ids: List[int],
        positions: List[int],
        seeds: Optional[List[int]] = None,
    ) -> mx.array:
        if logprobs.shape[0] != len(row_ids) or len(row_ids) != len(positions):
            raise ValueError("row_ids and positions must match logprobs batch size.")
        if seeds is not None and len(seeds) != len(row_ids):
            raise ValueError("seeds must match logprobs batch size.")
        # Fork (O30): an explicit per-row seeds= overrides self.seed row by
        # row, so continuous batching can key each row's draw by its own
        # request's declared seed. Omitting it (the default) reproduces the
        # prior single-shared-seed behavior byte-for-byte.
        keys = _position_keys(self.seed if seeds is None else seeds, row_ids, positions)
        logprobs = self._filter(logprobs)
        return mx.vmap(self._sample_one, in_axes=(0, 0))(logprobs, keys)

    def sample_proposal(
        self,
        logprobs: mx.array,
        *,
        row_ids: List[int],
        positions: List[int],
    ) -> mx.array:
        keys = _position_keys(self.seed ^ 0x0DFA5202, row_ids, positions)
        return mx.vmap(self._sample_one, in_axes=(0, 0))(logprobs, keys)

    def _sample_one(self, logprobs: mx.array, key: mx.array) -> mx.array:
        return mx.random.categorical(logprobs * (1 / self.temperature), key=key)


def _generate_module_override(name: str, fallback):
    generate_module = sys.modules.get("mlx_vlm.generate")
    return getattr(generate_module, name, fallback) if generate_module else fallback


def normalize_resize_shape(values):
    if values is None:
        return None
    if not (
        not isinstance(values, (str, bytes))
        and len(values) in (1, 2)
        and all(type(value) is int for value in values)
    ):
        raise ValueError("resize_shape must contain 1 or 2 integers")
    return (values[0], values[0]) if len(values) == 1 else tuple(values)


# Fork: suffix decoding is grammar-blind, so structured output falls back to plain
# decode rather than letting the drafter propose tokens the grammar will reject
# (863441c9). Upstream has no suffix drafter.
def _suffix_structured_fallback(
    draft_kind, logits_processors, processors=None, *, repetition_penalty=None
) -> bool:
    """Whether to skip speculation and decode plainly for this request.

    Drafter-free suffix decoding can't apply *any* logits processor — the verify
    samples raw target logits over a whole draft block at once (and the miss path
    samples raw per-token logits), never applying the (stateful) processors — so
    when ANY processor is active we fall back to plain autoregressive decode,
    which applies them correctly. This covers two cases:

      * structured output (``response_format`` / explicit ``logits_processors``):
        the grammar mask is stateful and a block verify can't enforce it; and
      * sampling penalties (repetition / presence / frequency / ``logit_bias``):
        these are stateful over the recent token history and would otherwise be
        silently dropped on the speculative path, changing the distribution.

    ``processors`` is the fully-built processor list (penalties + bias + explicit
    ``logits_processors``); when supplied it is the authoritative signal. The
    two-arg form (``logits_processors`` only) is kept for backward compatibility.
    An n-gram drafter is grammar-blind anyway, so there's no speedup to lose.

    mtp joined the inline speculative path in O40 and its round loop is
    processor-blind the same way (``run_speculative_rounds`` never applies
    them), so it is gated here identically — the name predates that. Without
    this, an inline mtp request with an active penalty SPECULATED and silently
    dropped the penalty's effect on the distribution. Batched-only drafter
    kinds (eagle3/dflash) are unaffected here (gated elsewhere).
    """
    if draft_kind not in ("suffix", "mtp"):
        return False
    # Fork: an explicitly requested unit penalty used to select plain decode.
    # Preserve that route when the new no-op filter removes its processor.
    if processors or repetition_penalty == 1.0:
        return True
    return bool(logits_processors)


# Fork (M87 s1): the rows one decode / verify step writes on the serial path, so
# its working set is charged against the APC memory threshold before decode.
def _serial_decode_rows(draft_model, draft_kind, draft_block_size) -> int:
    """Rows of KV staged by one decode step (1) or one speculative verify block.

    MTP mirrors ``_buffer_mtp_target_cache``: the verify block (bonus plus the
    drafted tokens) and the rotating layers' widened buffer, whichever is larger.
    """
    if draft_model is None:
        return 1
    config = getattr(draft_model, "config", None)
    configured = int(getattr(config, "block_size", None) or draft_block_size or 1)
    block = max(configured, int(draft_block_size or configured))
    if draft_kind == "mtp":
        return max(block + 1, 32, min(128, block * 8))
    if draft_kind == "suffix":
        block = max(block, int(getattr(draft_model, "max_draft", None) or 0))
    return block + 1


# Fork (M87 s1, C462): the tokens one verify block feeds the target, which is
# what each gated-delta layer's speculative transaction retains states for.
def _serial_verify_rows(draft_model, draft_kind, draft_block_size) -> int:
    """Tokens of one speculative verify block (1 without a drafter).

    MTP verifies the bonus plus ``block - 1`` drafts (``draft_block`` returns
    ``block_size - 1`` tokens; ``_mtp_next_block_size`` never exceeds the
    larger of the configured and requested totals); other kinds are bounded
    by ``block + 1``.
    """
    if draft_model is None:
        return 1
    config = getattr(draft_model, "config", None)
    configured = int(getattr(config, "block_size", None) or draft_block_size or 1)
    block = max(configured, int(draft_block_size or configured))
    if draft_kind == "suffix":
        block = max(block, int(getattr(draft_model, "max_draft", None) or 0))
    return block if draft_kind == "mtp" else block + 1


@on_generation_stream
def generate_step(
    input_ids: mx.array,
    model: nn.Module,
    pixel_values,
    mask,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
    repetition_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE,
    presence_penalty: Optional[float] = None,
    presence_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE,
    frequency_penalty: Optional[float] = None,
    frequency_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE,
    top_p: Optional[float] = None,
    min_p: float = DEFAULT_MIN_P,
    top_k: Optional[int] = None,
    top_n_sigma: float = DEFAULT_TOP_N_SIGMA,
    p_less: bool = False,
    typical_p: float = 1.0,
    logit_bias: Optional[Dict[int, float]] = None,
    prompt_cache: Optional[List[Any]] = None,
    max_kv_size: Optional[int] = None,
    kv_bits: Optional[float] = None,
    kv_key_bits: Optional[float] = None,
    kv_value_bits: Optional[float] = None,
    kv_key_scheme: Optional[str] = None,
    kv_value_scheme: Optional[str] = None,
    kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
    kv_quant_scheme: str = DEFAULT_KV_QUANT_SCHEME,
    quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
    kv_prealloc_tokens: Optional[int] = None,
    sampler: Optional[Callable[[mx.array], mx.array]] = None,
    logits_processors: Optional[List[Callable[[mx.array, mx.array], mx.array]]] = None,
    prefill_step_size: Optional[int] = DEFAULT_PREFILL_STEP_SIZE,
    draft_model: Optional[nn.Module] = None,
    draft_kind: str = "dflash",
    draft_block_size: Optional[int] = None,
    prompt_cache_checkpoint: Optional[Callable[[int, List[Any]], None]] = None,
    prompt_cache_checkpoint_len: Optional[int] = None,
    prompt_cache_checkpoint_lengths: Optional[List[int]] = None,
    seed: Optional[int] = None,
    verbose: bool = False,
    snapshot_at_offset: Optional[int] = None,
    rotating_snapshot_capture: Optional[List[Any]] = None,
    arrays_snapshot_capture: Optional[List[Optional[List[mx.array]]]] = None,
    anchor_capture_offset: Optional[List[int]] = None,
    prompt_end_rotating_capture: Optional[List[Any]] = None,
    prompt_end_arrays_capture: Optional[List[Optional[List[mx.array]]]] = None,
    prompt_end_offset: Optional[List[int]] = None,
    retain_at_offset: Optional[int] = None,
    **kwargs,
) -> Generator[Tuple[mx.array, mx.array], None, None]:
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        input_ids (mx.array): The input prompt token ids.
        model (nn.Module): The model to use for generation.
        pixel_values: The pixel values for vision models (optional).
        mask: The attention mask (optional).
        max_tokens (int): Maximum number of tokens to generate.
        temperature (float, optional): The temperature for sampling; 0 uses argmax.
          Unset sampling options use the checkpoint's generation_config.json,
          falling back to temperature=0.0, top_p=1.0, top_k=0. A checkpoint with
          do_sample=False defaults to greedy unless temperature is explicit.
        repetition_penalty (float, optional): The penalty factor for repeating
          tokens.
        repetition_context_size (int, optional): The number of tokens to
          consider for repetition penalty.
        presence_penalty (float, optional): Additive penalty for tokens that
          already appeared in recent generated context.
        presence_context_size (int, optional): The number of tokens to
          consider for presence penalty.
        frequency_penalty (float, optional): Additive penalty scaled by token
          frequency in recent generated context.
        frequency_context_size (int, optional): The number of tokens to
          consider for frequency penalty.
        top_p (float, optional): Nucleus sampling, higher means model considers
          more less likely words.
        min_p (float, optional): Minimum probability threshold relative to the
          highest-probability token.
        top_k (int, optional): Restrict sampling to the top-k tokens.
        logit_bias (dictionary, optional): Additive logit bias.
        prompt_cache (list, optional): Pre-existing KV cache for the prompt.
        max_kv_size (int, optional): Maximum KV cache size.
        kv_bits (float, optional): Number of bits for KV cache quantization.
        kv_group_size (int): Group size for uniform KV cache quantization.
        kv_quant_scheme (str): KV cache quantization backend.
        quantized_kv_start (int): Start index for quantized KV cache.
        kv_prealloc_tokens (int, optional): Pre-allocate every KV cache to this
          fixed token floor on first fill so generation never reallocs. Applied
          at cache creation for fp16 models (kv_bits is None) and after
          quantization for quantized models; must be <= max_kv_size.
        sampler (Callable[mx.array, mx.array], optional): A sampler for sampling a
          token from a vector of log probabilities.
        logits_processors (List[Callable[[mx.array, mx.array], mx.array]], optional):
          A list of functions that take tokens and logits and return the processed
          logits.
        prefill_step_size (int): Number of tokens to process per prefill step.
          Chunked prefill processes prompts in smaller chunks to reduce peak
          memory usage.
        draft_model (nn.Module, optional): A drafter for speculative decoding.
          When set, the decode loop is replaced by the drafter's speculative
          loop (e.g. DFlash block-diffusion). VLM prefill with image/audio
          is supported via the same ``get_input_embeddings`` path the normal
          decoder uses; decode itself is text-only. ``temperature`` and
          ``sampler`` are respected; ``logprobs`` is always ``None`` on the
          speculative path.
        draft_block_size (int, optional): Override the drafter's configured
          block size.

    Yields:
        Generator[Tuple[mx.array, mx.array], None, None]: A generator producing
          one token and a vector of log probabilities.
    """
    # Fork: upstream's decode loop plus the fork's KV pre-allocation
    # (kv_prealloc_tokens), EpiCache eviction hooks, the suffix drafter, APC
    # block/exact modes and the snapshot ring. The lazy `_get_generation_stream()`
    # replaces upstream's eager `generation_stream` so importing the package does
    # not create a Metal stream.

    serial_prefill_admission = kwargs.pop("_serial_prefill_admission", None)
    serial_whole_prefill_check = kwargs.pop("_serial_whole_prefill_check", None)
    whole_prefill_shape = None
    serial_cancelled = kwargs.pop("_serial_decode_cancelled", None)
    serial_decode_admission = kwargs.pop("_serial_decode_admission", None)  # M87 s1
    # Fork (M87 s1): called once, just before the first forward that writes the
    # prompt cache (the lease's first write), and once before the first decode /
    # verify operation (the ``decode`` window opens there).
    serial_first_write = kwargs.pop("_serial_first_write", None)
    serial_decode_begin = kwargs.pop("_serial_decode_begin", None)
    # Fork (M87 s2): ``(offset, cache, kind)``: the retention boundary's state
    # becomes a rewind point of the serial record where it is captured.
    serial_point_capture = kwargs.pop("_serial_point_capture", None)
    # Fork (M87 s2, scope 1): optional checkpoint targets that add no cut: each
    # is taken at the last stop the prefill makes at or before it.
    serial_optional_checkpoints = kwargs.pop("_serial_optional_checkpoints", None)
    # Fork (M87 s2, scope 10): the whole prompt's ids when a reused prefix
    # left only the new ones in ``input_ids``; the processors' history.
    penalty_history = kwargs.pop("_penalty_history", None)

    def _capture_prompt_end_point(offset):
        if serial_point_capture is not None:
            serial_point_capture(int(offset), prompt_cache, "prompt_end")

    def _mark_first_write():
        nonlocal serial_first_write
        if serial_first_write is not None:
            first_write, serial_first_write = serial_first_write, None
            first_write()

    serial_apc_warm_start = kwargs.pop("_serial_apc_warm_start", False)  # Fork
    serialize_kv_quantization = kwargs.pop("serialize_kv_quantization", False)
    kv_bits = kv_bits_for_model(model, kv_bits)
    quantize_cache_fn = functools.partial(
        _generate_module_override("maybe_quantize_kv_cache", maybe_quantize_kv_cache),
        quantized_kv_start=quantized_kv_start,
        kv_group_size=kv_group_size,
        kv_bits=kv_bits,
        kv_quant_scheme=kv_quant_scheme,
        max_kv_size=max_kv_size,
        serialize_kv_quantization=serialize_kv_quantization,
        kv_prealloc_tokens=kv_prealloc_tokens,
        kv_key_bits=kv_key_bits,
        kv_value_bits=kv_value_bits,
        kv_key_scheme=kv_key_scheme,
        kv_value_scheme=kv_value_scheme,
    )
    preallocate_cache_fn = functools.partial(
        _generate_module_override(
            "maybe_preallocate_kv_cache", maybe_preallocate_kv_cache
        ),
        kv_prealloc_tokens=kv_prealloc_tokens,
    )

    temperature, top_p, top_k = resolve_sampling_defaults(
        getattr(model, "config", None),
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    temperature = clamp_temperature(temperature)
    sampler_is_greedy = sampler is None and temperature == 0
    if sampler is None:
        # Fork (C26): the guard once also required min_p/top_k at defaults —
        # with every deployed profile setting top_k: 20 the seeded branch was
        # unreachable and request seeds were silently dropped. The sampler
        # carries every filter of make_sampler that a request can set.
        if seed is not None and temperature > 0:
            sampler = _PositionedTargetSampler(
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                top_k=top_k,
                min_p=min_p,
                top_n_sigma=top_n_sigma,
                p_less=p_less,
                typical_p=typical_p,
            )
        else:
            sampler = _generate_module_override("make_sampler", make_sampler)(
                temp=temperature,
                top_p=top_p,
                min_p=min_p,
                top_k=top_k,
                top_n_sigma=top_n_sigma,
                p_less=p_less,
                typical_p=typical_p,
            )

    processors = _generate_module_override(
        "make_logits_processors", make_logits_processors
    )(
        logit_bias,
        repetition_penalty,
        repetition_context_size,
        presence_penalty,
        presence_context_size,
        frequency_penalty,
        frequency_context_size,
    )
    built_in_processor_count = len(processors)
    if logits_processors is not None:
        processors.extend(logits_processors)

    y = input_ids
    # Processor history follows text IDs, independently of embedding chunks.
    # Visual prefixes can add embedding positions without corresponding IDs.
    tokens = input_ids.flatten()
    if processors and penalty_history is not None:
        # Fork (M87 s2, scope 10): built only when a processor reads it.
        tokens = mx.array(penalty_history, dtype=tokens.dtype)
    target_sample_position = 0

    thinking_budget_criteria = kwargs.pop("thinking_budget_criteria", None)
    # Fork (P369/M4): the caller's pure stop predicate, so inline MTP can cut a
    # block at the stop token before it commits; plain decoding ignores it.
    speculative_stop_check = kwargs.pop("speculative_stop_check", None)

    # Create the KV cache for generation
    if prompt_cache is None:
        prompt_cache = cache.make_prompt_cache(
            model.language_model,
            max_kv_size=max_kv_size,
        )
        if kv_bits is None and serial_prefill_admission is None:
            preallocate_cache_fn(
                prompt_cache
            )  # fp16 model: pre-alloc empty caches before prefill

    # Fork: measure the first real, bounded prefill allocation before full-cap
    # padding. The token states are consumed by this request and never replayed.
    deferred_floors = {}

    def cache_leaves(entries):
        for entry in entries:
            if isinstance(entry, (tuple, list)):
                yield from cache_leaves(entry)
            elif isinstance(entry, cache.CacheList):
                yield from cache_leaves(entry.caches)
            else:
                yield entry

    if serial_prefill_admission is not None:
        for entry in cache_leaves(prompt_cache):
            floor = getattr(entry, "prealloc_tokens", None)
            limit = entry.max_kv_size if isinstance(entry, TurboQuantKVCache) else None
            if floor or limit:
                deferred_floors[id(entry)] = (floor, limit)
                entry.prealloc_tokens = 0
                if limit:
                    entry.max_kv_size = None

    def update_prompt_cache():
        nonlocal serial_prefill_admission
        if serial_prefill_admission is None:
            quantize_cache_fn(prompt_cache)
            preallocate_cache_fn(prompt_cache)
            return

        # Packed measurement also has to precede its full-cap allocation,
        # including TurboQuant's separate max_kv_size allocation floor.
        quantize_cache_fn(prompt_cache, kv_prealloc_tokens=0, max_kv_size=None)
        mx.eval([entry.state for entry in prompt_cache])
        model_floor = max(
            (max(n or 0, m or 0) for n, m in deferred_floors.values()), default=0
        )
        serial_prefill_admission(
            prompt_cache, _first_kv_offset(prompt_cache), model_floor
        )
        serial_prefill_admission = None
        preallocate_cache_fn(prompt_cache)
        for entry in cache_leaves(prompt_cache):
            floor, limit = deferred_floors.get(id(entry), (None, None))
            if isinstance(entry, TurboQuantKVCache):
                entry.prealloc_tokens = kv_prealloc_tokens or floor
                entry.max_kv_size = max_kv_size or limit
            elif floor is not None and not kv_prealloc_tokens:
                entry.prealloc_tokens = floor
            if isinstance(entry, TurboQuantKVCache) or floor is not None:
                reserve = getattr(entry, "prefix_cache_reserve", None)
                if reserve is not None:
                    mx.eval(reserve(max(entry.prealloc_tokens or 0, limit or 0)))

    # Speculative decoding setup
    last_outputs = None
    # Full prompt token ids for drafter-free suffix decoding. Captured here,
    # before chunked prefill can slice ``input_ids`` down to the last token, so
    # the proposer indexes the whole prompt (including any cached prefix).
    suffix_prompt_token_ids = None
    # Fork (P369 round-4 F15): resolve the processor fallback BEFORE any speculative
    # prefill setup, so a request that will decode plainly asks for no drafter
    # captures and presents no drafter to the chunked-prefill / offload policies.
    if draft_model is not None and _suffix_structured_fallback(
        draft_kind, logits_processors, processors, repetition_penalty=repetition_penalty
    ):
        draft_model = None
    speculative_prefill = SpeculativePrefill(draft_kind, draft_model)
    speculative_prefill_capture_kwargs = {}
    if draft_model is not None:
        from ..speculative.drafters import validate_drafter_compatibility

        validate_drafter_compatibility(model, draft_model, draft_kind)
        if draft_kind == "suffix":
            # Drafter-free: no hidden/shared-KV/layer captures. The proposer is
            # a plain Python object, so it has no ``.config``. Capture the full
            # prompt token ids here, before chunked prefill can slice
            # ``input_ids`` down to the last token.
            suffix_prompt_token_ids = [int(t) for t in input_ids.reshape(-1).tolist()]
        else:
            # mtp / eagle3 / dflash: upstream's per-draft-kind prefill capture
            # kwargs, merged into ``step_kwargs`` below (not persisted on kwargs).
            speculative_prefill_capture_kwargs = speculative_prefill_kwargs(
                draft_kind, draft_model
            )
        # Reset stale mRoPE state from any previous generation.
        lm = model.language_model if hasattr(model, "language_model") else model
        if hasattr(lm, "_position_ids"):
            lm._position_ids = None
        if hasattr(lm, "_rope_deltas"):
            lm._rope_deltas = None

    def _step(y, inputs_embeds=None):
        nonlocal kwargs, last_outputs, target_sample_position

        step_kwargs = {
            **kwargs,
            **speculative_prefill_capture_kwargs,
            "logits_to_keep": 1,
        }

        with mx.stream(_get_generation_stream()):
            if "decoder_input_ids" in step_kwargs:
                outputs = model.language_model(
                    cache=prompt_cache,
                    **step_kwargs,
                )
            else:
                outputs = model.language_model(
                    y,
                    inputs_embeds=inputs_embeds,
                    cache=prompt_cache,
                    **step_kwargs,
                )

            last_outputs = outputs
            logits = outputs.logits[:, -1, :]
            if whole_prefill_shape is not None and serial_prefill_admission is not None:
                serial_whole_prefill_check(
                    whole_prefill_shape, prompt_cache, measured=True
                )
                # Finish the whole-input graph before allocating cache floors.
                mx.eval(logits)

            defer_request_processors = (
                serial_prefill_admission is not None
                and len(processors) > built_in_processor_count
            )
            early_processors = (
                processors[:built_in_processor_count]
                if defer_request_processors
                else processors
            )
            for processor in early_processors:
                logits = processor(tokens, logits)

            if defer_request_processors:
                # Finish the forward before reserving cache floors. Request
                # processors can advance state that a cold retry reuses.
                mx.eval(logits)
            update_prompt_cache()
            if defer_request_processors:
                mx.eval([entry.state for entry in prompt_cache])
                for processor in processors[built_in_processor_count:]:
                    logits = processor(tokens, logits)

            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            y = _sample_with_positions(
                sampler,
                logprobs,
                row_ids=[0] * logprobs.shape[0],
                positions=list(
                    range(
                        target_sample_position,
                        target_sample_position + logprobs.shape[0],
                    )
                ),
            )
            target_sample_position += logprobs.shape[0]

            if outputs.cross_attention_states is not None:
                kwargs = {"cross_attention_states": outputs.cross_attention_states}
            elif outputs.encoder_outputs is not None:
                kwargs = {"encoder_outputs": outputs.encoder_outputs}
            else:
                kwargs = {}

            return y, logprobs.squeeze(0) if logprobs.shape[0] == 1 else logprobs

    with mx.stream(_get_generation_stream()):
        # APC may supply position metadata computed from the complete prompt
        # before trimming to an uncached suffix. Embedding helpers see only the
        # suffix and may return local positions, so explicit caller metadata
        # must take precedence over their derived values.
        explicit_prompt_metadata = {
            key: kwargs[key]
            for key in ("position_ids", "rope_deltas")
            if kwargs.get(key) is not None
        }
        # Some embedding helpers need to distinguish a fresh prompt from
        # the uncached suffix of a prompt supplied with a raw KV cache.
        cache_kwargs = {}
        if getattr(model, "uses_prompt_cache_for_embeddings", False):
            cache_kwargs["prompt_cache"] = prompt_cache
        # Get input embeddings (handles both multimodal and text-only)
        # Fork (M57): text-only prompts may return lazy per-chunk embeddings.
        # Looked up on the TYPE: duck-typed/mock models never opt in by accident.
        _lazy_hook = getattr(type(model), "get_lazy_text_embeddings", None)
        embedding_output = (
            _lazy_hook(model, input_ids, pixel_values, mask=mask, **kwargs)
            if _lazy_hook is not None
            else None
        )
        if embedding_output is None:
            embedding_output = model.get_input_embeddings(
                input_ids, pixel_values, mask=mask, **cache_kwargs, **kwargs
            )

        inputs_embeds = embedding_output.inputs_embeds
        padding_mask = None
        if mask is not None and getattr(
            model.language_model, "uses_token_padding_mask", False
        ):
            padding_mask = mask[:, -inputs_embeds.shape[1] :]
            # Check once per prompt so unpadded chunks can use causal SDPA.
            if mx.all(padding_mask).item():
                padding_mask = None

        kwargs.update(
            {
                k: v
                for k, v in embedding_output.to_dict().items()
                if k != "inputs_embeds" and v is not None
            }
        )
        kwargs.update(explicit_prompt_metadata)
        image_spans = _prepare_image_prefill(model.language_model, input_ids, kwargs)
        policy_kwargs = kwargs
        if speculative_prefill_capture_kwargs:
            policy_kwargs = {**kwargs, **speculative_prefill_capture_kwargs}
        prefill_step_size = _default_prefill_step_size_for_offload(
            model, prefill_step_size, draft_model, DEFAULT_PREFILL_STEP_SIZE
        )
        if serial_prefill_admission is not None:
            prefill_step_size = min(
                prefill_step_size or DEFAULT_PREFILL_STEP_SIZE,
                DEFAULT_PREFILL_STEP_SIZE,
            )
        if prefill_step_size is not None and not _chunked_prefill_enabled(
            model,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            prompt_cache=prompt_cache,
            draft_model=draft_model,
            draft_kind=draft_kind,
            prefill_kwargs=policy_kwargs,
        ):
            prefill_step_size = None
        if (
            serial_prefill_admission is not None
            and prefill_step_size is None
            and inputs_embeds.shape[1] > DEFAULT_PREFILL_STEP_SIZE
        ):
            whole_prefill_shape = inputs_embeds.shape
        checkpoint_lengths = set(prompt_cache_checkpoint_lengths or [])
        if prompt_cache_checkpoint_len is not None:
            checkpoint_lengths.add(int(prompt_cache_checkpoint_len))
        checkpoint_lengths = sorted(
            int(n)
            for n in checkpoint_lengths
            if prompt_cache_checkpoint is not None
            and 0 < n < inputs_embeds.shape[1]
            and _can_split_prefill(image_spans, n)
        )
        # Fork (M87 s2): optional targets in prompt order; none splits a chunk.
        optional_lengths = sorted(
            int(n)
            for n in (serial_optional_checkpoints or ())
            if prompt_cache_checkpoint is not None and 0 < n < inputs_embeds.shape[1]
        )
        # Fork: only the final guarded checkpoint may split a warm serial
        # prefill. Optional targets use boundaries the model already reaches.
        checkpoint_cut_index = -1 if serial_apc_warm_start else 0
        # Cumulative offset of "tokens already in the cache": the prior turn's
        # cached tokens (if any) plus tokens processed so far in this prefill
        # loop. ``_first_kv_offset`` skips layers without ``.offset``
        # (``ArraysCache`` in Qwen 3.5/3.6 hybrid + Mamba-style models) and
        # reads any KV layer's offset — all KV layers advance in lockstep
        # during prefill, so any one is correct.
        initial_cache_offset = _first_kv_offset(prompt_cache)

        # Pre-prefill anchor capture: when the latest-user-turn marker is at
        # or before the current cache offset (typical for OWUI tool-
        # continuation calls), the live cache state at start of this turn IS
        # the anchor we want to persist. The in-loop capture won't fire at
        # this offset because ``cumulative_offset`` advances past
        # ``snapshot_at_offset`` on the first chunk.
        if _should_capture_anchor_pre_prefill(
            snapshot_at_offset=snapshot_at_offset,
            initial_cache_offset=initial_cache_offset,
            prompt_cache_present=bool(prompt_cache),
        ):
            _capture_anchor_state(
                prompt_cache,
                offset=initial_cache_offset,
                rotating_capture=rotating_snapshot_capture,
                arrays_capture=arrays_snapshot_capture,
                anchor_offset_list=anchor_capture_offset,
            )

        # Fork (M48): retention boundary capture target (absolute). None means
        # prompt end (captured after the final _step below). A boundary AT the
        # live cache offset is captured from the start state (one below it is
        # unreachable: dispatch drops the session on a hybrid cache); one
        # inside the prompt is landed exactly by the chunk loop; anything the
        # loop cannot reach stays uncaptured (dispatch takes the legacy path).
        retain_done = False
        prompt_end_abs = initial_cache_offset + int(inputs_embeds.shape[1])
        retain_target = (
            prompt_end_abs if retain_at_offset is None else int(retain_at_offset)
        )
        if (
            prompt_end_offset is not None
            and prompt_cache
            and retain_target < prompt_end_abs
            and retain_target == initial_cache_offset
        ):
            mx.eval([c.state for c in prompt_cache])
            _capture_anchor_state(
                prompt_cache,
                offset=initial_cache_offset,
                rotating_capture=prompt_end_rotating_capture,
                arrays_capture=prompt_end_arrays_capture,
                anchor_offset_list=prompt_end_offset,
            )
            _capture_prompt_end_point(initial_cache_offset)  # Fork (M87 s2)
            retain_done = True

        # Models requiring a single image prefill may still checkpoint at safe
        # boundaries. Leave the remaining suffix intact after the last checkpoint.
        checkpoint_only = (
            prefill_step_size is None and bool(image_spans) and draft_model is None
        )
        if (prefill_step_size is not None and inputs_embeds.shape[1] > 1) or (
            checkpoint_only and checkpoint_lengths
        ):
            # Chunked prefill with embeddings
            total_tokens = inputs_embeds.shape[1]
            processed_tokens = 0
            cumulative_offset = initial_cache_offset
            snapshot_done = False
            # Fork (M57): env-gated prefill component profiler; None when unset.
            _pp = prefill_profile.from_env()
            # Fork (M57): finalizing() flushes the profiler report on any exit.
            with (
                tqdm(
                    total=total_tokens, desc="Prefill", unit="tok", disable=not verbose
                ) as pbar,
                prefill_profile.finalizing(_pp),
            ):
                while inputs_embeds.shape[1] > 1:
                    if serial_cancelled is not None and serial_cancelled():
                        return
                    if checkpoint_only and not checkpoint_lengths:
                        break
                    n_to_process = min(
                        prefill_step_size or inputs_embeds.shape[1],
                        inputs_embeds.shape[1] - 1,
                    )
                    if checkpoint_lengths:
                        cut = checkpoint_lengths[checkpoint_cut_index]  # Fork
                        n_to_process = min(n_to_process, cut - processed_tokens)
                    # Asymmetric-rendering snapshot landing: shrink the chunk
                    # so it ends EXACTLY on ``snapshot_at_offset`` when
                    # crossing it. ``cumulative_offset`` is absolute (includes
                    # prior cached tokens), matching how ``snapshot_at_offset``
                    # is computed from the full rendered prompt.
                    n_to_process = _adjust_chunk_for_snapshot_landing(
                        cumulative_offset,
                        n_to_process,
                        snapshot_at_offset,
                        snapshot_done,
                    )
                    if prompt_end_offset is not None and retain_target < prompt_end_abs:
                        n_to_process = _adjust_chunk_for_snapshot_landing(
                            cumulative_offset, n_to_process, retain_target, retain_done
                        )
                    # Fork (M87 s2): targets this chunk passes without stopping
                    # are taken here, at the last stop at or before them.
                    passed = [
                        n
                        for n in optional_lengths
                        if n < processed_tokens + n_to_process
                    ]
                    if passed:
                        del optional_lengths[: len(passed)]
                        if cumulative_offset > 0:
                            prompt_cache_checkpoint(
                                processed_tokens, prompt_cache, passed
                            )
                    chunk_kwargs = {
                        **kwargs,
                        **speculative_prefill.kwargs,
                        "logits_to_keep": 1,
                    }
                    if padding_mask is not None:
                        chunk_kwargs["mask"] = padding_mask[:, :n_to_process]
                        padding_mask = padding_mask[:, n_to_process:]
                    if _pp is not None:  # Fork (M57): hidden capture => live
                        _pp.begin_chunk(
                            n_to_process,
                            live_terminal=chunk_kwargs.get("capture_layer_ids")
                            is not None
                            or bool(chunk_kwargs.get("return_hidden")),
                        )
                    _mark_first_write()  # Fork (M87 s1): this forward writes the cache
                    try:  # Fork (M57): handle is cleared even if the call raises
                        chunk_output = model.language_model(
                            inputs=input_ids[:, :n_to_process],
                            inputs_embeds=inputs_embeds[:, :n_to_process],
                            cache=prompt_cache,
                            n_to_process=n_to_process,
                            **chunk_kwargs,
                        )
                    finally:  # Fork (M57)
                        if _pp is not None:
                            _pp.clear_active()
                    if _pp is not None:  # Fork (M57): chunk output is dead
                        _pp.after_forward(prompt_cache)
                    speculative_prefill.append(chunk_output)
                    del chunk_output
                    if serial_cancelled is not None and serial_cancelled():
                        return
                    update_prompt_cache()
                    mx.eval([c.state for c in prompt_cache])
                    # EpiCache: after each prefill chunk, evict every budget-bounded
                    # full-attn cache back to its budget, so peak KV stays ~budget+chunk
                    # regardless of context length. No-op for plain caches (the attribute
                    # only exists on EpiCacheKVCache); cumulative_offset still tracks TRUE
                    # tokens (eviction shrinks the physical cache, not the sequence index).
                    for _c in prompt_cache:
                        _evict = getattr(_c, "evict_to_budget", None)
                        if _evict is not None:
                            _evict()
                    if _pp is not None:  # Fork (M57): state AFTER eviction
                        _pp.safe_mark("cache_post", [c.state for c in prompt_cache])
                    processed_tokens += n_to_process
                    cumulative_offset += n_to_process
                    # Fork: optional targets passed by an existing chunk have
                    # no state at their boundary; later targets remain eligible.
                    while (
                        checkpoint_lengths and checkpoint_lengths[0] < processed_tokens
                    ):
                        checkpoint_lengths.pop(0)
                    if checkpoint_lengths and processed_tokens == checkpoint_lengths[0]:
                        prompt_cache_checkpoint(processed_tokens, prompt_cache)
                        checkpoint_lengths.pop(0)
                    if optional_lengths and optional_lengths[0] == processed_tokens:
                        # Fork (M87 s2): a stop exactly at an optional target.
                        prompt_cache_checkpoint(
                            processed_tokens, prompt_cache, optional_lengths[:1]
                        )
                        optional_lengths.pop(0)

                    # Asymmetric-anchor snapshot decision per chunk boundary.
                    #   - "capture_and_finalize": exact target landed, capture
                    #     and stop scanning.
                    #   - "capture_as_fallback": pre-target chunk boundary,
                    #     capture as best-available; later iterations may
                    #     replace with a closer one.
                    action = _classify_snapshot_action(
                        cumulative_offset,
                        snapshot_at_offset,
                        snapshot_done,
                    )
                    if action != "skip":
                        _capture_anchor_state(
                            prompt_cache,
                            offset=cumulative_offset,
                            rotating_capture=rotating_snapshot_capture,
                            arrays_capture=arrays_snapshot_capture,
                            anchor_offset_list=anchor_capture_offset,
                        )
                        if action == "capture_and_finalize":
                            snapshot_done = True
                    if (
                        prompt_end_offset is not None
                        and not retain_done
                        and retain_target < prompt_end_abs
                        and cumulative_offset == retain_target
                    ):
                        mx.eval([c.state for c in prompt_cache])
                        _capture_anchor_state(
                            prompt_cache,
                            offset=cumulative_offset,
                            rotating_capture=prompt_end_rotating_capture,
                            arrays_capture=prompt_end_arrays_capture,
                            anchor_offset_list=prompt_end_offset,
                        )
                        _capture_prompt_end_point(cumulative_offset)  # Fork (M87 s2)
                        retain_done = True

                    inputs_embeds = inputs_embeds[:, n_to_process:]
                    input_ids = input_ids[:, n_to_process:]
                    if _pp is not None:  # Fork (M57)
                        _pp.safe_mark("other_fence")
                    mx.clear_cache()
                    if _pp is not None:  # Fork (M57)
                        _pp.safe_mark("clear_cache")
                        _pp.end_chunk(cumulative_offset)
                    pbar.update(n_to_process)

            if not checkpoint_only:
                input_ids = input_ids[:, -1:]

        if serial_cancelled is not None and serial_cancelled():
            return
        if whole_prefill_shape is not None:
            serial_whole_prefill_check(whole_prefill_shape, prompt_cache)
        if hasattr(inputs_embeds, "materialize"):  # Fork (M57): lazy remainder
            inputs_embeds = inputs_embeds.materialize()
        if padding_mask is not None:
            kwargs["mask"] = padding_mask
        _mark_first_write()  # Fork (M87 s1): the prompt step writes the cache
        y, logprobs = _step(input_ids, inputs_embeds=inputs_embeds)

        # Fork (M48): prompt-end capture. The cache now holds exactly the prompt
        # (the last prompt token was just written by ``_step``); nothing has been
        # decoded yet — the speculative rounds and the decode loop below both
        # write further tokens before their first yield, so this is the only
        # place the prompt-end state exists for every draft kind.
        if (
            prompt_end_offset is not None
            and prompt_cache
            and not retain_done
            and retain_target == prompt_end_abs
        ):
            mx.eval([c.state for c in prompt_cache])
            _capture_anchor_state(
                prompt_cache,
                offset=_first_kv_offset(prompt_cache),
                rotating_capture=prompt_end_rotating_capture,
                arrays_capture=prompt_end_arrays_capture,
                anchor_offset_list=prompt_end_offset,
            )
            _capture_prompt_end_point(_first_kv_offset(prompt_cache))  # Fork (M87 s2)

    mx.async_eval(y, logprobs)

    # Speculative decoding (suffix falls back to plain decode under a structured
    # grammar so response_format is honored — see _suffix_structured_fallback).
    speculating = draft_model is not None and not _suffix_structured_fallback(
        draft_kind, logits_processors, processors, repetition_penalty=repetition_penalty
    )
    if serial_decode_begin is not None:
        # Fork (M87 s1): the prompt step is finished; the first decode / verify
        # operation (its admission included) belongs to the decode window.
        mx.eval(y, logprobs)
        serial_decode_begin()
    if serial_decode_admission is not None:
        # Fork (M87 s1): charge the decode / verify working set (MTP verify
        # blocks included) against the APC threshold before its first step; a
        # refusal raises before anything past the prompt is allocated.
        mx.eval(y, logprobs)
        serial_decode_admission(
            prompt_cache,
            _first_kv_offset(prompt_cache),
            (
                _serial_decode_rows(draft_model, draft_kind, draft_block_size)
                if speculating
                else 1
            ),
            max_tokens,  # the resolved generation budget (the drafter's reach)
        )
    if speculating:
        last_outputs = speculative_prefill.finish(last_outputs)
        yield from run_speculative_rounds(
            model,
            draft_model,
            prompt_cache,
            input_ids,
            y,
            logprobs,
            last_outputs,
            draft_kind=draft_kind,
            max_tokens=max_tokens,
            sampler=sampler,
            draft_block_size=draft_block_size,
            sampler_is_greedy=sampler_is_greedy,
            prompt_token_ids=suffix_prompt_token_ids,
            thinking_budget_criteria=thinking_budget_criteria,
            stop_check=speculative_stop_check,  # Fork (P369/M4)
        )
        return

    n = 0
    while True:
        if n != max_tokens:
            if processors:
                with mx.stream(_get_generation_stream()):  # Fork: per-thread stream
                    tokens = mx.concat([tokens, y.flatten()])
            next_y, next_logprobs = _step(y[None])
            mx.async_eval(next_y, next_logprobs)
        if n == 0:
            mx.eval(y)
        if n == max_tokens:
            break

        if (n + 1) % DEFAULT_CACHE_EVAL_INTERVAL == 0:
            mx.eval([c.state for c in prompt_cache])

        yield y.item(), logprobs
        if n % 256 == 0:
            mx.clear_cache()

        if thinking_budget_criteria is not None:
            forced_token_id = thinking_budget_criteria.pop_forced_token_id()
            if forced_token_id is not None:
                next_y = mx.array([forced_token_id], dtype=next_y.dtype)
        y, logprobs = next_y, next_logprobs
        n += 1


@dataclass
class BatchGenerationResult:
    """
    Result of batch generation with optional image size tracking.

    Attributes:
        texts: Generated text for each sample
        tokens: Last generated token for each sample
        logprobs: Log probabilities for each sample
        prompt_tokens: Number of prompt tokens per sample
        generation_tokens: Number of generated tokens per sample
        total_tokens: Total tokens (prompt + generation) per sample
        prompt_tps: Prompt tokens per second per sample
        generation_tps: Generation tokens per second per sample
        peak_memory: Peak memory usage in GB
        image_sizes: Original (height, width) for each image (for tracking)
    """

    texts: List[str]
    tokens: List[Optional[int]]
    logprobs: List[Optional[List[float]]]
    prompt_tokens: List[int]
    generation_tokens: List[int]
    total_tokens: List[int]
    prompt_tps: List[float]
    generation_tps: List[float]
    peak_memory: float = 0.0
    image_sizes: Optional[List[Tuple[int, int]]] = None


def _left_pad_prompts(prompts, max_length=None):
    if max_length is None:
        max_length = max(len(p) for p in prompts)

    return mx.array([[0] * (max_length - len(p)) + p for p in prompts])


def _right_pad_prompts(prompts, max_length=None):
    if max_length is None:
        max_length = max(len(p) for p in prompts)

    return mx.array([list(p) + [0] * (max_length - len(p)) for p in prompts])


_SEQUENCE_ALIGNED_PROMPT_KWARGS = {
    "attention_mask",
    "decoder_inputs_embeds",
    "deepstack_visual_embeds",
    "visual_pos_masks",
    "per_layer_inputs",
    "full_text_row_masked_out_mask",
    "position_ids",
    "pos_hw",
    "mm_token_type_ids",
    "token_type_ids",
}

APC_PRIVATE_PROMPT_KEYS = (
    "_apc_checkpoint_len",
    "_apc_tenant",
    "_apc_image_hash",
    "_apc_semantic_hash",
)


def _is_mrope_position_ids_prompt_kwarg(key: str, v: mx.array) -> bool:
    return key == "position_ids" and v.ndim == 3 and v.shape[0] == 3


def _prompt_kwarg_batch_size(key: str, v: mx.array) -> int:
    if _is_mrope_position_ids_prompt_kwarg(key, v):
        return v.shape[1]
    return v.shape[0] if v.ndim > 0 else 0


def _prompt_kwarg_row(key: str, v: mx.array, row_idx: int, batch_size: int) -> mx.array:
    if _is_mrope_position_ids_prompt_kwarg(key, v):
        if v.shape[1] == batch_size:
            return v[:, row_idx : row_idx + 1, :]
        return v[:, :1, :]
    if v.shape[0] == batch_size:
        return v[row_idx : row_idx + 1]
    return v[:1]


def _split_prompt_kwargs_per_row(prompt_kwargs: dict, batch_size: int) -> List[dict]:
    """Normalize batched prompt kwargs into one dict per batch row.

    ``model.get_input_embeddings()`` commonly returns batch-sized tensors
    (notably ``inputs_embeds``). ``BatchGenerator.insert()`` stores prompt
    kwargs per sequence, so passing the same batched dict for every row causes
    the prompt builder to concatenate those batched tensors ``batch_size``
    times, effectively squaring the batch dimension.
    """
    if batch_size <= 1:
        return [prompt_kwargs or {}]

    rows = [{} for _ in range(batch_size)]
    for k, v in (prompt_kwargs or {}).items():
        if isinstance(v, mx.array) and _prompt_kwarg_batch_size(k, v) >= 1:
            for i in range(batch_size):
                rows[i][k] = _prompt_kwarg_row(k, v, i, batch_size)
        else:
            for row in rows:
                row[k] = v
    return rows


def _unpad_batch_prompts(
    prompts: Union[mx.array, List[List[int]]],
    attention_mask: Optional[mx.array],
    prompt_kwargs: List[dict],
) -> Tuple[List[List[int]], List[dict]]:
    """Convert a masked dense batch to the generator's ragged row format.

    ``BatchGenerator`` owns prompt padding and derives cache offsets from the
    row lengths it receives. Remove processor padding, together with the
    corresponding columns of every sequence-aligned prompt tensor, before the
    rows are added to its queue.
    """
    if attention_mask is None:
        if isinstance(prompts, mx.array):
            if prompts.ndim != 2:
                raise ValueError("Batched prompts must be a 2D array")
            return prompts.tolist(), prompt_kwargs
        return prompts, prompt_kwargs

    if not isinstance(attention_mask, mx.array) or attention_mask.ndim != 2:
        raise ValueError("attention_mask must be a 2D MLX array")

    if isinstance(prompts, mx.array):
        if prompts.ndim != 2 or attention_mask.shape != prompts.shape:
            raise ValueError("attention_mask must have the same 2D shape as prompts")
        batch_size, sequence_length = prompts.shape
        # Materialize the tokenizer outputs together. Both are converted to
        # Python metadata below, so one explicit boundary avoids row-by-row
        # GPU syncs.
        mx.eval(prompts, attention_mask)
        input_rows = prompts.tolist()
    else:
        batch_size, sequence_length = attention_mask.shape
        if len(prompts) != batch_size or any(
            len(row) != sequence_length for row in prompts
        ):
            raise ValueError("attention_mask must have the same 2D shape as prompts")
        mx.eval(attention_mask)
        input_rows = [list(row) for row in prompts]

    if len(prompt_kwargs) != batch_size:
        raise ValueError("prompt_kwargs must contain one dictionary per prompt")

    mask_rows = attention_mask.tolist()

    unpadded_prompts: List[List[int]] = []
    for row_idx, (ids, row_mask, kwargs) in enumerate(
        zip(input_rows, mask_rows, prompt_kwargs)
    ):
        start = next((i for i, value in enumerate(row_mask) if bool(value)), None)
        if start is None:
            raise ValueError(f"attention_mask row {row_idx} contains no prompt tokens")
        stop = sequence_length - next(
            (i for i, value in enumerate(reversed(row_mask)) if bool(value)), 0
        )
        if any(not bool(value) for value in row_mask[start:stop]):
            raise ValueError("attention_mask must contain one contiguous prompt span")

        unpadded_prompts.append(ids[start:stop])
        if start == 0 and stop == sequence_length:
            continue

        for key, value in list(kwargs.items()):
            if not isinstance(value, mx.array):
                continue
            if key == "inputs_embeds":
                sequence_aligned = value.ndim >= 2 and value.shape[1] == sequence_length
            else:
                sequence_aligned = _is_sequence_aligned_prompt_kwarg(
                    key, value, sequence_length
                )
            if sequence_aligned:
                kwargs[key] = _slice_sequence_aligned_prompt_kwarg(
                    key, value, start=start, stop=stop
                )

    return unpadded_prompts, prompt_kwargs


def _is_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, sequence_length: int
) -> bool:
    if key not in _SEQUENCE_ALIGNED_PROMPT_KWARGS:
        return False
    if _is_mrope_position_ids_prompt_kwarg(key, v):
        return v.shape[2] == sequence_length
    return v.ndim >= 2 and v.shape[1] == sequence_length


def _pad_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, target_length: int, *, left: bool
) -> mx.array:
    sequence_axis = 2 if _is_mrope_position_ids_prompt_kwarg(key, v) else 1
    pad = target_length - v.shape[sequence_axis]
    if pad <= 0:
        return v
    pad_shape = tuple(
        pad if axis == sequence_axis else size for axis, size in enumerate(v.shape)
    )
    pad_v = mx.zeros(pad_shape, dtype=v.dtype)
    parts = [pad_v, v] if left else [v, pad_v]
    return mx.concatenate(parts, axis=sequence_axis)


def _slice_sequence_aligned_prompt_kwarg(
    key: str, v: mx.array, start: Optional[int] = None, stop: Optional[int] = None
) -> mx.array:
    sequence_axis = 2 if _is_mrope_position_ids_prompt_kwarg(key, v) else 1
    slices = [slice(None)] * v.ndim
    slices[sequence_axis] = slice(start, stop)
    return v[tuple(slices)]


def _mrope_position_ids_row(v: mx.array) -> mx.array:
    if _is_mrope_position_ids_prompt_kwarg("position_ids", v):
        return v
    if v.ndim == 2:
        return mx.broadcast_to(v[None, :, :], (3, v.shape[0], v.shape[1]))
    return v


def _concat_prompt_kwarg_rows(key: str, rows: List[mx.array]) -> mx.array:
    if key == "position_ids" and any(
        _is_mrope_position_ids_prompt_kwarg(key, row) for row in rows
    ):
        return mx.concatenate([_mrope_position_ids_row(row) for row in rows], axis=1)
    return mx.concatenate(rows, axis=0)


# Media masks where multimodal processors such as Gemma3 and Gemma4 use 0 for
# text. A text-only row batched with image rows lacks these keys, so it gets
# an all-zeros row. Dropping it would shift every later row. HRM's
# token_type_ids differ, but HRM sends them on every row.
_ZERO_FILL_PROMPT_KWARGS = frozenset(
    {"mm_token_type_ids", "token_type_ids", "visual_pos_masks"}
)


def _align_per_row_prompt_kwargs(
    key: str, indexed_rows: List[Tuple[int, mx.array]], batch_size: int
) -> List[mx.array]:
    """Return one row of ``key`` per batch row, zero-filling missing rows.

    Fills only keys in ``_ZERO_FILL_PROMPT_KWARGS``. Returns other keys'
    rows unchanged.
    """
    rows = [row for _, row in indexed_rows]
    if len(rows) == batch_size or key not in _ZERO_FILL_PROMPT_KWARGS:
        return rows
    shapes = [row.shape for row in rows]
    if any(shape != shapes[0] for shape in shapes):
        raise ValueError(
            f"Cannot zero-fill {key!r} for missing batch rows: present rows "
            f"have different shapes {shapes}"
        )
    aligned: List[Optional[mx.array]] = [None] * batch_size
    for row_index, row in indexed_rows:
        aligned[row_index] = row
    return [row if row is not None else mx.zeros_like(rows[0]) for row in aligned]


def _merge_prefill_prompt_kwargs(
    prompt_kwargs_list: List[Optional[dict]],
    input_ids: List[List[int]],
) -> Tuple[mx.array, dict]:
    """Batch per-row prompt kwargs for a left-padded prefill forward."""
    lengths = [len(ids) for ids in input_ids]
    max_length = max(lengths)

    row_embeds: List[mx.array] = []
    embed_dtype = None
    embed_dim = None
    for kw, length in zip(prompt_kwargs_list, lengths):
        if not kw or kw.get("inputs_embeds") is None:
            raise ValueError("inputs_embeds is required")
        embeds = kw["inputs_embeds"]  # [1, length, D]
        embed_dtype = embeds.dtype
        embed_dim = embeds.shape[-1]
        if length < max_length:
            pad = mx.zeros(
                (embeds.shape[0], max_length - length, embed_dim),
                dtype=embed_dtype,
            )
            embeds = mx.concatenate([pad, embeds], axis=1)
        row_embeds.append(embeds)
    inputs_embeds = mx.concatenate(row_embeds, axis=0)

    merged_kwargs: dict = {}
    per_row_keys: dict = {}
    batch_size = len(prompt_kwargs_list)
    for i, (kw, length) in enumerate(zip(prompt_kwargs_list, lengths)):
        if not kw:
            continue
        for k, v in kw.items():
            if k == "inputs_embeds" or k in APC_PRIVATE_PROMPT_KEYS:
                continue
            if isinstance(v, mx.array) and _prompt_kwarg_batch_size(k, v) >= 1:
                row_v = _prompt_kwarg_row(k, v, i, batch_size)
                if _is_sequence_aligned_prompt_kwarg(k, row_v, length):
                    row_v = _pad_sequence_aligned_prompt_kwarg(
                        k, row_v, max_length, left=True
                    )
                per_row_keys.setdefault(k, []).append((i, row_v))
            elif k not in merged_kwargs:
                merged_kwargs[k] = v
    for k, vs in per_row_keys.items():
        merged_kwargs[k] = _concat_prompt_kwarg_rows(
            k, _align_per_row_prompt_kwargs(k, vs, batch_size)
        )

    return inputs_embeds, merged_kwargs


def _is_batch_cache_entry(entry) -> bool:
    """Return whether a cache entry already owns a batch dimension."""
    if isinstance(entry, cache.CacheList):
        return all(_is_batch_cache_entry(child) for child in entry.caches)
    return callable(getattr(entry, "filter", None)) and callable(
        getattr(entry, "extend", None)
    )


def _extend_cache(cache_a, cache_b):
    """Extend cache_a with cache_b along the batch dimension."""
    # Fork (M87 s3): on the TurboQuant layout each layer is evaluated and its
    # donor released before the next one is copied (``_settle_layer``).  The
    # donor is used up by the join: its list entries become None and its
    # layers give up their storage, so nothing may read ``cache_b`` after it.
    if not cache_a:
        return cache_b
    if not cache_b:
        return cache_a
    by_layer = _layer_by_layer(cache_a, cache_b)
    extended = []
    for i, (ca, cb) in enumerate(zip(cache_a, cache_b)):
        donor = cb
        if not _is_batch_cache_entry(ca) and hasattr(ca.__class__, "merge"):
            ca = ca.__class__.merge([ca])
        if not _is_batch_cache_entry(cb) and hasattr(cb.__class__, "merge"):
            cb = cb.__class__.merge([cb])
        for entry in (ca, cb):
            if not callable(getattr(entry, "extend", None)):
                raise ValueError(f"{type(entry)} does not yet support batching")
        if not (by_layer and _join_kv_into_floor(ca, cb)):
            ca.extend(cb)
        extended.append(ca)
        if by_layer:
            _settle_layer(ca)
            cache_b[i] = None
            _release_storage(donor, cb)
    return extended


# Fork (M87 s3): fork-only helpers. A join or a leave of a batch on the
# TurboQuant layout copies one layer at a time: the layer is evaluated, so the
# arrays it replaced (and, for a join, the incoming row's) are freed before the
# next layer is copied.  The fp16 layout keeps its lazy join and leave.
def _layer_by_layer(*caches) -> bool:
    """Whether ``caches`` (prompt-cache lists) hold the TurboQuant layout."""
    stack = [entry for entries in caches for entry in (entries or ())]
    while stack:
        entry = stack.pop()
        if isinstance(entry, cache.CacheList):
            stack.extend(entry.caches)
        elif isinstance(entry, (BatchTurboQuantKVCache, TurboQuantKVCache)):
            return True
    return False


def _layer_arrays(entry) -> List[mx.array]:
    """Every array one cache layer holds (nested entries included)."""
    found, stack = [], [entry]
    while stack:
        value = stack.pop()
        if isinstance(value, mx.array):
            found.append(value)
        elif isinstance(value, (list, tuple)):
            stack.extend(value)
        elif isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, cache._BaseCache):
            stack.extend(vars(value).values())
    return found


def _settle_layer(entry) -> None:
    """Evaluate one layer after it was joined or filtered."""
    mx.eval(_layer_arrays(entry))


def _release_storage(*donors) -> None:
    """A joined donor layer gives up its storage: whoever still names the
    donor (its batch, a checkpoint) no longer holds the arrays."""
    stack = list(donors)
    while stack:
        entry = stack.pop()
        if isinstance(entry, cache.CacheList):
            stack.extend(entry.caches)
        elif isinstance(entry, cache.ArraysCache):
            entry.cache = [None] * len(entry.cache)
        elif hasattr(entry, "keys") and hasattr(entry, "values"):
            entry.keys = entry.values = None


def _kv_floor(*entries) -> int:
    """The floor of plain ``BatchKVCache`` layers that may join or leave into
    exactly it (the TurboQuant layout's unquantized layer); 0: upstream's way
    (another class, no floor, no storage, pending right padding)."""
    floor = max(int(getattr(e, "prealloc_tokens", 0) or 0) for e in entries)
    for e in entries:
        if type(e) is not cache.BatchKVCache or e._right_padding is not None:
            return 0
        if e.keys is None and e.batch_size:  # rows but no storage
            return 0
    if not any(e.keys is not None for e in entries):
        return 0
    return floor


def _join_kv_into_floor(ca, cb) -> bool:
    """``BatchKVCache.extend`` into exactly one floor per row while the
    positions fit it: each side's used part is written once into the new
    storage (upstream pads each side into a copy, then concatenates them).
    Rows, padding and offsets are upstream's.  False: upstream's join."""
    floor = _kv_floor(ca, cb)
    if not floor or max(ca._idx, cb._idx) > floor:
        return False
    idx = max(ca._idx, cb._idx)
    ref = ca if ca.keys is not None else cb
    shape = (ca.batch_size + cb.batch_size, ref.keys.shape[1], floor)
    keys = mx.zeros((*shape, ref.keys.shape[3]), ref.keys.dtype)
    values = mx.zeros((*shape, ref.values.shape[3]), ref.values.dtype)
    row, paddings = 0, []
    for side in (ca, cb):
        left, n = idx - side._idx, side.batch_size
        if side.keys is not None:
            keys[row : row + n, :, left:idx] = side.keys[..., : side._idx, :]
            values[row : row + n, :, left:idx] = side.values[..., : side._idx, :]
        paddings.append(side.left_padding + left)
        row += n
    ca.keys, ca.values, ca._idx = keys, values, idx
    ca.offset = mx.concatenate([ca.offset, cb.offset])
    ca.left_padding = mx.concatenate(paddings)
    ca.prealloc_tokens = floor
    return True


def _filter_kv_into_floor(c, keep) -> bool:
    """``BatchKVCache.filter`` keeping exactly the floor while the survivors'
    positions fit it (upstream trims the common left padding off a view, which
    the next token then grows past).  Without a trim and at the floor, the
    gather is the only copy; otherwise each survivor's used part is written,
    one row at a time, into a new floor.  False: upstream's leave."""
    floor = _kv_floor(c)
    if not floor:
        return False
    left_padding = c.left_padding[keep]
    trim = min(left_padding.min().item(), c._idx)
    used = c._idx - trim
    if used > floor:
        return False
    if trim == 0 and c.keys.shape[2] == floor:
        c.keys, c.values = c.keys[keep], c.values[keep]
    else:
        rows = keep.tolist()
        for name in ("keys", "values"):
            old = getattr(c, name)
            new = mx.zeros((len(rows), old.shape[1], floor, old.shape[3]), old.dtype)
            for j, k in enumerate(rows):
                new[j : j + 1, :, :used] = old[k : k + 1, :, trim : trim + used]
            setattr(c, name, new)
            del old
    c.offset = c.offset[keep]
    c.left_padding = left_padding - trim
    c._idx = used
    return True


def _check_extend(cache_a, cache_b) -> None:
    """Refuse a join that a layer refuses (``check_extend``) before anything
    changes."""
    for ca, cb in zip(cache_a or (), cache_b or ()):
        pairs = [(ca, cb)]
        if isinstance(ca, cache.CacheList) and isinstance(cb, cache.CacheList):
            pairs = list(zip(ca.caches, cb.caches))
        for left, right in pairs:
            check = getattr(left, "check_extend", None)
            if callable(check):
                check(right)


def _ends_batch_on_failure(check=None):
    """A join or a leave that fails part way leaves the batch unusable: its
    row lists change before its caches.  Later joins, leaves and steps are
    refused (``BatchGenerator.broken``), so nothing filters or evaluates it
    again; the server drops its engine.  ``check`` refuses beforehand."""

    def wrap(method):
        @functools.wraps(method)
        def change(self, *args, **kwargs):
            _refuse_broken(self)
            if check is not None:
                check(self, *args, **kwargs)
            try:
                return method(self, *args, **kwargs)
            except BaseException as error:
                self._broken = f"{type(error).__name__}: {error}"
                raise

        return change

    return wrap


def _refuse_broken(batch) -> None:
    broken = getattr(batch, "_broken", None)
    if broken is not None:
        raise RuntimeError(f"the batch was left half changed by {broken}")


def _make_cache(
    model,
    left_padding,
    kv_bits=None,
    kv_key_bits=None,
    kv_value_bits=None,
    kv_key_scheme=None,
    kv_value_scheme=None,
    kv_group_size=64,
    kv_quant_scheme=DEFAULT_KV_QUANT_SCHEME,
    kv_prealloc_tokens: int = 0,
    quantized_kv_start=0,
    prefill_length=0,
):
    """
    Convert a list of regular caches into their corresponding
    batch-aware caches.

    When *kv_bits* is set, a quantized batch cache is used instead of
    ``BatchKVCache`` so that KV states are quantized on-the-fly during
    generation, reducing memory usage for long sequences.

    *kv_quant_scheme* selects the quantization backend:
    - ``"uniform"`` → ``BatchQuantizedKVCache`` (``mx.quantize``)
    - ``"turboquant"`` or fractional *kv_bits* → ``BatchTurboQuantKVCache``

    Model-specific ``to_batch()`` conversions preserve auxiliary cache state.
    Quantized continuous batching with these caches raises
    ``NotImplementedError``.
    """
    # Fork: add preallocation floors, TurboQuant split bit widths and EpiCache.
    # Custom batch conversions must preserve the configured floor.
    kv_bits = kv_bits_for_model(model, kv_bits)
    _batch_policy = kv_quant_from_legacy(
        kv_bits,
        kv_quant_scheme,
        kv_group_size,
        kv_key_bits,
        kv_value_bits,
        kv_key_scheme,
        kv_value_scheme,
    )
    if _batch_policy is not None and not _batch_policy.is_homogeneous:
        raise NotImplementedError(
            "mixed key/value KV quantization schemes are not supported on the "
            "batch path yet; run with a single --kv-quant-scheme or disable "
            "continuous batching"
        )

    use_turbo = kv_bits is not None and turboquant_enabled(kv_bits, kv_quant_scheme)

    defer_turbo = (
        use_turbo and quantized_kv_start > 0 and prefill_length < quantized_kv_start
    )

    def _make_quant_cache(lp):
        if use_turbo:
            if defer_turbo:
                return cache.BatchKVCache(lp, prealloc_tokens=kv_prealloc_tokens)
            return BatchTurboQuantKVCache(
                lp,
                bits=kv_bits,
                prealloc_tokens=kv_prealloc_tokens,
                key_bits=kv_key_bits,
                value_bits=kv_value_bits,
            )
        return cache.BatchQuantizedKVCache(
            lp,
            group_size=kv_group_size,
            bits=int(kv_bits),
            prealloc_tokens=kv_prealloc_tokens,
        )

    def to_batch_cache(c, quantize=True):
        # Caches that ship their own batch-conversion (e.g. MiniMax M3 sparse
        # index-key side cache) know how to build the correct batch cache.
        if hasattr(c, "to_batch"):
            if kv_bits is not None and quantize:
                raise NotImplementedError(
                    f"{type(c).__name__} does not support quantized continuous "
                    "batching with model-specific cache state; "
                    "disable KV quantization for continuous batching"
                )
            batch_cache = c.to_batch(left_padding)
            # Fork: custom conversions must retain the configured capacity floor.
            if kv_prealloc_tokens:
                if not hasattr(batch_cache, "prealloc_tokens"):
                    raise NotImplementedError(
                        f"{type(batch_cache).__name__} does not support full-cap "
                        "preallocation with model-specific cache state"
                    )
                batch_cache.prealloc_tokens = int(kv_prealloc_tokens)
            return batch_cache
        if isinstance(c, cache.AttentionSinkKVCache) and c.max_size is not None:
            return cache.BatchRotatingKVCache(c.max_size, left_padding)
        if isinstance(c, cache.KVCache):
            if kv_bits is not None and quantize:
                return _make_quant_cache(left_padding)
            if isinstance(c, cache.RaggedKVCache):
                return cache.RaggedBatchKVCache(left_padding)
            return cache.BatchKVCache(left_padding, prealloc_tokens=kv_prealloc_tokens)
        elif isinstance(c, cache.ChunkedKVCache):
            if kv_bits is not None and quantize:
                return _make_quant_cache(left_padding)
            return cache.BatchKVCache(left_padding, prealloc_tokens=kv_prealloc_tokens)
        elif isinstance(c, cache.SimpleKVCache):
            if kv_bits is not None and quantize:
                return _make_quant_cache(left_padding)
            return cache.BatchKVCache(left_padding, prealloc_tokens=kv_prealloc_tokens)
        elif isinstance(c, cache.ArraysCache):
            c.left_padding = mx.array(left_padding)
            return c
        elif isinstance(c, cache.PoolingCache):
            return cache.BatchPoolingCache(c.ratio, left_padding)
        elif isinstance(c, cache.RotatingKVCache):
            if c.keep > 0:
                raise ValueError("RotatingKVCache with keep tokens is not supported.")
            return cache.BatchRotatingKVCache(c.max_size, left_padding)
        elif isinstance(c, cache.CacheList):
            return cache.CacheList(*(to_batch_cache(sub_c) for sub_c in c.caches))
        elif isinstance(c, tuple):
            return cache.CacheList(*(to_batch_cache(sub_c) for sub_c in c))
        elif isinstance(c, EpiCacheKVCache):
            # EpiCache evicts by GLOBAL token index (sink + top-k middle + recent),
            # which is only meaningful for ONE sequence — with B>1 each sequence is
            # independently left-padded, so a single global gather would corrupt the
            # batch. (B>1 long-context is memory-prohibitive anyway.)
            if len(left_padding) > 1:
                raise ValueError(
                    f"EpiCacheKVCache batching is only supported for batch size 1 "
                    f"(got B={len(left_padding)}); use the single-sequence path for B>1."
                )
            # B=1: wrap a batch-aware inner so /v1/completions runs with EpiCache set.
            # The wrapper stays a transparent passthrough on the batch path (no per-chunk
            # eviction hook there), so evict never fires and rope_offset == inner.offset.
            inner_batched = to_batch_cache(c.inner, quantize=quantize)
            return EpiCacheKVCache(
                inner_batched,
                budget=c.budget,
                block_size=c.block_size,
                sink=c.sink,
                recent=c.recent,
            )
        else:
            raise ValueError(f"{type(c)} does not yet support batching")

    if hasattr(model, "make_cache"):
        model_cache = model.make_cache()
        n = len(model_cache)
        # Skip quantizing the last layer — it's sensitive to quantization
        return [
            to_batch_cache(c, quantize=cache.should_quantize_kv_layer(i, n))
            for i, c in enumerate(model_cache)
        ]
    else:
        if kv_bits is not None:
            n = len(model.layers)
            return [
                (
                    _make_quant_cache(left_padding)
                    if cache.should_quantize_kv_layer(i, n)
                    else cache.BatchKVCache(
                        left_padding, prealloc_tokens=kv_prealloc_tokens
                    )
                )
                for i in range(n)
            ]
        return [
            cache.BatchKVCache(left_padding, prealloc_tokens=kv_prealloc_tokens)
            for _ in model.layers
        ]


@dataclass
class BatchStats:
    """
    An data object to hold generation stats.

    Args:
        prompt_tokens (int): The number of prompt tokens processed.
        prompt_tps (float): The prompt processing tokens-per-second.
        prompt_time (float): The time in seconds spent in prompt processing.
        generation_tokens (int): The number of generated tokens.
        generation_tps (float): The tokens-per-second for generation.
        generation_time (float): The time in seconds spent in generation .
        peak_memory (float): The peak memory used so far in GB.
    """

    prompt_tokens: int = 0
    prompt_tps: float = 0
    prompt_time: float = 0
    generation_tokens: int = 0
    generation_tps: float = 0
    generation_time: float = 0
    peak_memory: float = 0


@dataclass
class BatchResponse:
    """
    An data object to hold a batch generation response.

    Args:
        texts: (List[str]): The generated text for each prompt.
        stats (BatchStats): Statistics about the generation.
        image_sizes: (Optional[List[Tuple[int, int]]]): Original (height, width)
            for each image. Useful for tracking which images produced which responses
            and for debugging padding/batching behavior.
    """

    texts: List[str]
    stats: BatchStats
    image_sizes: Optional[List[Tuple[int, int]]] = None


@dataclass
class PromptProgress:
    """Per-request prompt processing metrics for continuous batching."""

    uid: int
    prompt_tokens: int
    prompt_tps: float = 0.0
    prompt_time: float = 0.0
    cached_tokens: int = 0


def _sample_with_positions(
    # Fork: adds the per-row `seeds` passthrough (O30, ab5273f8); upstream's
    # signature ends at `positions`.
    sampler: Callable[[mx.array], mx.array],
    logprobs: mx.array,
    *,
    row_ids: Optional[List[int]] = None,
    positions: Optional[List[int]] = None,
    seeds: Optional[List[int]] = None,
) -> mx.array:
    sample_target = getattr(sampler, "sample_target", None)
    if callable(sample_target) and row_ids is not None and positions is not None:
        if seeds is not None:
            return sample_target(
                logprobs, row_ids=row_ids, positions=positions, seeds=seeds
            )
        return sample_target(logprobs, row_ids=row_ids, positions=positions)
    return sampler(logprobs)


def _resolve_seeds(
    # Fork: fork-only helper for per-request seeds (O30, ab5273f8).
    seeds: Optional[List[Optional[int]]],
    sampler: Callable[[mx.array], mx.array],
) -> Optional[List[int]]:
    """Fill any per-row ``None`` with the sampler's own default seed.

    Fork (O30). ``seeds`` is ``None`` when no request-level seeds were
    supplied at all — existing callers (CLI batch_generate, tests, the
    speculative path) are unaffected and this returns ``None`` so
    ``_sample_with_positions`` falls back to the sampler's single shared
    seed, exactly as before this fix.
    """
    if seeds is None:
        return None
    default_seed = getattr(sampler, "seed", None)
    return [default_seed if s is None else s for s in seeds]


def _effective_prefill_draft(draft_model, draft_kind):
    # Fork: fork-only helper (P369 round-3 F7).
    """The drafter configuration the chunked-prefill policy must see.

    Batched mtp always decodes plainly, so its prefill is a plain prefill: telling the
    policy it is MTP made qwen3_5 disable chunking (a dense N x N mask at long context).
    """
    if draft_kind == "mtp":
        return None, None
    return draft_model, draft_kind


def _speculation_fallback_reason(
    draft_kind, logits_processors, seeds, sampler
) -> Optional[str]:
    # Fork: fork-only helper (P369/M2, M5, round-1 F1-F3).
    """Why the batched speculative path cannot decode as plain batching, or None.

    mtp: its batched loop commits whole accepted blocks, so a row stopping or
    exhausting its own budget mid-block keeps un-emitted state, and a first-token
    stop is never written (round-1 F1-F3); plain decoding is exact. Any kind: it
    applies no logits processor after the first token (M2) and keys every row's
    positioned draws by the batch sampler's own seed (M5).
    """
    if draft_kind == "mtp":
        return "mtp_batched"
    if logits_processors and any(logits_processors):
        return "logits_processors"
    if not callable(getattr(sampler, "sample_target", None)):
        return None  # unpositioned sampler: plain batching ignores seeds too
    resolved = _resolve_seeds(seeds, sampler)
    sampler_seed = getattr(sampler, "seed", None)  # Fork (P369 round-4 F14)
    if resolved is None or all(seed == sampler_seed for seed in resolved):
        return None
    return "request_seed"


def _record_speculation_fallback(reason: str, draft_kind) -> None:
    # Fork: fork-only helper (P369).
    SPECULATION_FALLBACKS[reason] += 1
    if SPECULATION_FALLBACKS[reason] == 1:
        logger.warning(
            "speculative %s decoding disabled for this batch (%s): decoding plainly; "
            "counted in SPECULATION_FALLBACKS",
            draft_kind,
            reason,
        )


def _is_backend_error(error: Exception) -> bool:
    # Fork: fork-only helper. MLX reports a failed evaluation where the next one is
    # made, so it can surface in one row's processor and still concern every row. Its
    # runtime errors start with the operation, such as "[METAL]" or "[conv]".
    return isinstance(error, MemoryError) or (
        isinstance(error, RuntimeError) and str(error).startswith("[")
    )


def _process_rows(logits, logits_processors, apply, *, isolate):
    # Fork: fork-only helper; one row's failure must not end its whole batch.
    """Apply each row's processors to its logits.

    Returns the rows and, with ``isolate``, the error of each row that failed, by row
    index. Another row's logits stand in for a failed row's, so that its dtype does not
    change the batch; the caller must not publish a token sampled from them.
    """
    rows, errors = [], {}
    for i in range(logits.shape[0]):
        plain = row = logits[i : i + 1]
        try:
            for processor in logits_processors[i] or []:
                row = apply(i, processor, row)
            if row.shape != plain.shape:
                raise ValueError(
                    f"A logits processor returned shape {row.shape}, not {plain.shape}"
                )
        except Exception as error:
            if not isolate or _is_backend_error(error):
                raise
            errors[i] = error
        rows.append(row)
    if errors:
        good = next((row for i, row in enumerate(rows) if i not in errors), None)
        for i in errors:
            rows[i] = logits[i : i + 1] if good is None else good
    return rows, errors


class _RowMask:
    """One row's token mask, for a model's fused decode."""

    # Fork: fork-only helper, see GenerationBatch._row_masks.
    def __init__(self, mask):
        self.mask = mask

    def prepare_next_token_mask(self, last_token):
        return self.mask()


def _sample_batch_tokens(
    logits, sampler, *, greedy, compute_logprobs, top_logprobs_k, positions, seeds=None
):
    """Share target rounding while avoiding unused probability outputs."""
    # Fork: the sampled path still keys draws by each request seed when supplied.
    if greedy and not compute_logprobs and top_logprobs_k == 0:
        return greedy_argmax(logits), None
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tokens = _sample_with_positions(
        sampler,
        logprobs,
        row_ids=[0] * logits.shape[0],
        positions=positions,
        seeds=seeds,
    )
    return tokens, logprobs


class GenerationBatch:
    """
    Batched token generator with double-buffered pipelining.

    Manages the generation phase after prompt processing, with KV caches,
    sampling, and stop detection for multiple sequences. Uses async_eval
    to overlap GPU computation with CPU processing (decode-ahead pattern).
    """

    @dataclass
    class Response:
        uid: int
        token: int
        token_logprob: float
        finish_reason: Optional[str]
        top_logprobs: Optional[List[Tuple[int, float]]] = None
        error: Optional[Exception] = None  # Fork: with finish_reason "error".

    # Fork: a row's error ends that row (True) or the whole batch, see BatchGenerator.
    isolate_row_errors = False

    def __init__(
        self,
        model: nn.Module,
        uids: List[int],
        inputs: mx.array,
        prompt_cache: List[Any],
        sampler: Callable[[mx.array], mx.array],
        stop_criteria,
        max_tokens: List[int],
        top_logprobs_k: int = 0,
        greedy_sampling: bool = False,
        token_context: Optional[List[List[int]]] = None,
        logits_processors: Optional[
            List[Optional[List[Callable[[mx.array, mx.array], mx.array]]]]
        ] = None,
        thinking_budget_criteria: Optional[List[Any]] = None,
        seeds: Optional[List[Optional[int]]] = None,
    ):
        self.model = model
        self._language_model = getattr(model, "language_model", model)
        self.uids = uids
        self.prompt_cache = prompt_cache
        self.sampler = sampler
        self.stop_criteria = stop_criteria
        self.max_tokens = max_tokens
        self._num_tokens = [0] * len(uids)
        self.compute_logprobs = True
        self.top_logprobs_k = top_logprobs_k
        self.greedy_sampling = greedy_sampling
        self.logits_processors = logits_processors or []
        self.thinking_budget_criteria = thinking_budget_criteria or []
        self.token_context = [list(ctx) for ctx in (token_context or [])]
        self._ensure_token_context()
        # Fork (O30): per-row declared seed, parallel to ``uids``. ``None``
        # means no request-level seeds were supplied at all (unaffected
        # callers); an entry of ``None`` within a supplied list means "no
        # override for this row" and falls back to the sampler's own seed.
        self.seeds = list(seeds) if seeds is not None else None
        # Fork: rows whose next token is not valid, by uid.
        self._row_errors: Dict[int, Exception] = {}

        self._current_tokens = None
        self._current_lps = None
        self._next_tokens = inputs
        self._next_lps = None
        self._next_top_idx = None
        self._next_top_lp = None

        # Per-sequence MRoPE delta
        self._rope_deltas = None

    def __len__(self):
        return len(self.uids)

    def cache_states(self):
        return [c.state for c in self.prompt_cache if hasattr(c, "state")]

    def _ensure_logits_processor_slots(self, *, force: bool = False):
        if not (force or (self.logits_processors and any(self.logits_processors))):
            return
        if len(self.logits_processors) < len(self.uids):
            missing = len(self.uids) - len(self.logits_processors)
            self.logits_processors.extend([None] * missing)
        elif len(self.logits_processors) > len(self.uids):
            self.logits_processors = self.logits_processors[: len(self.uids)]

    def _ensure_token_context(self, *, force: bool = False):
        if not (force or (self.logits_processors and any(self.logits_processors))):
            if not self.logits_processors:
                self.token_context = []
            return
        if len(self.token_context) < len(self.uids):
            missing = len(self.uids) - len(self.token_context)
            self.token_context.extend([[] for _ in range(missing)])
        elif len(self.token_context) > len(self.uids):
            self.token_context = self.token_context[: len(self.uids)]

    def _fused_greedy_step(self, inputs: mx.array, fwd_kwargs: dict):
        if not self.greedy_sampling or self.compute_logprobs or self.top_logprobs_k > 0:
            return None

        fused_greedy_decode = getattr(self._language_model, "fused_greedy_decode", None)
        if not callable(fused_greedy_decode):
            return None

        decode_kwargs = dict(fwd_kwargs)
        if self.logits_processors and any(self.logits_processors):
            supports_processors = getattr(
                self._language_model, "supports_fused_greedy_logits_processors", None
            )
            if not callable(supports_processors) or not supports_processors(
                self.logits_processors
            ):
                return None
            decode_kwargs["logits_processors"] = self._row_masks(inputs)
        sampled = fused_greedy_decode(
            inputs[:, None],
            cache=self.prompt_cache,
            **decode_kwargs,
        )
        if sampled is None:
            return None
        if sampled.ndim == 2 and sampled.shape[1] == 1:
            sampled = sampled[:, 0]
        return sampled

    def _row_masks(self, inputs: mx.array) -> List[List[_RowMask]]:
        # Fork: fork-only helper. A row whose grammar fails ends alone. The masks are
        # made when the model asks for the first one: a model that declines a fused
        # step must not have advanced any grammar.
        masks = []

        def make():
            for uid, processors, token in zip(
                self.uids, self.logits_processors, inputs.tolist()
            ):
                try:
                    masks.append(processors[0].prepare_next_token_mask(token))
                except Exception as error:
                    if not self.isolate_row_errors or _is_backend_error(error):
                        raise
                    self._row_errors[uid] = error
                    masks.append(None)
            if any(m is None for m in masks):  # The token of a failed row is not used.
                shape = next((m.shape for m in masks if m is not None), (1, 1))
                masks[:] = [
                    mx.full(shape, -1, mx.int32) if m is None else m for m in masks
                ]

        def mask(i):
            if not masks:
                make()
            return masks[i]

        return [[_RowMask(functools.partial(mask, i))] for i in range(len(self.uids))]

    def _step(self):
        """Perform one generation step with double buffering."""
        self._current_tokens = self._next_tokens
        self._current_lps = self._next_lps
        inputs = self._current_tokens

        fwd_kwargs = {}
        if self._rope_deltas is not None:
            fwd_kwargs["rope_deltas"] = self._rope_deltas

        sampled = self._fused_greedy_step(inputs, fwd_kwargs)
        if sampled is not None:
            self._next_tokens = sampled
            self._next_lps = None
            self._next_top_idx = None
            self._next_top_lp = None
            mx.async_eval(self._next_tokens)
            mx.eval(inputs)
            return inputs.tolist(), None, None, None

        output = self._language_model(
            inputs[:, None], cache=self.prompt_cache, **fwd_kwargs
        )
        logits = output.logits if hasattr(output, "logits") else output
        logits = logits[:, -1, :]

        if self.logits_processors and any(self.logits_processors):
            last_tokens = inputs.tolist()
            self._ensure_token_context()
            for i, token in enumerate(last_tokens):
                self.token_context[i].append(token)

            def apply(i, processor, row):
                if hasattr(processor, "process_last_token"):
                    return processor.process_last_token(last_tokens[i], row)
                return processor(mx.array(self.token_context[i]), row)

            processed_logits, errors = _process_rows(
                logits,
                self.logits_processors,
                apply,
                isolate=self.isolate_row_errors,
            )
            logits = mx.concatenate(processed_logits, axis=0)
            self._row_errors.update((self.uids[i], e) for i, e in errors.items())

        sampled, logprobs = _sample_batch_tokens(
            logits,
            self.sampler,
            greedy=self.greedy_sampling,
            compute_logprobs=self.compute_logprobs,
            top_logprobs_k=self.top_logprobs_k,
            positions=[n + 1 for n in self._num_tokens],
            seeds=_resolve_seeds(self.seeds, self.sampler),
        )

        self._next_tokens = sampled
        prev_top_idx = self._next_top_idx
        prev_top_lp = self._next_top_lp

        eval_targets = [self._next_tokens]
        if self.compute_logprobs:
            self._next_lps = logprobs[mx.arange(sampled.shape[0]), sampled]
            eval_targets.append(self._next_lps)
        else:
            self._next_lps = None

        k = self.top_logprobs_k
        if k > 0:
            # argsort ascending; take last K columns and reverse for descending.
            sort_idx = mx.argsort(logprobs, axis=-1)
            top_idx = sort_idx[..., -k:][..., ::-1].astype(mx.int32)
            top_lp = mx.take_along_axis(logprobs, top_idx, axis=-1)
            self._next_top_idx = top_idx
            self._next_top_lp = top_lp
            eval_targets.extend([top_idx, top_lp])
        else:
            self._next_top_idx = None
            self._next_top_lp = None

        mx.async_eval(*eval_targets)

        if self._current_lps is not None:
            to_eval = [inputs, self._current_lps]
            if prev_top_idx is not None:
                to_eval.extend([prev_top_idx, prev_top_lp])
            mx.eval(*to_eval)
            top_idx_list = prev_top_idx.tolist() if prev_top_idx is not None else None
            top_lp_list = prev_top_lp.tolist() if prev_top_lp is not None else None
            return (
                inputs.tolist(),
                self._current_lps.tolist(),
                top_idx_list,
                top_lp_list,
            )
        else:
            mx.eval(inputs)
            return inputs.tolist(), None, None, None

    def _eval_pending_state(self):
        """Materialize lazy decode outputs before mutating batch-owned state."""
        targets = []
        stack = [
            self._current_tokens,
            self._current_lps,
            self._next_tokens,
            self._next_lps,
            self._next_top_idx,
            self._next_top_lp,
            self._rope_deltas,
        ]
        for c in self.prompt_cache:
            try:
                stack.append(c.state)
            except (AttributeError, TypeError):
                pass

        # Recursing through a local closure would retain targets in a cycle.
        while stack:
            value = stack.pop()
            if isinstance(value, mx.array):
                targets.append(value)
            elif isinstance(value, (list, tuple)):
                stack.extend(value)

        if targets:
            mx.eval(*targets)

    def extract(self, uid: int) -> "GenerationBatch":
        """Detach one decode row, including its already sampled next token.

        APC owns cache normalization: recurrent state and logical positions
        travel with the row, while padding/allocation may change on re-entry.
        No prompt or generated token is replayed by this operation.
        """
        _refuse_broken(self)  # Fork (M87 s3, A 5): never read a half-changed batch
        index = self.uids.index(uid)
        if (
            len(self.uids) > 1
            and self.prompt_cache
            and not _apc._prompt_cache_is_batch_shaped(self.prompt_cache)
        ):
            raise ValueError("This model does not support continuation cache snapshots")
        self._eval_pending_state()
        caches = _apc.snapshot_prompt_cache_row(self.prompt_cache, index)
        if caches is None:
            raise ValueError("This model does not support continuation cache snapshots")
        row = copy.copy(self)
        row.prompt_cache = caches
        # Fork: the detached row keeps its own positioned sampling seed.
        row.seeds = None if self.seeds is None else [self.seeds[index]]
        row._row_errors = {u: e for u, e in self._row_errors.items() if u == uid}
        for name in (
            "uids",
            "max_tokens",
            "_num_tokens",
            "token_context",
            "logits_processors",
            "thinking_budget_criteria",
        ):
            values = getattr(self, name)
            setattr(row, name, [values[index]] if values else [])
        for name in (
            "_current_tokens",
            "_current_lps",
            "_next_tokens",
            "_next_lps",
            "_next_top_idx",
            "_next_top_lp",
            "_rope_deltas",
        ):
            value = getattr(self, name)
            setattr(
                row,
                name,
                None if value is None else mx.contiguous(value[index : index + 1]),
            )
        row._eval_pending_state()
        self.filter([i for i in range(len(self.uids)) if i != index])
        return row

    @_ends_batch_on_failure(  # Fork (M87 s3, A 5)
        check=lambda self, other: _check_extend(self.prompt_cache, other.prompt_cache)
    )
    def extend(self, other: "GenerationBatch"):
        """Extend this batch with another generation batch."""
        self_was_empty = len(self.uids) == 0
        if not self_was_empty and len(other.uids) > 0:
            if (self._rope_deltas is None) != (other._rope_deltas is None):
                raise RuntimeError(
                    "extend() mixes MRoPE and non-MRoPE batches; both sides must "
                    "carry rope_deltas or neither side may."
                )
            self._eval_pending_state()
            other._eval_pending_state()

        self_has_processors = self.logits_processors and any(self.logits_processors)
        other_has_processors = other.logits_processors and any(other.logits_processors)
        if self_has_processors or other_has_processors:
            self._ensure_logits_processor_slots(force=bool(other_has_processors))
            other._ensure_logits_processor_slots(force=bool(self_has_processors))
            self._ensure_token_context(force=bool(other_has_processors))
            other._ensure_token_context(force=bool(self_has_processors))
        else:
            self.token_context = []
            other.token_context = []
            self.logits_processors = []
            other.logits_processors = []

        # Fork (O30): merge per-row seeds BEFORE self.uids is mutated below,
        # since a missing side is padded out to ITS OWN current row count.
        if self.seeds is not None or other.seeds is not None:
            self_seeds = (
                self.seeds if self.seeds is not None else [None] * len(self.uids)
            )
            other_seeds = (
                other.seeds if other.seeds is not None else [None] * len(other.uids)
            )
            self.seeds = self_seeds + other_seeds

        self.uids.extend(other.uids)
        self._row_errors.update(other._row_errors)  # Fork: see next().
        self.isolate_row_errors |= other.isolate_row_errors
        self.prompt_cache = _extend_cache(self.prompt_cache, other.prompt_cache)
        self.max_tokens.extend(other.max_tokens)
        self._num_tokens.extend(other._num_tokens)
        self.token_context.extend(other.token_context)
        self.logits_processors.extend(other.logits_processors)
        self.thinking_budget_criteria.extend(other.thinking_budget_criteria)
        self._ensure_logits_processor_slots()
        self._ensure_token_context()

        # These tokens were already emitted. Fresh prefill rows have no
        # corresponding current buffer; the next step reads only _next_*.
        self._current_tokens = None
        self._current_lps = None

        if self._next_tokens is None:
            self._next_tokens = other._next_tokens
            self._next_lps = other._next_lps
            self._next_top_idx = other._next_top_idx
            self._next_top_lp = other._next_top_lp
        elif other._next_tokens is not None:
            self._next_tokens = mx.concatenate([self._next_tokens, other._next_tokens])
            if self._next_lps is not None and other._next_lps is not None:
                self._next_lps = mx.concatenate([self._next_lps, other._next_lps])

            if (
                self._next_top_idx is not None
                and other._next_top_idx is not None
                and self._next_top_idx.shape[-1] == other._next_top_idx.shape[-1]
            ):
                self._next_top_idx = mx.concatenate(
                    [self._next_top_idx, other._next_top_idx]
                )
                self._next_top_lp = mx.concatenate(
                    [self._next_top_lp, other._next_top_lp]
                )
            else:
                self._next_top_idx = None
                self._next_top_lp = None

        if self_was_empty:
            self._rope_deltas = other._rope_deltas
        elif self._rope_deltas is not None:
            self._rope_deltas = mx.concatenate([self._rope_deltas, other._rope_deltas])

    @_ends_batch_on_failure()  # Fork (M87 s3, A 5)
    def filter(self, keep: List[int]):
        """Filter the batch to keep only the specified indices."""
        if len(keep) < len(self.uids):
            self._eval_pending_state()

        self.uids = [self.uids[idx] for idx in keep]
        self.max_tokens = [self.max_tokens[idx] for idx in keep]
        self._num_tokens = [self._num_tokens[idx] for idx in keep]
        if self.token_context:
            self.token_context = [self.token_context[idx] for idx in keep]
        if self.logits_processors:
            self.logits_processors = [self.logits_processors[idx] for idx in keep]
        if self.thinking_budget_criteria:
            self.thinking_budget_criteria = [
                self.thinking_budget_criteria[idx] for idx in keep
            ]
        if self.seeds is not None:
            self.seeds = [self.seeds[idx] for idx in keep]
        # Fork: an error holds its frames, so it leaves with its row.
        self._row_errors = {u: e for u, e in self._row_errors.items() if u in self.uids}

        if not keep:
            self.prompt_cache.clear()
            self._current_tokens = None
            self._current_lps = None
            self._next_tokens = None
            self._next_lps = None
            self._next_top_idx = None
            self._next_top_lp = None
            self._rope_deltas = None
            self.token_context = []
            self.logits_processors = []
            self.thinking_budget_criteria = []
        else:
            keep_arr = mx.array(keep, mx.int32)
            by_layer = _layer_by_layer(self.prompt_cache)  # Fork (M87 s3)
            for c in self.prompt_cache:
                if not (by_layer and _filter_kv_into_floor(c, keep_arr)):
                    c.filter(keep_arr)
                if by_layer:
                    _settle_layer(c)
            if self._next_tokens is not None:
                self._next_tokens = self._next_tokens[keep_arr]
            if self._current_tokens is not None:
                self._current_tokens = self._current_tokens[keep_arr]
            if self._current_lps is not None:
                self._current_lps = self._current_lps[keep_arr]
            if self._next_lps is not None:
                self._next_lps = self._next_lps[keep_arr]
            if self._next_top_idx is not None:
                self._next_top_idx = self._next_top_idx[keep_arr]
                self._next_top_lp = self._next_top_lp[keep_arr]
            if self._rope_deltas is not None:
                self._rope_deltas = self._rope_deltas[keep_arr]

    def _end_failed_rows(self) -> List[Response]:
        # Fork: fork-only helper, for rows that failed at the end of their prompt.
        failed = [
            self.Response(uid, None, 0.0, "error", error=self._row_errors[uid])
            for uid in self.uids
            if uid in self._row_errors
        ]
        if failed:
            self.filter(
                [i for i, uid in enumerate(self.uids) if uid not in self._row_errors]
            )
        return failed

    def next(self) -> List[Response]:
        """Generate the next batch of tokens."""
        _refuse_broken(self)  # Fork (M87 s3, A 5)
        failed = self._end_failed_rows()  # Fork
        if not self.uids:
            return failed

        tokens, lp_list, top_idx_list, top_lp_list = self._step()

        keep = []
        responses = []
        forced_next_tokens = [None] * len(self.uids)
        for i in range(len(self.uids)):
            finish_reason = None
            self._num_tokens[i] += 1
            tok = tokens[i]
            if (
                i < len(self.thinking_budget_criteria)
                and self.thinking_budget_criteria[i] is not None
            ):
                criteria = self.thinking_budget_criteria[i]
                criteria(tok)
                forced_next_tokens[i] = criteria.pop_forced_token_id()

            if self.stop_criteria(tok):
                finish_reason = "stop"
            elif self._num_tokens[i] >= self.max_tokens[i]:
                finish_reason = "length"

            # Fork: a row fails while the token after this one is prepared. This one
            # is valid, and a row that ends with it did not fail.
            error = self._row_errors.get(self.uids[i])
            if finish_reason is None and error is None:
                keep.append(i)

            top_lp = None
            if top_idx_list is not None:
                top_lp = list(zip(top_idx_list[i], top_lp_list[i]))

            responses.append(
                self.Response(
                    uid=self.uids[i],
                    token=tok,
                    token_logprob=lp_list[i] if lp_list is not None else 0.0,
                    finish_reason=finish_reason,
                    top_logprobs=top_lp,
                )
            )
            if finish_reason is None and error is not None:
                responses.append(
                    self.Response(self.uids[i], None, 0.0, "error", error=error)
                )

        has_forced_next_tokens = any(token is not None for token in forced_next_tokens)
        if has_forced_next_tokens:
            force_mask = mx.array(
                [token is not None for token in forced_next_tokens], dtype=mx.bool_
            )
            replacements = mx.array(
                [token if token is not None else 0 for token in forced_next_tokens],
                dtype=self._next_tokens.dtype,
            )
            self._next_tokens = mx.where(force_mask, replacements, self._next_tokens)

        if has_forced_next_tokens:
            mx.async_eval(self._next_tokens)

        if len(keep) < len(self.uids):
            self.filter(keep)

        return failed + responses

    @classmethod
    def empty(
        cls,
        model,
        sampler,
        stop_criteria,
        compute_logprobs=True,
        top_logprobs_k=0,
        greedy_sampling: bool = False,
    ):
        """Create an empty generation batch."""
        batch = cls.__new__(cls)
        batch.model = model
        batch._language_model = getattr(model, "language_model", model)
        batch.uids = []
        batch.prompt_cache = []
        batch.sampler = sampler
        batch.stop_criteria = stop_criteria
        batch.max_tokens = []
        batch._num_tokens = []
        batch.compute_logprobs = compute_logprobs
        batch.top_logprobs_k = top_logprobs_k
        batch.greedy_sampling = greedy_sampling
        batch.token_context = []
        batch.logits_processors = []
        batch.thinking_budget_criteria = []
        batch.seeds = None
        batch._row_errors = {}
        batch._current_tokens = None
        batch._current_lps = None
        batch._next_tokens = None
        batch._next_lps = None
        batch._next_top_idx = None
        batch._next_top_lp = None
        batch._rope_deltas = None
        return batch


class SpeculativeGenerationBatch:
    """GenerationBatch-compatible wrapper for server-side speculative decode."""

    is_speculative = True
    Response = GenerationBatch.Response

    def __init__(
        self,
        model: nn.Module,
        draft_model: nn.Module,
        draft_kind: str,
        uids: List[int],
        first_tokens: mx.array,
        prompt_cache: List[Any],
        sampler: Callable[[mx.array], mx.array],
        stop_criteria,
        max_tokens: List[int],
        hidden: mx.array,
        shared_kv_states: Optional[dict],
        prompt_tokens: mx.array,
        *,
        draft_block_size: Optional[int] = None,
        token_dtype: mx.Dtype = mx.int32,
        greedy_sampling: bool = False,
        thinking_budget_criteria: Optional[List[Any]] = None,
    ):
        self.model = model
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.uids = list(uids)
        self._all_uids = list(uids)
        self.first_tokens = first_tokens
        self.prompt_cache = prompt_cache
        self.sampler = sampler
        self.stop_criteria = stop_criteria
        self.max_tokens = list(max_tokens)
        self.hidden = hidden
        self.shared_kv_states = shared_kv_states
        self.prompt_tokens = prompt_tokens
        self.draft_block_size = draft_block_size
        self.token_dtype = token_dtype
        self.greedy_sampling = greedy_sampling
        self.thinking_budget_criteria = thinking_budget_criteria or []
        self._num_tokens = [0] * len(uids)
        self._finished = [False] * len(uids)
        self._sent_first = False
        self._rounds_iter = None
        # Fork: extend only the new no-budget DSpark path. The round-loop
        # path owns thinking criteria, and continuous state cannot carry them.
        self.can_extend = (
            draft_kind == "dflash"
            and getattr(getattr(draft_model, "config", None), "model_type", None)
            in ("mistral_large4_dspark", "inkling2_dspark")
            and not any(
                criteria is not None for criteria in self.thinking_budget_criteria
            )
            and (
                callable(getattr(draft_model, "draft_batch", None))
                or callable(getattr(draft_model, "draft_batch_greedy", None))
            )
            and all(
                callable(getattr(c, "extend", None))
                and callable(getattr(c, "filter", None))
                for c in prompt_cache
            )
        )
        self._batch_state = None
        self._batch_rows = list(range(len(uids)))
        self._pending_first = list(range(len(uids)))

    def _drive_criteria(self, row: int, token: int) -> None:
        # Fork (O40): the wrapper advances caller-owned criteria. DFlash and
        # Eagle3 advance their own criteria while accepting tokens.
        if self.draft_kind in ("dflash", "eagle3"):
            return
        if row < len(self.thinking_budget_criteria):
            criteria = self.thinking_budget_criteria[row]
            if criteria is not None:
                criteria(int(token))

    def __len__(self):
        return sum(not done for done in self._finished)

    def _refresh_uids(self):
        self.uids = [
            uid for uid, done in zip(self._all_uids, self._finished) if not done
        ]
        if not self.uids:
            self._release()

    def _release(self):
        # A finished batch stays installed as the generator's batch until the
        # next request's prefill completes; holding its prompt cache that long
        # keeps a dead copy of the whole context resident during that prefill.
        if self._rounds_iter is not None:
            self._rounds_iter.close()
            self._rounds_iter = None
        self.prompt_cache = []
        self.hidden = None
        self.shared_kv_states = None
        self.prompt_tokens = None
        self._batch_state = None
        self._batch_rows = []
        self._pending_first = []
        mx.clear_cache()

    def extract(self, uid):
        """Detach one speculative row without replaying its prompt or tokens."""
        if not self.can_extend:
            raise ValueError("This speculative decoder cannot extract individual rows")
        self._ensure_batch_state()
        index = self._all_uids.index(uid)
        row = copy.copy(self)
        row._batch_state = self._batch_state.snapshot(index)
        row.prompt_cache = row._batch_state.cache
        row.hidden = None
        row.shared_kv_states = None
        row.prompt_tokens = None
        for name in (
            "uids",
            "_all_uids",
            "max_tokens",
            "_num_tokens",
            "_finished",
            "thinking_budget_criteria",
        ):
            values = getattr(self, name)
            setattr(row, name, [values[index]] if values else [])
        row.first_tokens = mx.contiguous(self.first_tokens[index : index + 1])
        row._batch_rows = [0]
        row._pending_first = [0] if index in self._pending_first else []
        self.filter([i for i in range(len(self.uids)) if i != index])
        return row

    def extend(self, other: "SpeculativeGenerationBatch"):
        if len(self) == 0:
            self.__dict__.update(other.__dict__)
            return
        if self.can_extend and other.can_extend:
            self._ensure_batch_state()
            other._ensure_batch_state()
            self._batch_state.extend(other._batch_state)
            start = len(self._all_uids)
            incoming = list(range(start, start + len(other._all_uids)))
            self._all_uids.extend(other._all_uids)
            self.first_tokens = mx.concatenate([self.first_tokens, other.first_tokens])
            self.max_tokens.extend(other.max_tokens)
            self._num_tokens.extend(other._num_tokens)
            self._finished.extend(other._finished)
            self._batch_rows.extend(incoming)
            self._pending_first.extend(start + row for row in other._pending_first)
            self.thinking_budget_criteria.extend(other.thinking_budget_criteria)
            self._refresh_uids()
            return
        raise RuntimeError("Cannot extend an active speculative generation batch.")

    def filter(self, keep: List[int]):
        keep_uids = {self.uids[idx] for idx in keep}
        for i, uid in enumerate(self._all_uids):
            if uid not in keep_uids:
                self._finished[i] = True
        if self.can_extend:
            self._prune_batch_state()
        self._refresh_uids()

    def _ensure_batch_state(self):
        if self._batch_state is not None:
            return
        self._batch_state = make_speculative_batch(
            self.model,
            self.draft_model,
            self.prompt_cache,
            self.hidden,
            draft_kind=self.draft_kind,
            first_bonus=self.first_tokens,
            draft_block_size=self.draft_block_size,
            sampler=self.sampler,
            token_dtype=self.token_dtype,
            greedy_sampling=self.greedy_sampling,
            shared_kv_states=self.shared_kv_states,
            prompt_tokens=self.prompt_tokens,
            rope_deltas=getattr(self, "_rope_deltas", None),
        )
        self.hidden = self.shared_kv_states = self.prompt_tokens = None

    def _prune_batch_state(self):
        keep = [i for i, row in enumerate(self._batch_rows) if not self._finished[row]]
        if len(keep) != len(self._batch_rows):
            if self._batch_state is not None:
                self._batch_state.filter(keep)
            elif keep:
                indices = mx.array(keep, mx.int32)
                for cache in self.prompt_cache:
                    cache.filter(indices)
                self.hidden = self.hidden[indices]
                if self.prompt_tokens is not None:
                    self.prompt_tokens = self.prompt_tokens[indices]
                if self.shared_kv_states:
                    self.shared_kv_states = {
                        key: (keys[indices], values[indices])
                        for key, (keys, values) in self.shared_kv_states.items()
                    }
                if getattr(self, "_rope_deltas", None) is not None:
                    self._rope_deltas = self._rope_deltas[indices]
            rows = [self._batch_rows[i] for i in keep]
            pending = set(self._pending_first)
            self._pending_first = [i for i, row in enumerate(rows) if row in pending]
            self.first_tokens = self.first_tokens[mx.array(rows, mx.int32)]
            self._all_uids = [self._all_uids[row] for row in rows]
            self.max_tokens = [self.max_tokens[row] for row in rows]
            self._num_tokens = [self._num_tokens[row] for row in rows]
            if self.thinking_budget_criteria:
                self.thinking_budget_criteria = [
                    self.thinking_budget_criteria[row] for row in rows
                ]
            self._finished = [False] * len(rows)
            self._batch_rows = list(range(len(rows)))

    def _next_continuous(self):
        responses = []
        if self._pending_first:
            first = self.first_tokens.tolist()
            pending, self._pending_first = self._pending_first, []
            tokens = [
                first[row] if row in pending else None
                for row in range(len(self._all_uids))
            ]
            self._append_token_responses(responses, tokens)
            for row in pending:
                if (
                    self.thinking_budget_criteria
                    and self.thinking_budget_criteria[row] is not None
                ):
                    self.thinking_budget_criteria[row](first[row])
        else:
            self._ensure_batch_state()
            rows = self._batch_rows[:]
            budgets = [self.max_tokens[row] - self._num_tokens[row] for row in rows]
            emitted = self._batch_state.step(
                budgets,
                [self._num_tokens[row] for row in rows],
                self.thinking_budget_criteria,
            )
            for position in range(max(map(len, emitted))):
                tokens = [None] * len(self._all_uids)
                for row, values in zip(rows, emitted):
                    if position < len(values):
                        tokens[row] = values[position]
                self._append_token_responses(responses, tokens)
        self._prune_batch_state()
        self._refresh_uids()
        return responses

    def cache_states(self):
        return [c.state for c in self.prompt_cache if hasattr(c, "state")]

    def _finish_reason(self, row: int, token: int) -> Optional[str]:
        if self.stop_criteria(token):
            return "stop"
        if self._num_tokens[row] >= self.max_tokens[row]:
            return "length"
        return None

    def _append_token_responses(
        self,
        responses: List[GenerationBatch.Response],
        tok_list: List[Optional[int]],
    ) -> None:
        for row, token in enumerate(tok_list):
            if token is None or self._finished[row]:
                continue
            token = int(token)
            self._drive_criteria(row, token)
            self._num_tokens[row] += 1
            finish_reason = self._finish_reason(row, token)
            if finish_reason is not None:
                self._finished[row] = True
            responses.append(
                self.Response(
                    uid=self._all_uids[row],
                    token=token,
                    token_logprob=0.0,
                    finish_reason=finish_reason,
                )
            )

    def _start_rounds(self):
        if self._rounds_iter is not None:
            return

        def stop_check(seq_idx, token_id):
            return (
                self._finished[seq_idx]
                or self.stop_criteria(token_id)
                or self._num_tokens[seq_idx] >= self.max_tokens[seq_idx]
            )

        self._rounds_iter = run_speculative_server_rounds(
            self.model,
            self.draft_model,
            self.prompt_cache,
            self.hidden,
            draft_kind=self.draft_kind,
            first_bonus=self.first_tokens,
            max_tokens=max(self.max_tokens) if self.max_tokens else 0,
            sampler=self.sampler,
            draft_block_size=self.draft_block_size,
            token_dtype=self.token_dtype,
            stop_check=stop_check,
            greedy_sampling=self.greedy_sampling,
            shared_kv_states=self.shared_kv_states,
            eos_token_ids=None,
            prompt_tokens=self.prompt_tokens,
            row_ids=[0] * len(self._all_uids),
            thinking_budget_criteria=self.thinking_budget_criteria,
        )

    def next(self) -> List[GenerationBatch.Response]:
        if len(self) == 0:
            return []

        if self.can_extend:
            return self._next_continuous()

        responses: List[GenerationBatch.Response] = []
        if not self._sent_first:
            self._sent_first = True
            mx.eval(self.first_tokens)
            for row, token in enumerate(self.first_tokens.tolist()):
                if self._finished[row]:
                    continue
                token = int(token)
                self._drive_criteria(row, token)
                self._num_tokens[row] += 1
                finish_reason = self._finish_reason(row, token)
                if finish_reason is not None:
                    self._finished[row] = True
                responses.append(
                    self.Response(
                        uid=self._all_uids[row],
                        token=token,
                        token_logprob=0.0,
                        finish_reason=finish_reason,
                    )
                )
            self._refresh_uids()
            return responses

        self._start_rounds()
        try:
            tok_list, round_meta = next(self._rounds_iter)
        except StopIteration:
            for row, done in enumerate(self._finished):
                if not done:
                    self._finished[row] = True
                    responses.append(
                        self.Response(
                            uid=self._all_uids[row],
                            token=None,
                            token_logprob=0.0,
                            finish_reason="length",
                        )
                    )
            self._refresh_uids()
            return responses

        self._append_token_responses(responses, tok_list)
        while isinstance(round_meta, dict) and int(
            round_meta.get("round_pos", 0)
        ) + 1 < int(round_meta.get("round_len", 1)):
            try:
                tok_list, round_meta = next(self._rounds_iter)
            except StopIteration:
                break
            self._append_token_responses(responses, tok_list)

        self._refresh_uids()
        return responses


class PromptProcessingBatch:
    """
    Handles VLM prompt processing with inputs_embeds and chunked prefill.

    Processes prompt tokens incrementally (one chunk per step) to allow
    interleaving with generation for continuous batching. Transitions to
    a GenerationBatch when prompt processing is complete.
    """

    # Fork: carry per-request seeds and the full-cap cache floor through prefill.

    isolate_row_errors = False  # Fork: see BatchGenerator.

    def __init__(
        self,
        model: nn.Module,
        uids: List[int],
        input_ids: List[List[int]],
        max_tokens: List[int],
        inputs_embeds: mx.array,
        prompt_kwargs: dict,
        logits_processors: Optional[
            List[Optional[List[Callable[[mx.array, mx.array], mx.array]]]]
        ] = None,
        thinking_budget_criteria: Optional[List[Any]] = None,
        prefill_step_size: Optional[int] = DEFAULT_PREFILL_STEP_SIZE,
        kv_bits=None,
        kv_key_bits=None,
        kv_value_bits=None,
        kv_key_scheme=None,
        kv_value_scheme=None,
        kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
        kv_quant_scheme: str = DEFAULT_KV_QUANT_SCHEME,
        quantized_kv_start: int = 0,
        kv_prealloc_tokens: Optional[int] = None,
        warm_cache: Optional[List[Any]] = None,
        apc_meta: Optional[List[dict]] = None,
        apc_manager: Optional["_apc.APCManager"] = None,
        apc_coordinator: Optional["_apc.APCCoordinator"] = None,
        right_pad_per_row: Optional[List[int]] = None,
        suffix_lens: Optional[List[int]] = None,
        apc_mode: Optional[str] = None,
        draft_model: Optional[nn.Module] = None,
        draft_kind: Optional[str] = None,
        draft_block_size: Optional[int] = None,
        greedy_sampling: bool = False,
        seeds: Optional[List[Optional[int]]] = None,
    ):
        self.model = model
        self.uids = uids
        self._prompt_uids = list(uids)
        self.max_tokens = max_tokens
        self.prefill_step_size = prefill_step_size
        self._speculative_prefill = SpeculativePrefill(draft_kind, draft_model)
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.draft_block_size = draft_block_size
        self.greedy_sampling = greedy_sampling
        # Fork (O30): per-row declared seed, parallel to ``uids``. See
        # GenerationBatch.seeds for the None-handling contract.
        self.seeds = list(seeds) if seeds is not None else None

        lengths = [len(ids) for ids in input_ids]
        max_length = max(lengths)
        # ``input_ids`` here are the per-row prefill inputs — for warm-start
        # rows this is the suffix, for cold rows the full prompt. When
        # ``right_pad_per_row`` is set the rows are right-padded (used in
        # mixed warm/cold prefill so suffix RoPE positions align). Otherwise
        # we left-pad as before.
        self._right_pad_per_row = right_pad_per_row
        self._suffix_lens = suffix_lens or lengths
        self._left_padding_per_row: List[int]

        if right_pad_per_row is not None:
            # Right-pad each row to max_length (so the last `pad[i]` cells are
            # right-pad and need to be rolled into left-pad by finalize()).
            left_padding = [0] * len(input_ids)
            self._input_ids = _right_pad_prompts(input_ids, max_length=max_length)
        else:
            left_padding = [max_length - l for l in lengths]
            self._input_ids = _left_pad_prompts(input_ids, max_length=max_length)
        self._left_padding_per_row = list(left_padding)
        self._total_prompt_tokens = sum(lengths)
        self._processed_prompt_columns = 0
        self._finished_prompt_logits: dict[int, mx.array] = {}

        self.logits_processors = logits_processors or []
        self.thinking_budget_criteria = thinking_budget_criteria or []
        self._token_context = (
            [list(ids) for ids in input_ids]
            if self.logits_processors and any(self.logits_processors)
            else []
        )
        self._inputs_embeds = inputs_embeds
        self._prompt_kwargs = dict(prompt_kwargs or {})
        self._prompt_length_aware_keys: List[str] = []
        if self._prompt_kwargs and self._inputs_embeds is not None:
            prompt_batch = self._inputs_embeds.shape[0]
            prompt_len = self._inputs_embeds.shape[1]
            for k, v in self._prompt_kwargs.items():
                if (
                    isinstance(v, mx.array)
                    and _prompt_kwarg_batch_size(k, v) == prompt_batch
                    and _is_sequence_aligned_prompt_kwarg(k, v, prompt_len)
                ):
                    self._prompt_length_aware_keys.append(k)

        # APC metadata used for post-prefill block harvest (per-row).
        self._apc_meta = apc_meta or []
        self._image_spans = _prepare_image_prefill(
            model, input_ids, self._prompt_kwargs, left_padding
        )
        # A checkpoint picked for one row can fall inside another row's image.
        if self._image_spans:
            for i, meta in enumerate(self._apc_meta):
                if meta is None:
                    continue
                offset = left_padding[i] - int(meta.get("prefix_len") or 0)
                checkpoints = meta.get("checkpoint_lengths")
                if checkpoints is None:
                    checkpoints = [meta.get("checkpoint_len") or 0]
                meta["checkpoint_lengths"] = [
                    n
                    for n in checkpoints
                    if n > 0 and _can_split_prefill(self._image_spans, n + offset)
                ]
        self._apc_manager = apc_manager
        self._apc_coordinator = apc_coordinator
        self._prefill_extra_reserve_bytes = (
            apc_coordinator.manager.memory_plan.extra_reserve_bytes
            if apc_coordinator is not None
            else 0
        )
        self._apc_mode = apc_mode
        self._apc_harvest_enabled = True
        self._prompt_time_s = 0.0
        self._prompt_tokens_per_row: List[int] = []
        self._cached_tokens_per_row: List[int] = []
        for idx, suffix_len in enumerate(lengths):
            full_input_ids = None
            prefix_len = 0
            if idx < len(self._apc_meta) and self._apc_meta[idx] is not None:
                full_input_ids = self._apc_meta[idx].get("full_input_ids")
                prefix_len = int(self._apc_meta[idx].get("prefix_len") or 0)
            self._prompt_tokens_per_row.append(
                len(full_input_ids) if full_input_ids is not None else suffix_len
            )
            self._cached_tokens_per_row.append(prefix_len)

        if warm_cache is not None:
            self.prompt_cache = warm_cache
        elif draft_model is not None and draft_kind is not None:
            self.prompt_cache = make_speculative_prompt_cache(
                model,
                draft_kind=draft_kind,
                batch_size=len(input_ids),
                left_padding=left_padding,
                make_cache=lambda lm, lp: _make_cache(
                    lm,
                    lp,
                    kv_bits=kv_bits,
                    kv_key_bits=kv_key_bits,
                    kv_value_bits=kv_value_bits,
                    kv_key_scheme=kv_key_scheme,
                    kv_value_scheme=kv_value_scheme,
                    kv_group_size=kv_group_size,
                    kv_quant_scheme=kv_quant_scheme,
                    quantized_kv_start=quantized_kv_start,
                    prefill_length=max_length,
                    kv_prealloc_tokens=kv_prealloc_tokens,
                ),
            )
        elif (
            len(input_ids) == 1
            and right_pad_per_row is None
            and kv_bits is None
            and hasattr(model, "make_cache")
        ):
            self.prompt_cache = cache.make_prompt_cache(model)
            maybe_preallocate_kv_cache(self.prompt_cache, kv_prealloc_tokens)
        else:
            self.prompt_cache = _make_cache(
                model,
                left_padding,
                kv_bits=kv_bits,
                kv_key_bits=kv_key_bits,
                kv_value_bits=kv_value_bits,
                kv_key_scheme=kv_key_scheme,
                kv_value_scheme=kv_value_scheme,
                kv_group_size=kv_group_size,
                kv_quant_scheme=kv_quant_scheme,
                quantized_kv_start=quantized_kv_start,
                prefill_length=max_length,
                kv_prealloc_tokens=kv_prealloc_tokens,
            )

        # Declare per-row right-padding on each cache so finalize() can roll
        # it into left-padding once the prefill forward pass is complete.
        if right_pad_per_row is not None and any(right_pad_per_row):
            for c in self.prompt_cache:
                prepare = getattr(c, "prepare", None)
                if not callable(prepare):
                    # The admitting engine still owns the picks if construction fails.
                    raise RuntimeError(
                        "APC mixed prefill requires a prompt cache with prepare()"
                    )
                prepare(right_padding=right_pad_per_row, lengths=self._suffix_lens)

        # Fork (P369 round-3 F7): the policy sees the effective (plain, for mtp) setup.
        policy_draft_model, policy_draft_kind = _effective_prefill_draft(
            draft_model, draft_kind
        )
        self.prefill_step_size = _default_prefill_step_size_for_offload(
            self.model,
            self.prefill_step_size,
            policy_draft_model,
            DEFAULT_PREFILL_STEP_SIZE,
        )
        if self.prefill_step_size is not None:
            policy_kwargs = dict(self._prompt_kwargs)
            if policy_draft_model is not None and policy_draft_kind is not None:
                policy_kwargs.update(
                    speculative_prefill_kwargs(policy_draft_kind, policy_draft_model)
                )
            if not _chunked_prefill_enabled(
                self.model,
                input_ids=self._input_ids,
                inputs_embeds=self._inputs_embeds,
                prompt_cache=self.prompt_cache,
                draft_model=policy_draft_model,
                draft_kind=policy_draft_kind,
                prefill_kwargs=policy_kwargs,
            ):
                self.prefill_step_size = None

        if self._apc_coordinator is not None:
            self._apc_coordinator.prepare_prefill(
                self._prompt_tokens_per_row,
                prefix_lengths=self._cached_tokens_per_row,
                prefill_step_size=self.prefill_step_size,
                extra_reserve_bytes=self._prefill_extra_reserve_bytes,
            )

    def _activate_apc_memory_plan(self):
        # Other batch groups share this manager and can replace or clear its
        # transient plan between steps. Restore this prompt's shape first.
        if self._apc_coordinator is not None:
            self._apc_coordinator.manager.memory_plan.prepare(
                self._prompt_tokens_per_row,
                prefix_lengths=self._cached_tokens_per_row,
                chunk_size=self.prefill_step_size,
                extra_reserve_bytes=self._prefill_extra_reserve_bytes,
            )

    def __len__(self):
        return len(self.uids)

    def remove(self, uid):
        """Remove one prefill row without restarting the remaining prompts."""
        batch_size = len(self.uids)
        idx = self.uids.index(uid)
        keep = [i for i in range(batch_size) if i != idx]
        keep_arr = mx.array(keep, dtype=mx.int32)
        mx.eval(
            [c.state for c in self.prompt_cache],
            list(self._finished_prompt_logits.values()),
            self._speculative_prefill.chunks,
        )
        if self._apc_meta:
            self._release_apc_row(self._apc_meta[idx])

        for rows in (
            self.uids,
            self._prompt_uids,
            self.max_tokens,
            self.logits_processors,
            self.thinking_budget_criteria,
            self._token_context,
            self._left_padding_per_row,
            self._right_pad_per_row,
            self._suffix_lens,
            self._apc_meta,
            self._prompt_tokens_per_row,
            self._cached_tokens_per_row,
        ):
            if rows:
                rows.pop(idx)
        # Fork (O30): per-row seeds are fork-only state (upstream has none).
        if self.seeds is not None:
            self.seeds.pop(idx)
        self._finished_prompt_logits.pop(uid, None)
        self._speculative_prefill.filter(keep)
        self._total_prompt_tokens = sum(self._suffix_lens)

        if not keep:
            self.prompt_cache.clear()
        for c in self.prompt_cache:
            c.filter(keep_arr)
        self._input_ids = self._input_ids[keep_arr]
        if self._inputs_embeds is not None:
            self._inputs_embeds = self._inputs_embeds[keep_arr]
        for key, value in self._prompt_kwargs.items():
            if (
                isinstance(value, mx.array)
                and _prompt_kwarg_batch_size(key, value) == batch_size
            ):
                axis = 1 if _is_mrope_position_ids_prompt_kwarg(key, value) else 0
                self._prompt_kwargs[key] = mx.take(value, keep_arr, axis=axis)

    def _release_apc_row(self, meta):
        if self._apc_manager is not None and meta is not None:
            blocks = meta.pop("apc_blocks", None)
            if blocks:
                self._apc_manager.release(blocks)

    def _release_apc_meta_blocks(self):
        for meta in self._apc_meta:
            self._release_apc_row(meta)

    def _apc_uses_checkpoints(self) -> bool:
        coordinator = getattr(self, "_apc_coordinator", None)
        if coordinator is not None:
            return coordinator.is_checkpoint
        return self._apc_mode == "exact"

    def needs_processing(self):
        """True if prompt needs chunked processing before generate()."""
        if self._inputs_embeds is None or self.prefill_step_size is None:
            return self._next_apc_checkpoint_column() is not None
        if self._next_apc_checkpoint_column() is not None:
            return True
        # See the note in stream_generate: prompts at or below prefill_step_size
        # would otherwise skip chunking and materialize the full logits tensor.
        return self._inputs_embeds.shape[1] > 1

    def _apc_checkpoint_column_for_meta(
        self, batch_idx: int, meta: dict
    ) -> Optional[int]:
        checkpoint_len = self._apc_pending_checkpoint(meta)
        if (
            not self._apc_uses_checkpoints()
            or checkpoint_len <= 0
            or meta.get("checkpoint_done")
        ):
            return None
        prefix_len = int(meta.get("prefix_len", 0) or 0)
        if checkpoint_len <= prefix_len:
            meta["checkpoint_done"] = True
            return None
        if self._right_pad_per_row is not None:
            suffix_checkpoint = checkpoint_len - prefix_len
            if suffix_checkpoint >= self._suffix_lens[batch_idx]:
                return None
            return suffix_checkpoint
        return self._left_padding_per_row[batch_idx] + checkpoint_len - prefix_len

    def _apc_pending_checkpoint(self, meta: dict) -> int:
        lengths = meta.get("checkpoint_lengths")
        if lengths is None:
            return int(meta.get("checkpoint_len") or 0)
        processed = max(
            int(meta.get("prefix_len") or 0),
            int(meta.get("checkpoint_stored") or 0),
        )
        return next((n for n in lengths if n > processed), 0)

    def _next_apc_checkpoint_column(self) -> Optional[int]:
        if (
            self._apc_manager is None
            or not self._apc_uses_checkpoints()
            or not self._apc_meta
            or self._inputs_embeds is None
        ):
            return None
        start = self._processed_prompt_columns
        end = start + self._inputs_embeds.shape[1]
        next_col: Optional[int] = None
        for batch_idx, meta in enumerate(self._apc_meta):
            if meta is None:
                continue
            col = self._apc_checkpoint_column_for_meta(batch_idx, meta)
            if col is None or col <= start or col >= end:
                continue
            next_col = col if next_col is None else min(next_col, col)
        return next_col

    def _row_real_tokens_processed(self, batch_idx: int) -> int:
        meta = self._apc_meta[batch_idx]
        prefix_len = int(meta.get("prefix_len", 0) or 0)
        if self._right_pad_per_row is not None:
            suffix_done = min(
                self._suffix_lens[batch_idx],
                max(0, self._processed_prompt_columns),
            )
            return prefix_len + suffix_done
        real_done = (
            self._processed_prompt_columns - self._left_padding_per_row[batch_idx]
        )
        return prefix_len + min(self._suffix_lens[batch_idx], max(0, real_done))

    def _apc_prompt_cache_for_store(self, batch_idx: int) -> Optional[List[Any]]:
        return _apc.snapshot_prompt_cache_row(self.prompt_cache, batch_idx)

    def _store_apc_exact_checkpoints(self) -> None:
        if self._apc_manager is None or not self._apc_uses_checkpoints():
            return
        for batch_idx, meta in enumerate(self._apc_meta):
            if meta is None or meta.get("checkpoint_done"):
                continue
            checkpoint_len = self._apc_pending_checkpoint(meta)
            if checkpoint_len <= 0:
                continue
            if self._row_real_tokens_processed(batch_idx) != checkpoint_len:
                continue
            coordinator = getattr(self, "_apc_coordinator", None)
            if coordinator is not None:
                stored = coordinator.store_checkpoint(
                    meta["full_input_ids"][:checkpoint_len],
                    self.prompt_cache,
                    batch_idx=batch_idx,
                    extra_hash=meta.get("extra_hash", 0),
                )
            else:
                prompt_cache = self._apc_prompt_cache_for_store(batch_idx)
                if prompt_cache is None:
                    continue
                stored = self._apc_manager.store_exact_cache(
                    meta["full_input_ids"][:checkpoint_len],
                    prompt_cache,
                    extra_hash=meta.get("extra_hash", 0),
                )
            meta["checkpoint_stored"] = checkpoint_len
            meta["checkpoint_saved"] = meta.get("checkpoint_saved", False) or stored
            meta["checkpoint_done"] = (
                not self._apc_pending_checkpoint(meta)
                if "checkpoint_lengths" in meta
                else True
            )

    def _prompt_kwargs_for_step(self, n: Optional[int] = None) -> dict:
        if n is None or not self._prompt_length_aware_keys:
            return self._prompt_kwargs
        out = dict(self._prompt_kwargs)
        for k in self._prompt_length_aware_keys:
            out[k] = _slice_sequence_aligned_prompt_kwarg(k, out[k], stop=n)
        return out

    def prompt_step(self) -> int:
        """Process one chunk of the prompt. Returns tokens processed."""
        if not self.needs_processing():
            return 0

        self._activate_apc_memory_plan()
        step = self.prefill_step_size or self._inputs_embeds.shape[1]
        n = min(step, self._inputs_embeds.shape[1] - 1)
        # Finish shorter right-padded rows at a chunk boundary so we can keep
        # their last real token's logits before subsequent chunks consume pad.
        # Some models only return the final column's logits during prefill.
        start = self._processed_prompt_columns
        if self._right_pad_per_row is not None:
            pending_ends = [
                length
                for length in self._suffix_lens
                if length > start and _can_split_prefill(self._image_spans, length)
            ]
            if pending_ends:
                n = min(n, min(pending_ends) - start)
        checkpoint_col = self._next_apc_checkpoint_column()
        if checkpoint_col is not None:
            n = min(n, checkpoint_col - start)
        if n <= 0:
            return 0
        end = start + n
        # A shorter row may end inside a peer's image block. Keep that row's
        # last real logits when the entire block finishes.
        finished_rows = [
            i
            for i, length in enumerate(self._suffix_lens)
            if self._right_pad_per_row is not None and start < length <= end
        ]
        prompt_kwargs = {
            **self._prompt_kwargs_for_step(n),
            **self._speculative_prefill.kwargs,
            "logits_to_keep": 1
            + max((end - self._suffix_lens[i] for i in finished_rows), default=0),
        }
        output = self.model(
            self._input_ids[:, :n],
            cache=self.prompt_cache,
            inputs_embeds=self._inputs_embeds[:, :n],
            n_to_process=n,
            **prompt_kwargs,
        )
        self._speculative_prefill.append(output)
        if finished_rows:
            logits = output.logits if hasattr(output, "logits") else output
            for i in finished_rows:
                self._finished_prompt_logits[self.uids[i]] = mx.contiguous(
                    mx.array(logits[i, self._suffix_lens[i] - end - 1])
                )
            del logits
        # Unused lazy logits can retain previous KV buffers during admission.
        del output
        eval_targets = [c.state for c in self.prompt_cache]
        eval_targets.extend(
            self._finished_prompt_logits[self.uids[i]] for i in finished_rows
        )
        mx.async_eval(eval_targets)
        self._processed_prompt_columns += n
        if self._apc_coordinator is not None:
            self._apc_coordinator.observe_cache(
                self.prompt_cache,
                max(self._cached_tokens_per_row) + self._processed_prompt_columns,
                batch_size=len(self.uids),
            )
        self._store_apc_exact_checkpoints()
        self._inputs_embeds = self._inputs_embeds[:, n:]
        self._input_ids = self._input_ids[:, n:]
        for k in self._prompt_length_aware_keys:
            self._prompt_kwargs[k] = _slice_sequence_aligned_prompt_kwarg(
                k, self._prompt_kwargs[k], start=n
            )
        mx.clear_cache()
        return n

    def record_prompt_time(self, elapsed_s: float) -> None:
        self._prompt_time_s += max(0.0, float(elapsed_s))

    def prompt_progress(self) -> List[PromptProgress]:
        if self._prompt_time_s <= 0:
            return []
        return [
            PromptProgress(
                uid=uid,
                prompt_tokens=prompt_tokens,
                prompt_tps=prompt_tokens / self._prompt_time_s,
                prompt_time=self._prompt_time_s,
                cached_tokens=cached_tokens,
            )
            for uid, prompt_tokens, cached_tokens in zip(
                self._prompt_uids,
                self._prompt_tokens_per_row,
                self._cached_tokens_per_row,
            )
        ]

    def generate(
        self,
        sampler,
        stop_criteria,
        compute_logprobs=True,
        top_logprobs_k=0,
        allow_speculative=True,  # Fork (P369): False while a plain batch decodes
    ) -> GenerationBatch:
        """Process final tokens and transition to GenerationBatch."""
        self._activate_apc_memory_plan()
        # Fork (P369/M2, M5): speculate only where the speculative batch decodes
        # exactly as plain batching; otherwise fall back to GenerationBatch.
        is_speculative = False
        if self.draft_model is not None and self.draft_kind is not None:
            reason = (
                _speculation_fallback_reason(
                    self.draft_kind, self.logits_processors, self.seeds, sampler
                )
                if allow_speculative
                else "plain_batch_active"
            )
            if reason is None:
                is_speculative = True
            else:
                _record_speculation_fallback(reason, self.draft_kind)
        call_kwargs = dict(self._prompt_kwargs)
        # Fork (P369 round-2 F6): only a batch that WILL speculate asks the target
        # for the drafter's hidden / shared-KV outputs.
        if is_speculative:
            call_kwargs.update(
                speculative_prefill_kwargs(self.draft_kind, self.draft_model)
            )

        call_kwargs["logits_to_keep"] = 1 + max(
            (
                padding
                for i, padding in enumerate(self._right_pad_per_row or [])
                if self.uids[i] not in self._finished_prompt_logits
            ),
            default=0,
        )

        output = self.model(
            self._input_ids,
            cache=self.prompt_cache,
            inputs_embeds=self._inputs_embeds,
            **call_kwargs,
        )
        if not is_speculative:
            # Fork (P369 round-4 F11): this batch decodes plainly, so the chunks
            # captured for the drafter during prefill are unused; drop them (the
            # final forward above requested no capture, finish() would crash).
            self._speculative_prefill.chunks.clear()
        output = self._speculative_prefill.finish(output)
        logits = output.logits if hasattr(output, "logits") else output
        if self._right_pad_per_row is not None and any(self._right_pad_per_row):
            # Short rows may have finished in an earlier prefill chunk. Their
            # real-token logits no longer occur in this final padded chunk.
            logits = mx.stack(
                [
                    (
                        self._finished_prompt_logits[self.uids[i]]
                        if self.uids[i] in self._finished_prompt_logits
                        else logits[i, logits.shape[1] - 1 - padding]
                    )
                    for i, padding in enumerate(self._right_pad_per_row)
                ]
            )
            self._finished_prompt_logits.clear()
        else:
            logits = logits[:, -1, :]
        isolate, row_errors = self.isolate_row_errors, {}  # Fork: see _process_rows.
        if self.logits_processors and any(self.logits_processors):
            processed_logits, row_errors = _process_rows(
                logits,
                self.logits_processors,
                lambda i, processor, row: processor(
                    mx.array(self._token_context[i]), row
                ),
                isolate=isolate,
            )
            logits = mx.concatenate(processed_logits, axis=0)

        # Fork: per-request seed overrides apply on the exact plain path.
        first_tokens, logprobs = _sample_batch_tokens(
            logits,
            sampler,
            greedy=self.greedy_sampling,
            compute_logprobs=compute_logprobs,
            top_logprobs_k=top_logprobs_k,
            positions=[0] * len(self.uids),
            seeds=(None if is_speculative else _resolve_seeds(self.seeds, sampler)),
        )

        mx.async_eval(first_tokens)

        # Roll any right-padding into left-padding so the cache decoded by
        # GenerationBatch sees a canonical layout.
        if self._right_pad_per_row is not None and any(self._right_pad_per_row):
            for c in self.prompt_cache:
                finalize = getattr(c, "finalize", None)
                if not callable(finalize):
                    self._apc_harvest_enabled = False
                    self._release_apc_meta_blocks()
                    raise RuntimeError(
                        "APC mixed prefill requires a prompt cache with finalize()"
                    )
                finalize()
        if logger.isEnabledFor(logging.DEBUG) and os.environ.get("APC_DEBUG"):
            c0 = self.prompt_cache[0] if self.prompt_cache else None
            if c0 is not None:
                off = getattr(c0, "offset", None)
                lp = getattr(c0, "left_padding", None)
                logger.warning(
                    "post-prefill cache[0]: _idx=%s offset=%s left_padding=%s right_pad_per_row=%s suffix_lens=%s",
                    getattr(c0, "_idx", None),
                    off.tolist() if hasattr(off, "tolist") else off,
                    lp.tolist() if hasattr(lp, "tolist") else lp,
                    self._right_pad_per_row,
                    self._suffix_lens,
                )

        if is_speculative:
            gen_batch = SpeculativeGenerationBatch(
                model=self.model,
                draft_model=self.draft_model,
                draft_kind=self.draft_kind,
                uids=list(self.uids),
                first_tokens=first_tokens,
                prompt_cache=self.prompt_cache,
                sampler=sampler,
                stop_criteria=stop_criteria,
                max_tokens=list(self.max_tokens),
                hidden=speculative_hidden_state(self.draft_kind, output),
                shared_kv_states=(
                    output.shared_kv_states if self.draft_kind == "mtp" else None
                ),
                prompt_tokens=self._input_ids,
                draft_block_size=self.draft_block_size,
                token_dtype=self._input_ids.dtype,
                greedy_sampling=self.greedy_sampling,
                # Fork: the wrapper preserves caller-owned budget advancement
                # for the existing suffix path.
                thinking_budget_criteria=list(self.thinking_budget_criteria),
            )
            compute_logprobs = False
        else:
            gen_batch = GenerationBatch(
                model=self.model,
                uids=list(self.uids),
                inputs=first_tokens,
                prompt_cache=self.prompt_cache,
                sampler=sampler,
                stop_criteria=stop_criteria,
                max_tokens=list(self.max_tokens),
                top_logprobs_k=top_logprobs_k,
                greedy_sampling=self.greedy_sampling,
                token_context=[list(ctx) for ctx in self._token_context],
                logits_processors=list(self.logits_processors),
                thinking_budget_criteria=list(self.thinking_budget_criteria),
                seeds=(None if self.seeds is None else list(self.seeds)),
            )
            gen_batch._row_errors = {self.uids[i]: e for i, e in row_errors.items()}
            gen_batch.isolate_row_errors = isolate
        gen_batch.compute_logprobs = compute_logprobs

        if compute_logprobs and isinstance(gen_batch, GenerationBatch):
            gen_batch._next_lps = logprobs[
                mx.arange(first_tokens.shape[0]), first_tokens
            ]

        # Prime top-K buffers so the first token can emit top_logprobs too.
        if top_logprobs_k > 0 and isinstance(gen_batch, GenerationBatch):
            k = top_logprobs_k
            sort_idx = mx.argsort(logprobs, axis=-1)
            top_idx = sort_idx[..., -k:][..., ::-1].astype(mx.int32)
            top_lp = mx.take_along_axis(logprobs, top_idx, axis=-1)
            gen_batch._next_top_idx = top_idx
            gen_batch._next_top_lp = top_lp

        language_model = getattr(self.model, "language_model", self.model)
        rope_deltas = self._capture_rope_deltas_from_prompt_kwargs(
            call_kwargs, language_model, len(gen_batch.uids)
        )
        if rope_deltas is not None:
            gen_batch._rope_deltas = rope_deltas

        # Final prefill produces the first generated token and mutates the
        # prompt cache. Materialize that boundary before the decode loop so
        # the first decode step does not inherit the full lazy prefill graph.
        cache_states = []
        for c in self.prompt_cache:
            try:
                cache_states.append(c.state)
            except (AttributeError, TypeError):
                pass
        eval_targets = [first_tokens]
        if cache_states:
            eval_targets.append(cache_states)
        if compute_logprobs and isinstance(gen_batch, GenerationBatch):
            eval_targets.append(gen_batch._next_lps)
        if top_logprobs_k > 0 and isinstance(gen_batch, GenerationBatch):
            eval_targets.extend([gen_batch._next_top_idx, gen_batch._next_top_lp])
        if rope_deltas is not None:
            eval_targets.append(rope_deltas)
        mx.eval(*eval_targets)

        # APC: harvest the post-prefill K/V into hashed blocks. Done after the
        # final prefill forward but before the cache references are released
        # so the block tensors snapshot the prompt prefix.
        if (
            self._apc_manager is not None
            and self._apc_meta
            and self._apc_harvest_enabled
        ):
            try:
                for batch_idx, meta in enumerate(self._apc_meta):
                    if meta is None:
                        continue
                    if self._apc_uses_checkpoints() and (
                        meta.get("checkpoint_saved") or meta.get("prefix_len", 0) > 0
                    ):
                        # A third, full-prompt copy would evict the intermediate
                        # checkpoint from the default two-entry LRU. The guard
                        # checkpoint also serves conversation extensions.
                        self._release_apc_row(meta)
                        continue
                    coordinator = getattr(self, "_apc_coordinator", None)
                    if coordinator is not None:
                        coordinator.commit(
                            self.prompt_cache,
                            meta["full_input_ids"],
                            batch_idx=batch_idx,
                            extra_hash=meta.get("extra_hash", 0),
                            skip_first_n_tokens=meta.get("prefix_len", 0),
                        )
                    elif self._apc_mode == "exact":
                        prompt_cache = self._apc_prompt_cache_for_store(batch_idx)
                        if prompt_cache is not None:
                            self._apc_manager.store_exact_cache(
                                meta["full_input_ids"],
                                prompt_cache,
                                extra_hash=meta.get("extra_hash", 0),
                            )
                    else:
                        _apc.commit_prefix_blocks(
                            self._apc_manager,
                            self.prompt_cache,
                            meta["full_input_ids"],
                            batch_idx=batch_idx,
                            extra_hash=meta.get("extra_hash", 0),
                            skip_first_n_tokens=meta.get("prefix_len", 0),
                        )
                    self._release_apc_row(meta)
            except Exception as e:
                logger.warning("APC harvest failed during batched prefill: %s", e)
                # Best effort — release any acquired prefix blocks.
                self._release_apc_meta_blocks()

        self.uids = []
        self.prompt_cache = []
        self._token_context = []
        self.logits_processors = []
        self._apc_meta = []
        return gen_batch

    @property
    def total_prompt_tokens(self):
        return self._total_prompt_tokens

    @staticmethod
    def _capture_rope_deltas(language_model, B: int):
        if not hasattr(language_model, "_rope_deltas"):
            return None
        rope_deltas = language_model._rope_deltas
        if rope_deltas is None:
            return mx.zeros((B, 1), dtype=mx.int32)
        return PromptProcessingBatch._normalize_rope_deltas(rope_deltas, B)

    @staticmethod
    def _capture_rope_deltas_from_prompt_kwargs(
        prompt_kwargs: dict, language_model, B: int
    ):
        rope_deltas = (prompt_kwargs or {}).get("rope_deltas")
        if isinstance(rope_deltas, mx.array):
            return PromptProcessingBatch._normalize_rope_deltas(rope_deltas, B)
        return PromptProcessingBatch._capture_rope_deltas(language_model, B)

    @staticmethod
    def _normalize_rope_deltas(rope_deltas: mx.array, B: int):
        if rope_deltas.ndim == 0:
            rope_deltas = rope_deltas.reshape(1, 1)
        elif rope_deltas.ndim == 1:
            rope_deltas = rope_deltas[:, None]
        # Falcon OCR emits a singleton meant to broadcast across rows.
        if rope_deltas.shape[0] == 1 and B > 1:
            rope_deltas = mx.broadcast_to(rope_deltas, (B, 1))
        if rope_deltas.shape[0] != B:
            if rope_deltas.shape[0] > B:
                rope_deltas = rope_deltas[:B]
            else:
                pad = B - rope_deltas.shape[0]
                rope_deltas = mx.concatenate(
                    [
                        rope_deltas,
                        mx.broadcast_to(rope_deltas[-1:], (pad, rope_deltas.shape[1])),
                    ],
                    axis=0,
                )
        return rope_deltas


class BatchGenerator:
    """
    Continuous batching with separate prompt processing and generation phases.

    ``prefill_step_size`` is a shared prompt-token budget, including padding.
    While peers decode, prompt work is additionally capped at 256 tokens.
    Models requiring unchunked prefill retain their existing policy.

    Streaming callers should publish decode_step() responses before calling
    prefill_step(). next() advances both phases and returns
    (prompt_responses, generation_responses) where:
    - prompt_responses contains completed prompt-batch timing stats
    - generation_responses is a list of GenerationBatch.Response objects
    """

    # Fork: per-request seeds, lazy thread stream and cache capacity floor.
    # APC remains disabled when a drafter is active.

    def __init__(
        self,
        model,
        processor,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        stop_tokens: Optional[set] = None,
        sampler: Optional[Callable[[mx.array], mx.array]] = None,
        completion_batch_size: int = DEFAULT_COMPLETION_BATCH_SIZE,
        prefill_batch_size: int = DEFAULT_PREFILL_BATCH_SIZE,
        prefill_step_size: Optional[int] = DEFAULT_PREFILL_STEP_SIZE,
        prompt_cache=None,
        kv_bits=None,
        kv_key_bits=None,
        kv_value_bits=None,
        kv_key_scheme=None,
        kv_value_scheme=None,
        kv_group_size: int = DEFAULT_KV_GROUP_SIZE,
        kv_quant_scheme: str = DEFAULT_KV_QUANT_SCHEME,
        quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
        kv_prealloc_tokens: Optional[int] = None,
        compute_logprobs: bool = True,
        top_logprobs_k: int = 0,
        logits_processors: Optional[
            List[Callable[[mx.array, mx.array], mx.array]]
        ] = None,
        stream=None,
        apc_manager: Optional["_apc.APCManager"] = None,
        draft_model: Optional[nn.Module] = None,
        draft_kind: Optional[str] = None,
        draft_block_size: Optional[int] = None,
        greedy_sampling: bool = False,
        manage_wired_limit: bool = True,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.processor = processor
        self.kv_bits = kv_bits_for_model(model, kv_bits)
        self.kv_key_bits = kv_key_bits
        self.kv_value_bits = kv_value_bits
        self.kv_key_scheme = kv_key_scheme
        self.kv_value_scheme = kv_value_scheme
        self.kv_group_size = kv_group_size
        self.kv_quant_scheme = kv_quant_scheme
        self.quantized_kv_start = quantized_kv_start
        # Fork: preserve the server's full-cap floor on the unified batch route.
        self.kv_prealloc_tokens = kv_prealloc_tokens
        self.compute_logprobs = compute_logprobs
        self.top_logprobs_k = top_logprobs_k
        self.logits_processors = logits_processors or []
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.draft_block_size = draft_block_size
        self.greedy_sampling = greedy_sampling or sampler is None
        # Fork (P369 round-5 F17): only a drafter that can actually speculate in
        # batches restricts logprobs / APC; batched mtp always decodes plainly.
        if _effective_prefill_draft(self.draft_model, self.draft_kind)[0] is not None:
            apc_manager = None
            compute_logprobs = False
            top_logprobs_k = 0
            self.compute_logprobs = False
            self.top_logprobs_k = 0
        self.apc = (
            _apc.APCCoordinator(apc_manager, model) if apc_manager is not None else None
        )
        if self.apc is not None and not self.apc.enabled:
            self.apc = None
            apc_manager = None
        # Compatibility attribute for callers/tests that still inspect it.
        self.apc_mode = self.apc.legacy_mode if self.apc is not None else None
        self.apc_manager = apc_manager
        self.tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        self.sampler = sampler or (lambda x: mx.argmax(x, axis=-1))
        self.uid_count = 0
        self._resume_inputs = {}
        self.prefill_step_size = prefill_step_size
        self.prefill_batch_size = prefill_batch_size
        self.completion_batch_size = completion_batch_size

        self._stream = stream or _get_generation_stream()

        self.tokenizer.stopping_criteria.add_eos_token_ids(stop_tokens)

        self._generation_batch = GenerationBatch.empty(
            self.model,
            self.sampler,
            self.tokenizer.stopping_criteria,
            compute_logprobs=self.compute_logprobs,
            top_logprobs_k=self.top_logprobs_k,
            greedy_sampling=self.greedy_sampling,
        )
        self._prompt_batch: Optional[PromptProcessingBatch] = None
        self._unprocessed_sequences = []
        self._zero_budget_uids = []  # Fork (P369 round-5 F16)

        self._prompt_tokens_counter = 0
        self._prompt_time_counter = 0
        self._gen_tokens_counter = 0
        self._steps_counter = 0
        self._cache_eval_interval = _get_batch_cache_eval_interval()

        self._wire_stack = contextlib.ExitStack()
        if manage_wired_limit:
            self._wire_stack.enter_context(wired_limit(model, [self._stream]))

    # ---------------- APC integration helpers ----------------
    # Keys that are APC-only metadata; stripped from ``prompt_kwargs`` before
    # the merged kwargs are passed to the language model forward.
    _APC_PRIVATE_KEYS = APC_PRIVATE_PROMPT_KEYS

    def _apc_extra_hash(self, prompt_kwargs: dict) -> int:
        """Salt for the APC hash chain."""
        if self.apc_manager is None:
            return 0
        if prompt_kwargs is None:
            prompt_kwargs = {}
        precomputed = prompt_kwargs.get("_apc_semantic_hash")
        if precomputed is not None:
            return int(precomputed)
        img = prompt_kwargs.get("_apc_image_hash")
        if img is None:
            pixel_values = prompt_kwargs.get("pixel_values")
            img = _apc.hash_image_payload(pixel_values=pixel_values, image_ref=None)
        tenant = prompt_kwargs.get("_apc_tenant")
        return _apc.semantic_extra_hash(
            tenant=tenant,
            image_hash=img,
            media={
                "audio": prompt_kwargs.get("input_features"),
                "video": prompt_kwargs.get("pixel_values_videos"),
                "second_per_grid_ts": _apc.video_timing_key(prompt_kwargs),
                "embeddings": prompt_kwargs.get("inputs_embeds"),
                "masks": prompt_kwargs.get("attention_mask"),
            },
            model=getattr(self, "model", None),
            processor=getattr(self, "processor", None),
        )

    def _apc_media_token_ids(self) -> set[int]:
        config = getattr(self.model, "config", None)
        ids = _apc.multimodal_token_ids_from_config(config)
        image_token = getattr(self.model, "bidirectional_image_token_id", None)
        if isinstance(image_token, int):
            ids.add(image_token)
        return ids

    def _apc_safe_prefix_lookup_min(self, ids_list: List[int]) -> int:
        safe_min = _apc.media_safe_prefix_min(ids_list, self._apc_media_token_ids())
        return max(0, safe_min - 1)

    def _apc_suffix_is_text_only(self, ids_list: List[int], prefix_len: int) -> bool:
        return _apc.prefix_leaves_text_only_suffix(
            ids_list,
            prefix_len,
            self._apc_media_token_ids(),
        )

    def _apc_prefix_has_media_tokens(
        self, ids_list: List[int], prefix_len: int
    ) -> bool:
        return _apc.prefix_contains_media_tokens(
            ids_list,
            prefix_len,
            self._apc_media_token_ids(),
        )

    def _apc_exact_checkpoint_len(self, ids_list: List[int]) -> int:
        coordinator = getattr(self, "apc", None)
        if coordinator is not None:
            return coordinator.checkpoint_len(ids_list, self._apc_media_token_ids())
        if self.apc_manager is None or getattr(self, "apc_mode", "block") != "exact":
            return 0
        return _apc.adjust_prefix_to_text_suffix_boundary(
            ids_list,
            len(ids_list) - self.apc_manager.exact_cache_guard_tokens,
            self._apc_media_token_ids(),
            max_prefix_tokens=len(ids_list) - 1,
        )

    def _apc_exact_checkpoint_lengths(
        self, ids_list: List[int], extra_hash: int = 0, stable_prefix_len: int = 0
    ) -> List[int]:
        coordinator = getattr(self, "apc", None)
        if coordinator is not None:
            return coordinator.checkpoint_lengths(
                ids_list,
                self._apc_media_token_ids(),
                extra_hash=extra_hash,
                stable_prefix_len=stable_prefix_len,
            )
        boundary = self._apc_exact_checkpoint_len(ids_list)
        return [boundary] if boundary > 0 else []

    def _apc_pick_for(self, sequence, *, defer_on_pressure=False) -> Optional[dict]:
        """Look up an APC prefix for ``sequence``. Returns dict with matched
        blocks + suffix metadata when there is a usable hit, else None.
        """
        if self.apc_manager is None:
            return None
        uid, ids_list, max_toks, prompt_kwargs, lps, criteria, seed = sequence
        if not ids_list or len(ids_list) < 2:
            return None
        coordinator = getattr(self, "apc", None)
        lookup_kwargs = {
            "defer_on_pressure": defer_on_pressure,
            "extra_hash": self._apc_extra_hash(prompt_kwargs or {}),
            "safe_lookup_min": self._apc_safe_prefix_lookup_min(ids_list),
            "suffix_is_text_only": lambda pl: self._apc_suffix_is_text_only(
                ids_list, pl
            ),
            "prefix_has_media": lambda pl: self._apc_prefix_has_media_tokens(
                ids_list, pl
            ),
        }
        if coordinator is not None:
            return coordinator.lookup(ids_list, **lookup_kwargs)
        return _apc.apc_lookup_plan(
            self.apc_manager,
            ids_list,
            apc_mode=getattr(self, "apc_mode", "block"),
            **lookup_kwargs,
        )

    def _release_prefill_pick(self, pick):
        if pick is not None:
            self.apc_manager.release(pick.get("matched_blocks", []))
            pick.clear()

    def _admit_prefill(self, sequences):
        """Select a fitting cohort before padding inputs or merging caches.

        Only inspect the oldest candidate window. Deferred rows keep their
        queue position, so later arrivals cannot continually bypass them.
        Picks live only for this admission attempt; no extra paused cache pool.
        """
        coordinator = getattr(self, "apc", None)
        if coordinator is None:
            # Start with the oldest queued request, then group comparable
            # lengths within the candidate window to avoid excessive padding.
            def bucket(sequence):
                length = len(sequence[1])
                return 0 if length <= 512 else (length - 1).bit_length()

            oldest_bucket = bucket(sequences[0])
            return [s for s in sequences if bucket(s) == oldest_bucket], None
        # Extending the shared decode cache copies its existing rows too.
        live = getattr(getattr(self, "_generation_batch", None), "prompt_cache", None)
        merge_reserve = _apc._cache_nbytes(live)
        candidates = []
        try:
            for sequence in sequences:
                # Restore each row against its own footprint. The actual padded
                # cohort is admitted below, after its prefix lengths are known.
                coordinator.prepare_prefill(
                    len(sequence[1]),
                    prefill_step_size=self._prefill_chunk_size(1),
                    extra_reserve_bytes=merge_reserve,
                )
                try:
                    pick = self._apc_pick_for(sequence, defer_on_pressure=True)
                except _apc.APCAdmissionError:
                    continue
                candidates.append((sequence, pick))
            if not candidates:
                return [], []
            suffix = lambda item: len(item[0][1]) - (
                item[1]["prefix_len"] if item[1] else 0
            )
            priority = getattr(self, "_prefill_priority_uid", None)
            anchor = next((item for item in candidates if item[0][0] == priority), None)
            length = (
                suffix(anchor) if anchor is not None else min(map(suffix, candidates))
            )
            minimum = max(1, length // 2) if anchor is not None else 1
            limit = max(32, 2 * length)
            selected = []
            for item in candidates:
                if minimum <= suffix(item) <= limit:
                    selected.append(item)
                else:
                    self._release_prefill_pick(item[1])
            candidates = selected
            while candidates:
                admitted = coordinator.prepare_prefill(
                    [len(s[1]) for s, _ in candidates],
                    prefill_step_size=self._prefill_chunk_size(len(candidates)),
                    prefix_lengths=[p["prefix_len"] if p else 0 for _, p in candidates],
                    extra_reserve_bytes=merge_reserve,
                )
                if admitted:
                    admitted_uids = {s[0] for s, _ in candidates}
                    self._prefill_priority_uid = next(
                        (s[0] for s in sequences if s[0] not in admitted_uids), None
                    )
                    return [s for s, _ in candidates], [p for _, p in candidates]
                self._release_prefill_pick(candidates.pop()[1])
            return [], []
        except BaseException:
            for _, pick in candidates:
                self._release_prefill_pick(pick)
            raise

    # Fork (C485): the engines beside this one, set by the server for one step. The
    # server gives each sampling configuration its own engine; together they follow
    # the prefill, speculation and memory rules of the one engine they replace.
    peers: Tuple["BatchGenerator", ...] = ()

    def _peer_batches(self) -> List[Any]:
        """The peers' batches that are decoding."""
        return [p._generation_batch for p in self.peers if len(p._generation_batch)]

    def _prefill_blocked(self) -> bool:
        """Whether a running batch or another prompt must finish first."""
        # Such a decoder keeps state on the drafter or the model between steps.
        return any(
            getattr(batch, "is_speculative", False)
            and not getattr(batch, "can_extend", False)
            and len(batch) > 0
            for batch in (self._generation_batch, *self._peer_batches())
        ) or any(peer._prompt_batch is not None for peer in self.peers)

    # Fork: an error in one row's logits processors ends that row, with a response that
    # carries it. A server sets this; other callers get the exception. Distributed ranks
    # must not set it: a rank that drops a row alone would step another batch shape.
    isolate_row_errors = False

    def _prompts_in_turn(self) -> List[tuple]:
        """The waiting prompts older than every prompt that waits beside this engine.

        Ids follow arrival. A younger prompt stays, also when the oldest one here waits
        for memory: a steady flow of short prompts must not hold back a peer's.
        """
        waiting = self._unprocessed_sequences
        first = min(
            (s[0] for p in self.peers for s in p._unprocessed_sequences), default=None
        )
        return waiting if first is None else [s for s in waiting if s[0] < first]

    def _prefill_chunk_size(self, batch_size: int, *, fallback=None) -> Optional[int]:
        budget = (
            self.prefill_step_size if self.prefill_step_size is not None else fallback
        )
        if budget is None:
            return None
        if len(getattr(self, "_generation_batch", ())) or self._peer_batches():
            budget = min(budget, 256)
        return max(1, budget // batch_size)

    def _build_mixed_prompt_batch(
        self, sequences: List[tuple], picks=None
    ) -> Optional["PromptProcessingBatch"]:
        """Build a multi-row PromptProcessingBatch admitting ``sequences``.

        Each row is independently looked up in APC. Warm rows have their
        suffixes prefilled against pre-populated K/V; cold rows prefill from
        scratch in the same batch. Right-padding aligns RoPE positions
        across rows with different prefix/suffix lengths.

        Returns ``None`` if APC is disabled (in which case the caller should
        use the cold-only path).
        """
        if self.apc_manager is None:
            return None

        if picks is None:
            picks = [self._apc_pick_for(s) for s in sequences]
        any_warm = any(p is not None for p in picks)
        if not any_warm:
            return None  # caller falls back to cold-only path

        uids = [s[0] for s in sequences]
        full_ids = [list(s[1]) for s in sequences]
        max_tokens_list = [s[2] for s in sequences]
        prompt_kwargs_list = [s[3] for s in sequences]
        logits_processors = [s[4] for s in sequences]
        thinking_budget_criteria = [s[5] for s in sequences]
        seeds_list = [
            s[6] if len(s) > 6 else None for s in sequences
        ]  # Fork (O30): seed slot

        # Per-row prefix length and suffix tokens
        prefix_lens = [p["prefix_len"] if p else 0 for p in picks]
        suffix_ids_list = [full_ids[i][prefix_lens[i] :] for i in range(len(sequences))]
        suffix_lens = [len(s) for s in suffix_ids_list]

        max_suffix_len = max(suffix_lens)
        right_pad_per_row = [max_suffix_len - s for s in suffix_lens]

        # Source inputs_embeds: every row's prompt_kwargs holds the full-prompt
        # embeddings. Slice to suffix per-row, right-pad to max_suffix_len, stack.
        suffix_embeds_per_row: List[mx.array] = []
        for i, kw in enumerate(prompt_kwargs_list):
            if kw is None or kw.get("inputs_embeds") is None:
                raise ValueError("APC mixed prefill requires precomputed inputs_embeds")
            full = kw["inputs_embeds"]  # [1, full_len, D]
            suff = full[:, prefix_lens[i] :, :]
            pad = right_pad_per_row[i]
            if pad > 0:
                pad_emb = mx.zeros(
                    (suff.shape[0], pad, suff.shape[-1]), dtype=suff.dtype
                )
                suff = mx.concatenate([suff, pad_emb], axis=1)
            suffix_embeds_per_row.append(suff)
        inputs_embeds = mx.concatenate(suffix_embeds_per_row, axis=0)

        # Merge prompt-side kwargs (excluding inputs_embeds, which we've just
        # rebuilt). Per-batch tensors get concatenated across rows; scalars
        # take the first row's value (matches the existing cold-only path).
        # APC-private keys (e.g. tenant salt) are dropped — they're consumed
        # in _apc_extra_hash, never forwarded to the model.
        merged_kwargs: dict = {}
        per_row_keys: dict = {}
        batch_size = len(prompt_kwargs_list)
        for i, kw in enumerate(prompt_kwargs_list):
            if not kw:
                continue
            full_len = len(full_ids[i])
            prefix_len = prefix_lens[i]
            right_pad = right_pad_per_row[i]
            for k, v in kw.items():
                if k == "inputs_embeds" or k in self._APC_PRIVATE_KEYS:
                    continue
                if isinstance(v, mx.array) and _prompt_kwarg_batch_size(k, v) >= 1:
                    row_v = _prompt_kwarg_row(k, v, i, batch_size)
                    if _is_sequence_aligned_prompt_kwarg(k, row_v, full_len):
                        row_v = _slice_sequence_aligned_prompt_kwarg(
                            k, row_v, start=prefix_len
                        )
                        row_v = _pad_sequence_aligned_prompt_kwarg(
                            k,
                            row_v,
                            max_suffix_len,
                            left=False,
                        )
                    per_row_keys.setdefault(k, []).append((i, row_v))
                elif k not in merged_kwargs:
                    merged_kwargs[k] = v
        for k, vs in per_row_keys.items():
            merged_kwargs[k] = _concat_prompt_kwarg_rows(
                k, _align_per_row_prompt_kwargs(k, vs, batch_size)
            )

        apc_mode = getattr(self, "apc_mode", "block")
        # Warm-restored layers must match the types live `_make_cache` builds,
        # or continuous-batching `extend` can try to join differently-typed
        # peers (e.g. a cold quantized row joining an exact float one). The
        # policy carries bits + group_size + scheme (and the key/value split
        # when overridden) so the backend choice matches.
        _quant_policy = kv_quant_from_legacy(
            self.kv_bits,
            self.kv_quant_scheme,
            self.kv_group_size,
            getattr(self, "kv_key_bits", None),
            getattr(self, "kv_value_bits", None),
            getattr(self, "kv_key_scheme", None),
            getattr(self, "kv_value_scheme", None),
        )
        _quant_cfg = _quant_policy.to_config() if _quant_policy is not None else None
        coordinator = getattr(self, "apc", None)
        if coordinator is not None:
            warm_cache, _ = coordinator._merge_and_release_cache_rows(
                picks,
                prefix_lens,
                kv_quant_config=_quant_cfg,
            )
        elif apc_mode == "exact":
            row_caches = [
                p["warm_cache"] if p is not None else self.model.make_cache()
                for p in picks
            ]
            warm_cache, _ = _apc._merge_and_release_cache_rows(
                row_caches,
                prefix_lens,
                kv_quant_config=_quant_cfg,
            )
        else:
            num_layers = (
                len(self.model.make_cache())
                if hasattr(self.model, "make_cache")
                else len(self.model.layers)
            )
            warm_cache, _ = _apc.make_warm_batch_kv_cache_multi(
                picks,
                num_layers=num_layers,
                kv_quant_config=_quant_cfg,
            )
        if warm_cache is None:
            # A restorable cache may not support batch merging. Recompute it;
            # genuine memory pressure is raised separately by the coordinator.
            return None

        apc_meta = [
            {
                "full_input_ids": full_ids[i],
                "prefix_len": prefix_lens[i],
                "extra_hash": (
                    picks[i]["extra_hash"]
                    if picks[i]
                    else self._apc_extra_hash(prompt_kwargs_list[i] or {})
                ),
                "apc_blocks": picks[i].get("matched_blocks", []) if picks[i] else [],
                "checkpoint_len": self._apc_exact_checkpoint_len(full_ids[i]),
                "checkpoint_lengths": self._apc_exact_checkpoint_lengths(
                    full_ids[i],
                    self._apc_extra_hash(prompt_kwargs_list[i] or {}),
                    (prompt_kwargs_list[i] or {}).get("_apc_checkpoint_len", 0),
                ),
            }
            for i in range(len(sequences))
        ]

        prompt_batch_cls = _generate_module_override(
            "PromptProcessingBatch", PromptProcessingBatch
        )
        return prompt_batch_cls(
            model=self.model,
            uids=uids,
            input_ids=suffix_ids_list,
            max_tokens=max_tokens_list,
            inputs_embeds=inputs_embeds,
            prompt_kwargs=merged_kwargs,
            logits_processors=logits_processors,
            thinking_budget_criteria=thinking_budget_criteria,
            prefill_step_size=self._prefill_chunk_size(len(sequences)),
            kv_bits=self.kv_bits,
            kv_prealloc_tokens=getattr(self, "kv_prealloc_tokens", None),
            kv_key_bits=getattr(self, "kv_key_bits", None),
            kv_value_bits=getattr(self, "kv_value_bits", None),
            kv_key_scheme=getattr(self, "kv_key_scheme", None),
            kv_value_scheme=getattr(self, "kv_value_scheme", None),
            kv_group_size=self.kv_group_size,
            kv_quant_scheme=self.kv_quant_scheme,
            quantized_kv_start=getattr(
                self, "quantized_kv_start", DEFAULT_QUANTIZED_KV_START
            ),
            warm_cache=warm_cache,
            apc_meta=apc_meta,
            apc_manager=self.apc_manager,
            apc_coordinator=getattr(self, "apc", None),
            right_pad_per_row=right_pad_per_row,
            suffix_lens=suffix_lens,
            apc_mode=apc_mode,
            draft_model=getattr(self, "draft_model", None),
            draft_kind=getattr(self, "draft_kind", None),
            draft_block_size=getattr(self, "draft_block_size", None),
            greedy_sampling=getattr(self, "greedy_sampling", False),
            seeds=seeds_list,
        )

    def _build_apc_meta_for_cold(
        self,
        input_ids_list: List[List[int]],
        prompt_kwargs_list: List[Optional[dict]],
    ) -> Optional[List[Optional[dict]]]:
        """Build per-row harvest metadata for a cold-prefill batch so the
        produced K/V are added to APC after prefill.
        """
        if self.apc_manager is None:
            return None
        meta: List[Optional[dict]] = []
        for ids_list, kw in zip(input_ids_list, prompt_kwargs_list):
            extra_hash = self._apc_extra_hash(kw or {})
            meta.append(
                {
                    "full_input_ids": list(ids_list),
                    "prefix_len": 0,
                    "extra_hash": extra_hash,
                    "apc_blocks": [],
                    "checkpoint_len": self._apc_exact_checkpoint_len(list(ids_list)),
                    "checkpoint_lengths": self._apc_exact_checkpoint_lengths(
                        list(ids_list),
                        extra_hash,
                        (kw or {}).get("_apc_checkpoint_len", 0),
                    ),
                }
            )
        return meta

    @property
    def stream(self):
        return self._stream

    def close(self):
        # A failed prefill may still own warm-prefix leases. Releasing them
        # must not evaluate the failed prompt's MLX arrays.
        prompt_batch = getattr(self, "_prompt_batch", None)
        if prompt_batch is not None and getattr(self, "apc_manager", None) is not None:
            prompt_batch._release_apc_meta_blocks()
            self._prompt_batch = None
        if self._wire_stack is not None:
            self._wire_stack.close()
            self._wire_stack = None

    def __del__(self):
        self.close()

    def insert(
        self,
        prompts,
        max_tokens: Union[List[int], int, None] = None,
        prompt_kwargs: Optional[List[dict]] = None,
        logits_processors: Optional[
            List[Optional[List[Callable[[mx.array, mx.array], mx.array]]]]
        ] = None,
        thinking_budget_criteria: Optional[List[Any]] = None,
        seeds: Optional[List[Optional[int]]] = None,
        attention_mask: Optional[mx.array] = None,
        resumable: bool = False,
    ):
        """Queue prompts, consuming tokenizer padding metadata when provided.

        A dense ``prompts`` array may include tokenizer padding when accompanied
        by a same-shaped ``attention_mask``. The padded columns are removed from
        tokens and sequence-aligned prompt tensors before anything is queued.
        """
        uids = []

        # Fork (P369 round-5 F16): only ``None`` selects the default; 0 means zero.
        if max_tokens is None or isinstance(max_tokens, int):
            max_tokens = [self.max_tokens if max_tokens is None else max_tokens] * len(
                prompts
            )
        else:
            max_tokens = [self.max_tokens if m is None else m for m in max_tokens]

        if prompt_kwargs is None:
            prompt_kwargs = [{} for _ in range(len(prompts))]
        prompts, prompt_kwargs = _unpad_batch_prompts(
            prompts, attention_mask, prompt_kwargs
        )
        if logits_processors is None:
            logits_processors = [self.logits_processors] * len(prompts)
        elif len(logits_processors) != len(prompts):
            raise ValueError("Insufficient number of logits_processors provided")
        if thinking_budget_criteria is None:
            thinking_budget_criteria = [None] * len(prompts)
        elif len(thinking_budget_criteria) != len(prompts):
            raise ValueError("Insufficient number of thinking_budget_criteria provided")
        # Fork (O30): per-request declared seed, threaded alongside every
        # other per-row field so continuous batching can key each row's draw
        # by ITS OWN seed instead of the batch's first request's seed.
        if seeds is None:
            seeds = [None] * len(prompts)
        elif len(seeds) != len(prompts):
            raise ValueError("Insufficient number of seeds provided")

        for p, m, kw, lp, tc, sd in zip(
            prompts,
            max_tokens,
            prompt_kwargs,
            logits_processors,
            thinking_budget_criteria,
            seeds,
        ):
            if m <= 0:
                # Fork (P369 round-5 F16): a zero budget is retired before any
                # prefill or sampling; it only reports its finish on the next step.
                self._zero_budget_uids.append(self.uid_count)
                uids.append(self.uid_count)
                self.uid_count += 1
                continue
            sequence = (self.uid_count, p, m, kw, lp, tc, sd)
            self._unprocessed_sequences.append(sequence)
            if resumable:
                self._resume_inputs[self.uid_count] = sequence
            uids.append(self.uid_count)
            self.uid_count += 1
        return uids

    def remove(self, uid) -> bool:
        """Remove a sequence from the batch by uid."""
        with generation_stream_scope(
            self._stream
        ):  # Fork: carry the batch stream into verification.
            self._resume_inputs.pop(uid, None)
            if uid in self._zero_budget_uids:  # Fork (P369 round-5 F16)
                self._zero_budget_uids.remove(uid)
                return True
            # Waiting in the queue.
            for i, (seq_uid, _, _, _, _, _, _) in enumerate(
                self._unprocessed_sequences
            ):
                if seq_uid == uid:
                    self._unprocessed_sequences.pop(i)
                    return True

            # Being prefilled
            if self._prompt_batch is not None and uid in self._prompt_batch.uids:
                self._prompt_batch.remove(uid)
                if not self._prompt_batch.uids:
                    self._prompt_batch = None
                mx.clear_cache()
                return True

            # Already decoding.
            if uid in self._generation_batch.uids:
                idx = self._generation_batch.uids.index(uid)
                keep = [i for i in range(len(self._generation_batch.uids)) if i != idx]
                self._generation_batch.filter(keep)
                return True

            return False

    def suspend(self, uid):
        """Remove a resumable row from scheduling and return its owned state.

        Before the first decode token, requeue the original prompt on resume;
        APC can reuse any completed prefill checkpoints. No output is lost.
        """
        with generation_stream_scope(
            self._stream
        ):  # Fork: carry the batch stream into verification.
            if (
                isinstance(self._generation_batch, GenerationBatch)
                and uid in self._generation_batch.uids
            ):
                self._resume_inputs.pop(uid, None)
                return self._generation_batch.extract(uid)
            if (
                isinstance(self._generation_batch, SpeculativeGenerationBatch)
                and self._generation_batch.can_extend
                and uid in self._generation_batch.uids
            ):
                self._resume_inputs.pop(uid, None)
                return self._generation_batch.extract(uid)
            if isinstance(
                self._generation_batch, SpeculativeGenerationBatch
            ) and self._generation_batch.uids == [uid]:
                checkpoint = self._generation_batch
                self._generation_batch = GenerationBatch.empty(
                    self.model,
                    self.sampler,
                    self.tokenizer.stopping_criteria,
                    self.compute_logprobs,
                    self.top_logprobs_k,
                    self.greedy_sampling,
                )
                return checkpoint
            sequence = self._resume_inputs.get(uid)
            if sequence is None:
                raise ValueError("The request has no resumable decode state")
            if not self.remove(uid):
                raise ValueError("The request is no longer scheduled")
            return sequence

    def resume(self, checkpoint):
        """Admit a checkpoint after the caller checks concurrency/memory limits."""
        with generation_stream_scope(
            self._stream
        ):  # Fork: carry the batch stream into verification.
            if isinstance(checkpoint, (GenerationBatch, SpeculativeGenerationBatch)):
                self._extend_generation_batch(checkpoint)
            else:
                uid = checkpoint[0]
                self._resume_inputs[uid] = checkpoint
                self._unprocessed_sequences.append(checkpoint)

    @staticmethod
    def discard(checkpoint):
        """Release a detached row, including a speculative iterator's closure."""
        if isinstance(checkpoint, (GenerationBatch, SpeculativeGenerationBatch)):
            checkpoint.filter([])

    @property
    def unprocessed_prompts(self):
        """Backward-compatible alias for server flush logic."""
        return self._unprocessed_sequences

    @property
    def has_pending_prompts(self):
        """True if there are prompts waiting or being processed."""
        return len(self._unprocessed_sequences) > 0 or self._prompt_batch is not None

    @property
    def broken(self) -> Optional[str]:
        """Fork (M87 s3, A 5): why the decode batch must never be used again
        (a join or a leave failed part way); None while it is usable."""
        return getattr(self._generation_batch, "_broken", None)

    @property
    def has_work(self):
        """True if there is any remaining work."""
        return (
            len(self._generation_batch) > 0
            or self._prompt_batch is not None
            or len(self._unprocessed_sequences) > 0
            or len(self._zero_budget_uids) > 0  # Fork (P369 round-5 F16)
        )

    def stats(self):
        """Return accumulated batch statistics."""
        stats = BatchStats()
        stats.prompt_tokens = self._prompt_tokens_counter
        stats.prompt_time = self._prompt_time_counter
        stats.prompt_tps = (
            self._prompt_tokens_counter / self._prompt_time_counter
            if self._prompt_time_counter > 0
            else 0
        )
        stats.generation_tokens = self._gen_tokens_counter
        # Fork (M87 s1): the process high-water accumulator.
        stats.peak_memory = _process_peak_memory_gb()
        return stats

    @staticmethod
    def _record_prompt_batch_time(prompt_batch, elapsed_s: float) -> None:
        recorder = getattr(prompt_batch, "record_prompt_time", None)
        if callable(recorder):
            recorder(elapsed_s)

    @staticmethod
    def _prompt_batch_progress(prompt_batch) -> List[PromptProgress]:
        progress = getattr(prompt_batch, "prompt_progress", None)
        if callable(progress):
            return progress()
        return []

    def _speculation_allowed(self) -> bool:
        # Fork (P369/M2, M5): a plain batch that is decoding (a fallback) cannot
        # be extended by a speculative one; new rows join it plainly.
        batch = self._generation_batch
        batches = [batch] if len(batch) else self._peer_batches()  # Fork (C485)
        return all(getattr(batch, "is_speculative", False) for batch in batches)

    def _extend_generation_batch(self, gen_batch) -> None:
        if len(self._generation_batch) == 0:
            self._generation_batch = gen_batch
        else:
            self._generation_batch.extend(gen_batch)

    def _advance_prompt_batch(self) -> List[PromptProgress]:
        batch = self._prompt_batch
        # The constructor may disable chunking for this model/request.
        if batch.prefill_step_size is not None:
            batch.prefill_step_size = self._prefill_chunk_size(
                len(batch.uids), fallback=batch.prefill_step_size * len(batch.uids)
            )
        needs_processing = batch.needs_processing()
        tic = time.perf_counter()
        if needs_processing:
            batch.prompt_step()
        else:
            batch.isolate_row_errors = self.isolate_row_errors  # Fork
            gen_batch = batch.generate(
                self.sampler,
                self.tokenizer.stopping_criteria,
                compute_logprobs=self.compute_logprobs,
                top_logprobs_k=self.top_logprobs_k,
                allow_speculative=self._speculation_allowed(),  # Fork: retain exact fallback.
            )
        elapsed = time.perf_counter() - tic
        self._prompt_time_counter += elapsed
        self._record_prompt_batch_time(batch, elapsed)
        if needs_processing:
            return []

        prompt_responses = self._prompt_batch_progress(batch)
        self._extend_generation_batch(gen_batch)
        self._prompt_batch = None
        mx.clear_cache()
        return prompt_responses

    def _decode_step(self) -> List[GenerationBatch.Response]:
        generation_responses = []
        if len(self._generation_batch) > 0:
            generation_responses = self._generation_batch.next()
            # Fork: a response with an error carries no token.
            self._gen_tokens_counter += sum(
                getattr(r, "error", None) is None for r in generation_responses
            )
            self._steps_counter += 1
            if (
                self._cache_eval_interval > 0
                and self._steps_counter % self._cache_eval_interval == 0
            ):
                cache_states = getattr(self._generation_batch, "cache_states", None)
                if callable(cache_states):
                    mx.eval(cache_states())
                else:
                    mx.eval([c.state for c in self._generation_batch.prompt_cache])
                mx.clear_cache()

        if self._zero_budget_uids:
            # Fork: emit a terminal event before any prefill for zero-budget rows.
            generation_responses = [
                GenerationBatch.Response(
                    uid=uid, token=None, token_logprob=0.0, finish_reason="length"
                )
                for uid in self._zero_budget_uids
            ] + list(generation_responses)
            self._zero_budget_uids = []
        return generation_responses

    def _prefill_step(self, *, defer_admission_error=False) -> List[PromptProgress]:
        prompt_responses = []
        if self._prefill_blocked():
            return prompt_responses

        if len(self._generation_batch) >= self.completion_batch_size:
            return prompt_responses

        if self._prompt_batch is not None:
            return self._advance_prompt_batch()

        num_active = len(self._generation_batch)
        # Fork (C485): the peers' rows count, and prompts start in arrival order.
        num_to_add = (
            self.completion_batch_size
            - num_active
            - sum(map(len, self._peer_batches()))
        )
        waiting = self._prompts_in_turn() if num_to_add > 0 else []
        # Fork: preserve ordinary APC-off scheduling, but admit partial slots
        # for active extendable DSpark and APC's warm/cold cohorts.
        can_extend = num_active > 0 and getattr(
            self._generation_batch, "can_extend", False
        )
        if waiting:
            # Take up to prefill_batch_size pending sequences. If APC is on
            # and at least one of them has a prefix hit, build a mixed
            # warm/cold PromptProcessingBatch with right-padded suffixes so
            # warm and cold rows prefill in a single forward pass.
            # Fork (C485): a peer's rows hold memory too, so wait for them as well.
            active_uids = tuple(
                uid
                for batch in (self._generation_batch, *self._peer_batches())
                for uid in getattr(batch, "uids", ())
            )
            # A failed admission cannot improve just by decoding another token.
            # Retry after a peer completes/is removed, or a new request arrives.
            wait_key = (active_uids, tuple(s[0] for s in waiting))
            if active_uids and getattr(self, "_prefill_wait_key", None) == wait_key:
                return prompt_responses
            n = min(self.prefill_batch_size, num_to_add, len(waiting))
            if self.prefill_step_size is not None:
                # Every admitted row needs budget for at least one token.
                n = min(n, self._prefill_chunk_size(1))
            sequences = waiting[:n]
            if can_extend:
                # Fork: a budgeted or plain-fallback row cannot merge into
                # the live DSpark state. Leave it queued without overtaking it.
                n = 0
                for sequence in sequences:
                    if (
                        sequence[5] is not None
                        or _speculation_fallback_reason(
                            self.draft_kind, [sequence[4]], sequence[6:7], self.sampler
                        )
                        is not None
                    ):
                        break
                    n += 1
                if n == 0:
                    return prompt_responses
                sequences = sequences[:n]
            sequences, picks = self._admit_prefill(sequences)
            if not sequences:
                self._prefill_wait_key = wait_key
                if active_uids or defer_admission_error:
                    return prompt_responses
                uid = waiting[0][0]
                raise _apc.APCAdmissionError(
                    "The request cannot fit the APC prefill memory budget even alone. "
                    "Reduce the context length or memory reserve.",
                    uid=uid,
                )
            self._prefill_wait_key = None
            try:
                mixed = self._build_mixed_prompt_batch(sequences, picks=picks)
            except _apc.APCAdmissionError:
                for pick in picks or []:
                    self._release_prefill_pick(pick)
                self._prefill_wait_key = wait_key
                if active_uids or defer_admission_error:
                    return prompt_responses
                raise _apc.APCAdmissionError(
                    "Insufficient memory to merge the APC prefill cache",
                    uid=sequences[0][0],
                ) from None
            except BaseException:
                for pick in picks or []:
                    self._release_prefill_pick(pick)
                raise
            if mixed is None:
                for pick in picks or []:
                    self._release_prefill_pick(pick)
            admitted_uids = {s[0] for s in sequences}
            self._unprocessed_sequences = [
                s for s in self._unprocessed_sequences if s[0] not in admitted_uids
            ]
            if mixed is not None:
                self._prompt_batch = mixed
                self._prompt_tokens_counter += self._prompt_batch.total_prompt_tokens
                return self._advance_prompt_batch()

            uids = [s[0] for s in sequences]
            input_ids = [s[1] for s in sequences]
            max_tokens_list = [s[2] for s in sequences]
            prompt_kwargs_list = [s[3] for s in sequences]
            logits_processors = [s[4] for s in sequences]
            thinking_budget_criteria = [s[5] for s in sequences]
            seeds_list = [
                s[6] if len(s) > 6 else None for s in sequences
            ]  # Fork (O30): seed slot

            inputs_embeds, merged_kwargs = _merge_prefill_prompt_kwargs(
                prompt_kwargs_list, input_ids
            )

            # APC: also harvest cold-prefill prefixes so future requests hit.
            apc_meta = self._build_apc_meta_for_cold(input_ids, prompt_kwargs_list)

            prompt_batch_cls = _generate_module_override(
                "PromptProcessingBatch", PromptProcessingBatch
            )
            self._prompt_batch = prompt_batch_cls(
                model=self.model,
                uids=uids,
                input_ids=input_ids,
                max_tokens=max_tokens_list,
                inputs_embeds=inputs_embeds,
                prompt_kwargs=merged_kwargs,
                logits_processors=logits_processors,
                thinking_budget_criteria=thinking_budget_criteria,
                prefill_step_size=self._prefill_chunk_size(len(sequences)),
                kv_bits=self.kv_bits,
                kv_prealloc_tokens=getattr(self, "kv_prealloc_tokens", None),
                kv_key_bits=getattr(self, "kv_key_bits", None),
                kv_value_bits=getattr(self, "kv_value_bits", None),
                kv_key_scheme=getattr(self, "kv_key_scheme", None),
                kv_value_scheme=getattr(self, "kv_value_scheme", None),
                kv_group_size=self.kv_group_size,
                kv_quant_scheme=self.kv_quant_scheme,
                quantized_kv_start=getattr(
                    self, "quantized_kv_start", DEFAULT_QUANTIZED_KV_START
                ),
                apc_meta=apc_meta,
                apc_manager=self.apc_manager,
                apc_coordinator=getattr(self, "apc", None),
                apc_mode=self.apc_mode,
                draft_model=getattr(self, "draft_model", None),
                draft_kind=getattr(self, "draft_kind", None),
                draft_block_size=getattr(self, "draft_block_size", None),
                greedy_sampling=getattr(self, "greedy_sampling", False),
                seeds=seeds_list,
            )
            self._prompt_tokens_counter += self._prompt_batch.total_prompt_tokens

            return self._advance_prompt_batch()

        return prompt_responses

    def _run_step(self, step, **kwargs):
        with generation_stream_scope(
            self._stream
        ):  # Fork: carry the batch stream into verification.
            try:
                responses = step(**kwargs)
            finally:
                coordinator = getattr(self, "apc", None)
                if coordinator is not None and self._prompt_batch is None:
                    coordinator.finish_prefill()
            for response in responses:
                # Original prompt tensors are only needed for a prefill pause.
                getattr(self, "_resume_inputs", {}).pop(response.uid, None)
            return responses

    def decode_step(self) -> List[GenerationBatch.Response]:
        """Advance decoding so callers can publish tokens before prefill."""
        return self._run_step(self._decode_step)

    def prefill_step(self) -> List[PromptProgress]:
        """Admit pending prompts and advance at most one prefill step."""
        return self._run_step(self._prefill_step)

    def next(self, **kwargs):
        """Advance both phases for callers consuming results after the step."""
        return self._next(**kwargs)

    def _next(self, **kwargs):
        # Fork: the legacy two-phase API must return a constrained token
        # immediately. The server emits it before calling prefill_step itself.
        yield_after_decode = len(self._generation_batch) > 0 and any(
            getattr(processor, "requires_immediate_decode_yield", False)
            for processors in getattr(self._generation_batch, "logits_processors", [])
            for processor in processors or []
        )
        responses = self.decode_step()
        if yield_after_decode:
            return [], responses
        # Legacy callers must receive a finished peer's tokens before an APC
        # admission failure is reported on a subsequent step.
        progress = self._run_step(
            self._prefill_step, defer_admission_error=bool(responses)
        )
        return progress, responses


def batch_generate(
    model: nn.Module,
    processor: ProcessorLike,
    images: Union[str, List[str], None] = None,
    audios: Union[str, List[str], None] = None,
    prompts: Optional[List[str]] = None,
    max_tokens: Union[int, List[int]] = 128,
    verbose: bool = False,
    group_by_shape: bool = True,
    track_image_sizes: bool = True,
    videos: Union[str, List[str], None] = None,
    **kwargs: Unpack[GenerateKwargs],
) -> BatchResponse:
    """
    Generate responses for the given batch of prompts with variable-sized images.

    This function implements the transformers-style approach to batching:
    1. Group images with the same shape for efficient batch processing
    2. Process each group as a batch (no padding waste within groups)
    3. Track original image sizes for proper attention masking
    4. Restore results to original batch order

    Key insight: Instead of padding all images to the same spatial dimensions
    (which wastes computation and may hurt accuracy), we group same-sized
    images together so there's zero padding within each group.

    Args:
       model (nn.Module): The language model.
       processor (PreTrainedTokenizer): The tokenizer/processor.
       images (Union[str, List[str]]): Images (paths, URLs, or PIL images).
       audios (Union[str, List[str]]): Audio files.
       videos (Union[str, List[str]]): Video files.
       prompts (List[str]): The input prompts.
       max_tokens (Union[int, List[int]]): Maximum number of output tokens. This
          can be per prompt if a list is provided.
       verbose (bool): If ``True``, print tokens and timing information.
       group_by_shape (bool): If ``True``, group same-shaped images for efficient
          batch processing.
       track_image_sizes (bool): If ``True``, track and return original image sizes.
       min_pixels, max_pixels (int): Optional pixel area bounds per image for
          this call with native PaddleOCR-VL or Qwen3-VL processors. Both
          bounds must be positive and min_pixels must not exceed max_pixels.
       kwargs: The remaining options get passed to :obj:`BatchGenerator`.
          See :obj:`BatchGenerator` for more details.

    Returns:
        BatchResponse with generated texts, statistics, and optionally image_sizes.
    """
    from PIL import Image

    from ..utils import process_image

    min_pixels = kwargs.get("min_pixels")
    max_pixels = kwargs.get("max_pixels")
    if min_pixels is not None or max_pixels is not None:
        validate_pixel_limits(min_pixels, max_pixels)
        if not images or audios is not None or videos is not None:
            raise TypeError("min_pixels and max_pixels require an image-only batch")
        # A **kwargs processor can pass unknown options to its tokenizer.
        # Only use explicitly declared pairs, including for custom subclasses.
        expected = vars(type(processor)).get("batch_pixel_limit_processor")
        if expected is not type(getattr(processor, "image_processor", None)):
            raise TypeError(
                f"{type(processor).__name__} does not support min_pixels or "
                "max_pixels with this image processor in batch_generate"
            )

    processor.detokenizer.reset()
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    if audios is not None or videos is not None:
        images = [images] if isinstance(images, str) else images
        audios = [audios] if isinstance(audios, str) else audios
        videos = [videos] if isinstance(videos, str) else videos
        for name, media in (("images", images), ("audios", audios), ("videos", videos)):
            if media is not None and len(media) > len(prompts):
                raise ValueError(
                    f"Received {len(media)} {name} for {len(prompts)} prompts"
                )
        if (
            audios is not None
            and len(audios) > 1
            and not getattr(processor, "supports_multiple_audio", False)
        ):
            raise ValueError(
                f"{type(processor).__name__} does not support batched audio inputs"
            )
        texts, stats = _generate_batch(
            model,
            processor,
            prompts,
            images=images,
            audios=audios,
            videos=videos,
            max_tokens=max_tokens,
            verbose=verbose,
            **kwargs,
        )
        return BatchResponse(texts, stats)

    # Handle single image case
    if isinstance(images, str):
        images = [images]

    # Handle no images case
    if images is None:
        texts, stats = _generate_batch(
            model, processor, prompts, None, max_tokens, verbose, **kwargs
        )
        return BatchResponse(texts, stats)

    # Load and preprocess images
    image_processor = (
        processor.image_processor if hasattr(processor, "image_processor") else None
    )

    processed_images = []
    image_sizes_original = []
    for img in images:
        if isinstance(img, str):
            pil_img = process_image(img, None, image_processor)
        elif isinstance(img, Image.Image):
            pil_img = img
        else:
            pil_img = img
        processed_images.append(pil_img)
        # Track original size
        if hasattr(pil_img, "height"):
            image_sizes_original.append((pil_img.height, pil_img.width))
        else:
            image_sizes_original.append((0, 0))

    # Group images by shape for efficient processing (no padding within groups)
    if group_by_shape and len(processed_images) > 1:
        grouped_images, grouped_indices = group_images_by_shape(processed_images)

        if verbose:
            print(f"[batch_generate] Found {len(grouped_images)} unique image shapes")
    else:
        # Single image or grouping disabled - treat as one group
        shape = (
            (processed_images[0].height, processed_images[0].width)
            if processed_images
            else (0, 0)
        )
        grouped_images = {shape: processed_images}
        grouped_indices = {shape: list(range(len(processed_images)))}

    # Process each shape group
    all_texts = [None] * len(prompts)
    all_image_sizes = [None] * len(prompts)
    total_stats = BatchStats()

    for shape, indices in grouped_indices.items():
        # Get images and prompts for this shape group
        group_images = [processed_images[i] for i in indices]
        group_prompts = [prompts[i] for i in indices]
        group_sizes = [image_sizes_original[i] for i in indices]

        # Handle per-sample max_tokens
        if isinstance(max_tokens, list):
            group_max_tokens = [max_tokens[i] for i in indices]
        else:
            group_max_tokens = max_tokens

        group_kwargs = dict(kwargs)
        logits_processors = group_kwargs.get("logits_processors")
        if logits_processors is not None and isinstance(logits_processors, list):
            if not logits_processors or all(callable(p) for p in logits_processors):
                group_kwargs["logits_processors"] = logits_processors
            else:
                group_kwargs["logits_processors"] = [
                    logits_processors[i] for i in indices
                ]

        # Process the entire group at once (same shape = no padding needed)
        chunk_texts, chunk_stats = _generate_batch(
            model,
            processor,
            group_prompts,
            group_images,
            group_max_tokens,
            **group_kwargs,
        )

        # Store results in original order
        for j, orig_idx in enumerate(indices):
            all_texts[orig_idx] = chunk_texts[j]
            all_image_sizes[orig_idx] = group_sizes[j]

        # Accumulate stats
        total_stats.prompt_tokens += chunk_stats.prompt_tokens
        total_stats.prompt_time += chunk_stats.prompt_time
        total_stats.generation_tokens += chunk_stats.generation_tokens
        total_stats.generation_time += chunk_stats.generation_time

    text_only_indices = list(range(len(processed_images), len(prompts)))
    if text_only_indices:
        group_prompts = [prompts[i] for i in text_only_indices]
        if isinstance(max_tokens, list):
            group_max_tokens = [max_tokens[i] for i in text_only_indices]
        else:
            group_max_tokens = max_tokens

        group_kwargs = dict(kwargs)
        logits_processors = group_kwargs.get("logits_processors")
        if logits_processors is not None and isinstance(logits_processors, list):
            if not logits_processors or all(callable(p) for p in logits_processors):
                group_kwargs["logits_processors"] = logits_processors
            else:
                group_kwargs["logits_processors"] = [
                    logits_processors[i] for i in text_only_indices
                ]

        chunk_texts, chunk_stats = _generate_batch(
            model,
            processor,
            group_prompts,
            None,
            group_max_tokens,
            **group_kwargs,
        )

        for j, orig_idx in enumerate(text_only_indices):
            all_texts[orig_idx] = chunk_texts[j]

        total_stats.prompt_tokens += chunk_stats.prompt_tokens
        total_stats.prompt_time += chunk_stats.prompt_time
        total_stats.generation_tokens += chunk_stats.generation_tokens
        total_stats.generation_time += chunk_stats.generation_time

    mx.clear_cache()

    # Compute final stats
    if total_stats.prompt_time > 0:
        total_stats.prompt_tps = total_stats.prompt_tokens / total_stats.prompt_time
    if total_stats.generation_time > 0:
        total_stats.generation_tps = (
            total_stats.generation_tokens / total_stats.generation_time
        )
    # Fork (M87 s1): the process high-water accumulator.
    total_stats.peak_memory = _process_peak_memory_gb()

    if verbose:
        print(f"[batch_generate] Finished processing {len(prompts)} samples")
        print(
            f"[batch_generate] Prompt: {total_stats.prompt_tokens} tokens, {total_stats.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"[batch_generate] Generation: {total_stats.generation_tokens} tokens, "
            f"{total_stats.generation_tps:.3f} tokens-per-sec"
        )
        print(f"[batch_generate] Peak memory: {total_stats.peak_memory:.3f} GB")

    response = BatchResponse(all_texts, total_stats)
    if track_image_sizes:
        response.image_sizes = all_image_sizes
    return response


def _clone_or_share_logits_processor(processor):
    if hasattr(processor, "clone"):
        return processor.clone()
    warnings.warn(
        "Sharing logits processor across batch entries because it does not "
        "implement clone(). Stateful logits processors should implement clone() "
        "to avoid shared state across sequences.",
        RuntimeWarning,
        stacklevel=2,
    )
    return processor


def _generate_batch(
    model,
    processor,
    prompts: List[str],
    images: List = None,
    max_tokens: Union[int, List[int]] = 100,
    verbose: bool = False,
    audios: List = None,
    videos: List = None,
    **kwargs,
) -> Tuple[List[str], BatchStats]:

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    batch_size = len(prompts)
    logits_processors = kwargs.pop("logits_processors", None)

    video_sampling_kwargs = {
        name: kwargs.pop(name)
        for name in ("fps", "nframes", "min_frames", "max_frames", "frame_factor")
        if name in kwargs
    }
    fps = video_sampling_kwargs.setdefault("fps", 1)

    image_limits = {}
    for key in ("min_pixels", "max_pixels"):
        value = kwargs.pop(key, None)
        if images is not None and value is not None:
            image_limits[key] = value

    num_images_list = [
        1 if i < (len(images) if images is not None else 0) else 0
        for i in range(len(prompts))
    ]
    formatted_prompts = [
        apply_chat_template(
            processor,
            model.config,
            prompt,
            num_images=num_images_list[i],
            num_audios=1 if audios is not None and i < len(audios) else 0,
            video=videos[i] if videos is not None and i < len(videos) else None,
            fps=(
                fps[i]
                if isinstance(fps, (list, tuple))
                and i < min(len(videos or []), len(fps))
                else 1 if isinstance(fps, (list, tuple)) else fps
            ),
        )
        for i, prompt in enumerate(prompts)
    ]

    add_special_tokens = should_add_special_tokens(model.config.model_type, processor)

    resize_shape = normalize_resize_shape(kwargs.pop("resize_shape", None))
    image_token_index = getattr(model.config, "image_token_index", None)

    inputs = prepare_inputs(
        processor,
        images=images,
        audio=audios,
        videos=videos,
        prompts=formatted_prompts,
        image_token_index=image_token_index,
        resize_shape=resize_shape,
        add_special_tokens=add_special_tokens,
        **video_sampling_kwargs,
        **image_limits,
        pad_to_uniform_size=False,  # Since images are pre-grouped by shape, they're already uniform size
    )
    input_ids = inputs.get("input_ids", None)
    pixel_values = inputs.get("pixel_values", None)
    mask = inputs.get("attention_mask", None)

    data_kwargs = {
        k: v
        for k, v in inputs.items()
        if k not in ["input_ids", "pixel_values", "attention_mask"]
    }

    embedding_output = model.get_input_embeddings(
        input_ids, pixel_values, mask=mask, **data_kwargs
    )

    gen_kwargs = {
        **data_kwargs,
        **{k: v for k, v in embedding_output.to_dict().items() if v is not None},
    }

    # Fork (P369 round-3 F7): the policy sees the effective (plain, for mtp) setup.
    draft_model, draft_kind = _effective_prefill_draft(
        kwargs.get("draft_model"), kwargs.get("draft_kind")
    )
    kwargs["prefill_step_size"] = _default_prefill_step_size_for_offload(
        model,
        kwargs.get("prefill_step_size", DEFAULT_PREFILL_STEP_SIZE),
        draft_model,
        DEFAULT_PREFILL_STEP_SIZE,
    )
    if kwargs.get("prefill_step_size", DEFAULT_PREFILL_STEP_SIZE) is not None:
        policy_kwargs = dict(gen_kwargs)
        if draft_model is not None and draft_kind is not None:
            policy_kwargs.update(speculative_prefill_kwargs(draft_kind, draft_model))
        if not _chunked_prefill_enabled(
            model,
            input_ids=input_ids,
            inputs_embeds=embedding_output.inputs_embeds,
            draft_model=draft_model,
            draft_kind=draft_kind,
            prefill_kwargs=policy_kwargs,
        ):
            kwargs.pop("prefill_step_size", None)
            kwargs["prefill_step_size"] = None

    # Use batch_size for prefill and completion to ensure consistent processing
    gen = BatchGenerator(
        model.language_model,
        processor,
        prefill_batch_size=batch_size,
        completion_batch_size=batch_size,
        compute_logprobs=False,
        **kwargs,
    )

    if logits_processors and all(
        callable(processor) for processor in logits_processors
    ):
        logits_processors = [
            [_clone_or_share_logits_processor(p) for p in logits_processors]
            for _ in range(batch_size)
        ]

    prompt_kwargs = _split_prompt_kwargs_per_row(gen_kwargs, batch_size)
    uids = gen.insert(
        input_ids,
        max_tokens,
        prompt_kwargs=prompt_kwargs,
        logits_processors=logits_processors,
        attention_mask=mask,
    )
    results = {uid: [] for uid in uids}

    tic = time.perf_counter()
    while gen.has_work:
        _, generation_responses = gen.next()
        for r in generation_responses:
            # Fork (P369 round-6 F20): a zero-budget row finishes with token=None.
            if r.finish_reason != "stop" and r.token is not None:
                results[r.uid].append(r.token)
    total_time = time.perf_counter() - tic

    gen.close()

    detokenizer = processor.detokenizer
    texts = []
    for uid in uids:
        detokenizer.reset()
        for t in results[uid]:
            detokenizer.add_token(t)
        detokenizer.finalize()
        texts.append(detokenizer.text)

    stats = gen.stats()
    stats.generation_time = total_time - stats.prompt_time
    if stats.generation_time > 0:
        stats.generation_tps = stats.generation_tokens / stats.generation_time
    return texts, stats
