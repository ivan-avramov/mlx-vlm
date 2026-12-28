import functools  # Fork: lru_cache on the thinking-token encode (7e3477b0)
import gc
import json  # Fork: --generation-defaults JSON payload (see get_server_generation_defaults)
import logging
import os
import secrets  # Fork: independent default seed for each sampled serial request.
import sys  # Fork: M34 startup evidence must reach worker stderr.
import time
import traceback  # Fork (M87 s3): a dropped batch's error frames are cleared.
from collections import deque
from contextlib import ExitStack, nullcontext
from contextvars import ContextVar  # Fork (C461): render for the budget scans
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty as QueueEmpty
from queue import Queue
from threading import Event, Lock, Thread
from typing import Any  # Fork: Any for the fork-only annotations below
from typing import Callable, Generator, List, Optional, Tuple

import mlx.core as mx
from fastapi import HTTPException

from .. import apc as _apc
from .. import apc_admission as _apc_admission  # Fork (M87 s2): the worker's limit
from .. import apc_serial as _apc_serial  # Fork (M87 s1): hot / warm / cold policy
from .._generation_stream import (
    _get_generation_stream,  # Fork: same worker stream as generation.
)
from .._stream_cleanup import clear_mlx_streams
from ..generate import PromptCacheState  # Fork: cached-session state
from ..generate import (  # Fork: the fork's generation-engine re-exports (5e9b9503)  # noqa: F401
    DEFAULT_KV_GROUP_SIZE,
    DEFAULT_KV_QUANT_SCHEME,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_QUANTIZED_KV_START,
    DEFAULT_REPETITION_CONTEXT_SIZE,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_THINKING_END_TOKEN,
    DEFAULT_THINKING_START_TOKEN,
    DEFAULT_TOP_P,
    BatchGenerator,
    _make_cache,
    wired_limit,
)
from ..generate.common import (
    DiffusionRNG,  # Fork: workers resolve their stream locally.
)
from ..generate.diffusion import (
    is_diffusion_model,
    stream_diffusion_generate_from_kwargs,
)
from ..kv_quant import kv_bits_for_model  # Fork: serving and packed-kernel policy.
from ..load_progress import ModelLoadCancelled
from ..models.cache import cache_nbytes
from ..prompt_provenance import (  # Fork (C461): provenance-aware budget scans
    has_provenance,
    trusted_view,
)
from ..prompt_utils import (  # Fork: fork-only, the THINKING_FORMATS registry (1c3f1e50)
    cached_special_token_encode,
    detect_thinking_format,
    prewarm_special_token_encodes,
    prompt_is_inside_thinking,
)
from ..sample_utils import (
    apply_top_k as apply_top_k,  # Fork: explicit compatibility re-export.
)
from ..sample_utils import clamp_temperature, make_logits_processors
from ..sample_utils import (
    top_p_sampling as top_p_sampling,  # Fork: explicit compatibility re-export.
)
from ..speculative.utils import speculative_stats_since, speculative_stats_snapshot
from ..structured import ThinkingAwareLogitsProcessor
from ..tokenizer_utils import _ServerTokenStreamer, make_streaming_detokenizer
from ..utils import (
    ThinkingBudgetCriteria,
    load,
    prepare_inputs,
    resolve_eos_token_ids,
    should_add_special_tokens,
)
from ..vision_cache import processed_image_key
from .runtime import runtime
from .session_manager import _new_prompt_cache_state  # Fork: live rewind configuration.
from .sessions import DecodeProgress, InferenceSession

# Fork: MLX_VLM_LOG_NAME (5e9b9503) so an embedding host can re-root the logger
# tree; upstream hardcodes "mlx_vlm.server". Same name when the var is unset.
logger = logging.getLogger(f"{os.environ.get('MLX_VLM_LOG_NAME', 'mlx_vlm')}.server")

DEFAULT_SPECULATIVE_BATCH_COALESCE_MS = 5.0
DEFAULT_LOG_PROGRESS_INTERVAL = 10
DEFAULT_ENABLE_THINKING = False
# Fork (C485): upstream repeats this literal at each place that reads the setting.
DEFAULT_CONTINUATION_CACHE_BYTES = 1024**3
METRICS_HISTORY_LIMIT = 100
METRICS_RECENT_LIMIT = 32
_DRAFT_BLOCK_SIZE_FROM_ENV = object()
_WORKER_STOPPED = "The generation worker stopped. Retry the request."
_BATCH_SETTINGS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",  # Fork: rows with different min_p never share a batch.
    "seed",
    "top_n_sigma",
    "p_less",
    "typical_p",
    "logprobs",
)

# Fork (C461): the render ``generate`` is preprocessing, for the thinking-budget
# delimiter scans (ResponseGenerator._make_thinking_budget_criteria).
_THINKING_SCAN_PROMPT: ContextVar = ContextVar(
    "c461_thinking_scan_prompt", default=None
)

# Fork: this block of constants is fork-only — TOKEN_QUEUE_TIMEOUT_SECS,
# CACHED_PATH_HEARTBEAT_INTERVAL_SECS and STREAM_TELEMETRY_INTERVAL all serve the
# fork's KeepAlive-heartbeat cached-request path, which upstream does not have.
#
# Maximum tolerable silence on the per-request streaming queue before the
# cached-path iterator declares the daemon hung. The daemon emits KeepAlive
# heartbeats per prefill chunk (via ``_step``) and the cached path runs a
# per-request watchdog (``_process_cached_request``), so this is the upper
# bound on the gap between *any* daemon activity. ~60s comfortably covers the
# heaviest prefill chunk on a 27B 6-bit model and still surfaces a real hang
# quickly.
TOKEN_QUEUE_TIMEOUT_SECS = 60.0

# How often the cached-path watchdog thread pings the rqueue with a KeepAlive
# while stream_generate is running. stream_generate yields nothing during its
# internal prefill loop, so a per-request timer thread pings on this interval.
# Must be well under TOKEN_QUEUE_TIMEOUT_SECS so a few missed ticks don't trip
# the iterator.
CACHED_PATH_HEARTBEAT_INTERVAL_SECS = 10.0

# Mid-stream telemetry: emit a per-request log line every N generated tokens
# with rolling/avg tok-per-sec and elapsed time. 0 disables. Useful for
# diagnosing apparent UI stalls without waiting for end-of-request stats.
STREAM_TELEMETRY_INTERVAL = int(
    os.environ.get("MLX_VLM_STREAM_TELEMETRY_INTERVAL", "500")
)

# Fork: the metrics/log labels for the generation paths the GPU worker can take.
# Upstream spells the first three as bare literals at the `_log_prefill_started`
# call sites; naming them lets `GenerationContext.backend` and the endpoints'
# metrics envelopes share one vocabulary instead of each site repeating a string.
# BACKEND_CACHED_SESSION is the fork's inline per-chat `_process_cached_request`
# path, which upstream has no equivalent of; BACKEND_DIRECT is the no-daemon
# fallback where an endpoint calls generate()/stream_generate() itself.
BACKEND_CONTINUOUS_BATCHING = "continuous_batching"
BACKEND_CACHED_SESSION = "cached_session"
BACKEND_DIFFUSION = "diffusion"
BACKEND_DIRECT = "generate"


def resolve_backend_label(ctx) -> str:
    """Fork: report the generation path that RAN, not the one that was available.

    ``ctx`` is the :class:`GenerationContext` the GPU worker handed back, which
    carries the label stamped where the path was chosen. ``None`` (or any object
    without the field, e.g. an older test fake) means no daemon handled the
    request, so the endpoint ran generate()/stream_generate() inline.

    Endpoints must call this instead of testing ``runtime.response_generator is
    not None``: that predicate answers "is a daemon loaded", not "which path did
    this request take", and the two answers diverge for every request routed to
    the serial cached-session path.
    """
    return getattr(ctx, "backend", None) or BACKEND_DIRECT


class KeepAlive:
    """Heartbeat sentinel emitted by the daemon during long-running prefill
    chunks so the cached-path iterator's queue-get timer resets and we can
    distinguish 'slow but progressing' from 'daemon dead'.

    The iterator filters these out before yielding to SSE consumers — so
    they're invisible end-to-end. Exists as a class (not a singleton) only
    so ``isinstance()`` is the discriminator; instances carry no state.
    """

    __slots__ = ()


class PromptTooLongError(ValueError):
    """Raised when a request exceeds the configured server context budget."""


def _get_draft_block_size_from_env():
    draft_block_size_str = os.environ.get("MLX_VLM_DRAFT_BLOCK_SIZE")
    return int(draft_block_size_str) if draft_block_size_str else None


def get_trust_remote_code():
    return os.environ.get("MLX_TRUST_REMOTE_CODE", "false").lower() == "true"


def load_local_drafter(target, path, kind, block_size):
    """Load and validate the configured local drafter."""
    # Fork: the configured drafter fails closed unless its fallback is enabled.
    from ..speculative.drafters import (
        drafter_incompat_policy,
        load_drafter,
        validate_drafter_compatibility,
    )

    draft, resolved_kind = load_drafter(
        path, kind=kind, trust_remote_code=get_trust_remote_code()
    )
    try:
        validate_drafter_compatibility(target, draft, resolved_kind)
    except ValueError as exc:
        return drafter_incompat_policy(exc)
    return draft, resolved_kind


def _notify_queues(queues, *items):
    for queue in queues:
        for item in items:
            try:
                queue.put(item)
            except Exception:
                break


def _close_batch(engine):
    close = getattr(engine, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            logger.exception("Error closing generation batch")


# Fork: (M87 s2) whether TurboQuant's Metal kernels run here (upstream has no
# serial pool that charges their workspace).
def _turboquant_metal() -> bool:
    from ..turboquant import _metal_available

    return bool(_metal_available())


def get_prefill_step_size():
    return int(os.environ.get("PREFILL_STEP_SIZE", DEFAULT_PREFILL_STEP_SIZE))


def _apply_moe_expand_and_log(model, spec: str) -> int:
    # Fork: M34 target-only expert expansion and stderr startup evidence (420c01e1).
    """Apply M34 `--moe-expand` to `model` (the TARGET model only -- see
    `models/moe_expand.apply_moe_expansion`) and announce it on BOTH the
    logger and stderr directly.

    mlx-serve sends the worker's stdout to `DEVNULL`; only stderr reaches
    `$TMPDIR/mlx-manager-logs`, so `logger.info` alone (which this fork
    normally routes to stdout) would make the startup line invisible there.
    """
    from ..models.moe_expand import apply_moe_expansion

    n_layers = apply_moe_expansion(model, spec)
    logger.info("moe_expand=%s layers=%d", spec, n_layers)
    print(f"moe_expand={spec} layers={n_layers}", file=sys.stderr, flush=True)
    return n_layers


def _apply_attention_policy_from_env(model):
    # Fork (M57): resolved ONCE at load, stamped on the instance; never re-read.
    from .. import attention_policy as _ap

    policy = _ap.resolve_policy(os.environ.get(_ap.ENV))
    if policy is None:
        return None
    _ap.require_gpu()
    _ap.apply_to_model(model, policy)
    # Largest KV the decision will see in service; 2**18 when no cap is set.
    results = _ap.self_test_model(
        model, policy, max_kv=get_configured_context_limit() or 2**18
    )
    line = (
        f"attention_policy={policy.name} self-test: "
        f"{sum(r.ran for r in results)} forced calls in "
        f"{sum(r.elapsed_s for r in results):.2f}s"
    )
    logger.info(line)
    print(line, file=sys.stderr, flush=True)
    return policy


_TQ4_DRAFT_UNSET = object()  # Fork (M77): draft_kind omitted => the MTP ON checks


def _resolve_tq4_mode_from_env(
    *, kv_bits, kv_quant_scheme, draft_kind=_TQ4_DRAFT_UNSET
):
    # Fork (M72): resolved ONCE at load, before the attention policy; never re-read.
    # Fork (M77): draft_kind = the configured drafter kind (None / "" = MTP OFF).
    if (os.environ.get("MLX_VLM_TQ4_ATTENTION") or "off") == "off":
        return None  # default: nothing from the module is imported or executed
    from .. import tq4_attention as _t4

    try:
        mode = _t4.resolve_mode(os.environ.get(_t4.ENV))
    except ValueError as exc:
        _t4._fail(str(exc))
    if mode is None:
        return None
    _dk = {} if draft_kind is _TQ4_DRAFT_UNSET else {"draft_kind": draft_kind}
    _t4.require_environment(
        mode,
        kv_bits=kv_bits,
        kv_quant_scheme=kv_quant_scheme,
        attention_policy=os.environ.get("MLX_VLM_ATTENTION_POLICY") or "auto",
        mtp_verify_scan=os.environ.get("MLX_VLM_MTP_VERIFY_SCAN") or "per_query",
        # kv_quant_mode omitted: read from the cache constructor's own resolution
        **_dk,
    )
    return mode


def _resolve_tq4_exact_verify_below_from_env(mode, *, draft_kind=_TQ4_DRAFT_UNSET):
    # Fork (M86 W4): the verify gate T, resolved ONCE at load right after the mode; never re-read.
    # Absent (the CLI's neutral "off", or unset / "") returns None and imports nothing.
    raw = os.environ.get("MLX_VLM_TQ4_EXACT_VERIFY_BELOW")
    if raw in (None, "", "off"):
        return None
    from .. import tq4_attention as _t4

    threshold = _t4.resolve_exact_verify_below(raw)
    _dk = {} if draft_kind is _TQ4_DRAFT_UNSET else {"draft_kind": draft_kind}
    _t4.require_exact_verify_below(
        threshold,
        mode=mode,
        mtp_verify_ab=os.environ.get("MLX_VLM_MTP_VERIFY_AB", "0") == "1",
        max_kv_size=get_configured_context_limit(),
        **_dk,
    )
    return threshold


def _apply_tq4_attention_from_env(
    model, mode, *, draft_kind=_TQ4_DRAFT_UNSET, exact_verify_below=None
):
    # Fork (M72): after the attention policy and the verify scan are stamped.
    # Fork (M77): draft_kind = the configured drafter kind (None / "" = no verify stamp allowed).
    # Fork (M86 W4): exact_verify_below = the verify gate T (None: the mode as named, unchanged).
    if mode is None:
        return None
    from .. import tq4_attention as _t4

    if draft_kind is _TQ4_DRAFT_UNSET:
        _t4.require_policy_stamps(model)
    else:
        _t4.require_policy_stamps(model, draft_kind=draft_kind)
    rng = _t4.check_fp16_range(model)
    if exact_verify_below is None:
        _t4.apply_to_model(model, mode)
    else:  # Fork (M86 W4)
        _t4.apply_to_model(
            model, _t4.Tq4Mode(mode, exact_verify_below=exact_verify_below)
        )
    hook = getattr(model, "tq4_attention", None)
    result = _t4.self_test_model(model, hook)
    gate = (
        ""
        if exact_verify_below is None
        else f" exact_verify_below={exact_verify_below}"
    )  # Fork (M86 W4)
    line = (
        f"tq4_attention={mode}{gate} self-test: {result['cells']} cells in "
        f"{result['elapsed_s']:.2f}s; R1 max q bound {rng['max_q_bound']:.4g} "
        f"(limit 2^14), max |codebook| {rng['max_codebook']:.4g}"
    )
    logger.info(line)
    print(line, file=sys.stderr, flush=True)
    return hook


def _apply_mtp_verify_from_env(
    model, *, draft_kind, kv_bits, kv_quant_scheme=None, tq4_mode=None
):
    # Fork (M58): resolved ONCE at load, stamped on the instance; never re-read.
    if (os.environ.get("MLX_VLM_MTP_VERIFY_SCAN") or "per_query") == "per_query" and (
        os.environ.get("MLX_VLM_MTP_VERIFY_AB", "0") != "1"
    ):
        return None  # default: nothing from the module is imported or executed
    from .. import mtp_verify_scan as _mv

    try:
        policy = _mv.resolve_policy(
            os.environ.get(_mv.ENV_SCAN), ab=os.environ.get(_mv.ENV_AB, "0") == "1"
        )
    except ValueError as exc:
        _mv._fail(str(exc))
    if policy is None:
        return None
    _tq4 = {} if tq4_mode is None else {"tq4_mode": tq4_mode}  # Fork (M72)
    _mv.require_environment(
        draft_kind=draft_kind, kv_bits=kv_bits, kv_quant_scheme=kv_quant_scheme, **_tq4
    )
    _mv.require_gpu()
    _mv.apply_to_model(model, policy)
    results = _mv.self_test_model(model, policy)
    line = (
        f"mtp_verify_scan={policy.name}{'+ab' if policy.ab else ''} self-test: "
        f"{sum(r.ran for r in results)} cells in "
        f"{sum(r.elapsed_s for r in results):.2f}s"
    )
    logger.info(line)
    print(line, file=sys.stderr, flush=True)
    return policy


def _sable_mtp_verify_preference(draft_kind):  # Fork: Sable-managed workers only.
    preference = os.environ.get("SABLE_MTP_VERIFY_WORKER")
    if (
        preference in ("joint-first", "per-query")
        and os.environ.get("MLX_VLM_MTP_VERIFY_SCAN") == "joint_v1"
        and os.environ.get("MLX_VLM_MTP_VERIFY_AB", "0") != "1"
        and draft_kind == "mtp"
    ):
        return preference
    return None


def _apply_lazy_embeddings_from_env(model):
    # Fork (M57): `--lazy-prompt-embeddings`, resolved ONCE at load onto the model.
    on = os.environ.get("MLX_VLM_LAZY_PROMPT_EMBEDDINGS", "0") == "1"
    model.lazy_prompt_embeddings = on
    if on:
        line = "lazy_prompt_embeddings=on (text-only qwen3_5 prompts)"
        logger.info(line)
        print(line, file=sys.stderr, flush=True)
    return on


def get_max_num_seqs():
    """Max sequences allowed in the running batch at once (None = unbounded)."""
    raw = os.environ.get("MLX_VLM_MAX_NUM_SEQS", "")
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    return n if n > 0 else None


@functools.lru_cache(maxsize=None)
def _parse_continuation_cache_bytes(raw: str) -> int:
    # Fork (C485): cached, so a value that is not a number warns once, not on every pass.
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Ignoring MLX_VLM_CONTINUATION_CACHE_BYTES=%r: not a number of bytes. "
            "Using %d.",
            raw,
            DEFAULT_CONTINUATION_CACHE_BYTES,
        )
        return DEFAULT_CONTINUATION_CACHE_BYTES


def get_continuation_cache_bytes() -> int:
    """Memory that paused continuations may keep before the oldest is evicted."""
    return _parse_continuation_cache_bytes(
        os.environ.get(
            "MLX_VLM_CONTINUATION_CACHE_BYTES", str(DEFAULT_CONTINUATION_CACHE_BYTES)
        )
    )


def get_server_max_tokens():
    return int(os.environ.get("MLX_VLM_MAX_TOKENS", DEFAULT_MAX_TOKENS))


def get_server_min_pixels():
    value = os.environ.get("MLX_VLM_MIN_PIXELS")
    return int(value) if value else None


def get_server_max_pixels():
    value = os.environ.get("MLX_VLM_MAX_PIXELS")
    return int(value) if value else None


def get_token_queue_timeout():
    return runtime.config.token_queue_timeout


# Fork: cached/inline-path speculative wiring (O40, 715b06b) — upstream's server has
# no inline drafter dispatch.
def _inline_draft_kwargs(draft_kind, draft_model, args) -> dict:
    """gen_kwargs wiring for the cached/inline path (O40). suffix AND mtp run inline
    through generate_step -> run_speculative_rounds (B==1); structured output falls
    back to plain decode for both (grammar-blind drafts + the speculative path applies
    no grammar mask — the suffix precedent); eagle3/dflash never wire inline."""
    if (
        draft_kind in ("suffix", "mtp")
        and draft_model is not None
        and not getattr(args, "logits_processors", None)
    ):
        return {"draft_model": draft_model, "draft_kind": draft_kind}
    return {}


def _drafter_conflict(draft_kind, draft_model_loaded, args, *, cached: bool):
    """Reject feature combinations that the selected worker path cannot honor.

    Fork: cached MTP and suffix fall back to plain decode for structured output.
    Eagle3 and DFlash support thinking budgets through continuous batching, and
    keep the existing cached-path rejection because that path cannot run them.
    """
    if not draft_model_loaded:
        return None
    if draft_kind == "suffix" or (draft_kind == "mtp" and cached):
        return None
    if getattr(args, "logits_processors", None) is not None:
        return "Structured response_format is not supported with speculative decoding."
    if cached and getattr(args, "thinking_budget", None) is not None:
        return (
            "thinking_budget is not supported with speculative decoding in the server."
        )
    return None


def get_speculative_batch_coalesce_s():
    raw = os.environ.get(
        "MLX_VLM_SPEC_BATCH_COALESCE_MS", str(DEFAULT_SPECULATIVE_BATCH_COALESCE_MS)
    )
    try:
        return max(0.0, float(raw)) / 1000.0
    except ValueError:
        return DEFAULT_SPECULATIVE_BATCH_COALESCE_MS / 1000.0


def get_log_progress_interval():
    """Number of decoded tokens between INFO progress messages (0 disables)."""
    raw = os.environ.get(
        "MLX_VLM_LOG_PROGRESS_INTERVAL", str(DEFAULT_LOG_PROGRESS_INTERVAL)
    )
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(
            "Invalid MLX_VLM_LOG_PROGRESS_INTERVAL=%r; falling back to %d.",
            raw,
            DEFAULT_LOG_PROGRESS_INTERVAL,
        )
        return DEFAULT_LOG_PROGRESS_INTERVAL


# Fork (C26): _position_seed/_position_keys/_PositionedTargetSampler are
# DE-DUPLICATED into generate/ar.py — this module carried a drifted twin of the
# ar copy, and the drift (ar's twin lacking top_k/min_p) is what made
# generate_step's seeded guard unreachable on every deployed profile, silently
# dropping request seeds (C26). One definition, imported here, keeps the two
# serving paths distributionally identical by construction. The names stay
# bound in this module for existing importers and the dropped-upstream guard.
from ..generate.ar import _effective_prefill_draft  # Fork (M87 s3)
from ..generate.ar import (  # noqa: E402  Fork (C26): see de-duplication note above
    _is_backend_error,
    _position_keys,
    _position_seed,
    _PositionedTargetSampler,
)


def get_server_enable_thinking():
    raw = os.environ.get("MLX_VLM_ENABLE_THINKING")
    if raw is None:
        return DEFAULT_ENABLE_THINKING
    return raw.lower() in ("1", "true", "yes", "on")


def get_server_thinking_budget():
    raw = os.environ.get("MLX_VLM_THINKING_BUDGET")
    return None if raw is None else int(raw)


def get_server_thinking_start_token():
    return os.environ.get("MLX_VLM_THINKING_START_TOKEN")


def get_server_thinking_end_token():
    return os.environ.get("MLX_VLM_THINKING_END_TOKEN")


def get_server_generation_defaults() -> dict:
    # Fork: fork-only (--generation-defaults). Upstream has no per-model default
    # payload; applied only to fields the request omits, so request params win.
    """Per-model generation defaults forwarded from the registry (``--generation-defaults``,
    a JSON object stored in ``MLX_VLM_GENERATION_DEFAULTS``). Applied by ``_build_gen_args``
    only for fields the request omits (request params always win).

    Keys are validated against ``GenerationArguments`` fields and **an unknown key raises**
    (fail loud and fast — a typo would otherwise mean silently-wrong sampling). Returns ``{}``
    when unset."""
    raw = os.environ.get("MLX_VLM_GENERATION_DEFAULTS")
    if not raw:
        return {}
    try:
        defaults = json.loads(raw)
    except (ValueError, TypeError) as e:
        raise ValueError(f"--generation-defaults is not valid JSON: {e}") from e
    if not isinstance(defaults, dict):
        raise ValueError(
            "--generation-defaults must be a JSON object (mapping of param -> value)"
        )
    known = set(GenerationArguments.__dataclass_fields__)
    unknown = sorted(set(defaults) - known)
    if unknown:
        raise ValueError(
            f"--generation-defaults has unknown key(s) {unknown}; valid generation params: "
            f"{sorted(known)}"
        )
    return defaults


def get_expert_cache_gb():
    raw = os.environ.get("EXPERT_CACHE_GB", "")
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid EXPERT_CACHE_GB=%r; ignoring.", raw)
        return None


def get_quantized_kv_bits():
    kv_bits = float(os.environ.get("KV_BITS", 0))
    return kv_bits or None


def get_quantized_kv_split_bits():
    def _read(name):
        raw = os.environ.get(name)
        return float(raw) if raw else None

    return _read("KV_KEY_BITS"), _read("KV_VALUE_BITS")


def get_kv_split_schemes():
    return os.environ.get("KV_KEY_SCHEME"), os.environ.get("KV_VALUE_SCHEME")


def get_kv_group_size():
    return int(os.environ.get("KV_GROUP_SIZE", DEFAULT_KV_GROUP_SIZE))


def get_kv_quant_scheme():
    return os.environ.get("KV_QUANT_SCHEME", DEFAULT_KV_QUANT_SCHEME)


def get_max_kv_size(model: str):
    max_kv_tokens = int(os.environ.get("MAX_KV_SIZE", 0))
    if max_kv_tokens == 0:
        return None
    if get_quantized_kv_bits() is not None:
        logger.warning("Model %s uses QuantizedKVCache; MAX_KV_SIZE is ignored.", model)
        return None
    return max_kv_tokens


def get_configured_context_limit():
    if runtime.config.max_kv_size is not None:
        return runtime.config.max_kv_size or None
    max_kv_tokens = int(os.environ.get("MAX_KV_SIZE", 0))
    return max_kv_tokens or None


def _count_prompt_tokens(raw_inputs: dict) -> int:
    input_ids = raw_inputs["input_ids"]
    return input_ids.size if hasattr(input_ids, "size") else len(input_ids)


# Fork: this constant pair plus _resolve_generation_budget / _apply_generation_budget
# / get_min_output_tokens below REPLACE upstream's _check_configured_context_budget
# (02e8046d). Upstream rejects when prompt+max_tokens exceeds MAX_KV_SIZE; the fork
# treats max_tokens as intent and clamps to what is left, rejecting only below the
# floor. Reviewed divergence, recorded in .symbol-exclusions, tested by the
# fork-only tests/test_context_budget.py. Do NOT restore upstream's function:
# running both would reject requests the clamp exists to serve.
#
# Floor for the clamped generation budget. When the remaining context
# (MAX_KV_SIZE - prompt) falls below this, the request is rejected instead
# of clamped — a budget this small can't hold a meaningful response.
DEFAULT_MIN_OUTPUT_TOKENS = 2048

# When clamping shrinks the budget, thinking_budget is capped to this share
# of the effective budget so a thinking model exits its think phase with
# room left to produce a visible answer.
THINKING_BUDGET_CLAMP_RATIO = 0.8


def get_min_output_tokens():
    return int(os.environ.get("MIN_OUTPUT_TOKENS", DEFAULT_MIN_OUTPUT_TOKENS))


def _resolve_generation_budget(
    prompt_tokens: int, max_tokens: Optional[int], *, log_clamp: bool = True
) -> int:
    # Fork: fork-only (02e8046d) — see the note above DEFAULT_MIN_OUTPUT_TOKENS.
    """Resolve the effective generation budget for a request.

    Soft-max semantics: ``max_tokens`` expresses intent. When the remaining
    context (MAX_KV_SIZE - prompt) can't honor it, the budget is clamped to
    what's left. Raises PromptTooLongError only when the request doesn't fit
    as asked AND the remaining budget is below MIN_OUTPUT_TOKENS.
    """
    requested = max(0, int(max_tokens or 0))
    context_limit = get_configured_context_limit()
    if context_limit is None:
        return requested
    remaining = context_limit - prompt_tokens
    if requested <= remaining:
        return requested
    floor = get_min_output_tokens()
    if remaining <= 0:
        raise PromptTooLongError(
            f"Prompt uses {prompt_tokens} tokens but the context window is only "
            f"{context_limit} (MAX_KV_SIZE). Start a new chat or shorten the prompt."
        )
    if remaining < floor:
        raise PromptTooLongError(
            f"Prompt uses {prompt_tokens} of {context_limit} context tokens, "
            f"leaving {remaining} for generation (< MIN_OUTPUT_TOKENS={floor}). "
            "Start a new chat or shorten the prompt."
        )
    if log_clamp:
        logger.warning(
            "max_tokens clamped to remaining context: requested=%d prompt=%d "
            "limit=%d effective=%d",
            requested,
            prompt_tokens,
            context_limit,
            remaining,
        )
    return remaining


def _apply_generation_budget(args: "GenerationArguments", prompt_tokens: int) -> None:
    """Clamp ``args.max_tokens`` in place to fit the configured context window,
    and always reserve answer headroom for thinking.

    ``thinking_budget`` is both *defaulted* and *capped* to
    ``THINKING_BUDGET_CLAMP_RATIO * max_tokens`` so a forced close always leaves
    room to produce an answer (instead of thinking consuming the whole allowance
    and yielding no visible response). The criteria only actually fires for
    thinking prompts, so this is a no-op for non-thinking requests.
    """
    # Fork (P369 round-5 F16): only None selects the server default; 0 stays 0.
    requested = max(
        0,
        int(get_server_max_tokens() if args.max_tokens is None else args.max_tokens),
    )
    effective = _resolve_generation_budget(prompt_tokens, requested)
    args.max_tokens = effective
    headroom_cap = max(1, int(effective * THINKING_BUDGET_CLAMP_RATIO))
    if args.thinking_budget is None:
        args.thinking_budget = headroom_cap
    else:
        args.thinking_budget = min(args.thinking_budget, headroom_cap)


def get_quantized_kv_start():
    return int(os.environ.get("QUANTIZED_KV_START", DEFAULT_QUANTIZED_KV_START))


def get_kv_prealloc_tokens():
    # Fork: fork-only (739f7ff1). Same KV_PREALLOC_TOKENS floor apc.py reads via
    # _kv_prealloc_floor; upstream preallocates nothing.
    n = int(os.environ.get("KV_PREALLOC_TOKENS", 0))
    return n or None


def get_top_logprobs_k():
    """Max per-token top_logprobs honored by the server (0 = disabled).

    Set via TOP_LOGPROBS_K env var. OpenAI caps this at 20. When 0, requests
    with top_logprobs>0 still succeed but the top_logprobs list stays empty.
    """
    k = int(os.environ.get("TOP_LOGPROBS_K", 0))
    return max(0, min(k, 20))


def _token_window_rate(token_times: List[float], window: int) -> Optional[float]:
    if len(token_times) < 2:
        return None
    subset = token_times[-window:]
    if len(subset) < 2:
        return None
    elapsed = subset[-1] - subset[0]
    if elapsed <= 0:
        return None
    return (len(subset) - 1) / elapsed


def _token_window_rate_first(token_times: List[float], window: int) -> Optional[float]:
    if len(token_times) < 2:
        return None
    subset = token_times[:window]
    if len(subset) < 2:
        return None
    elapsed = subset[-1] - subset[0]
    if elapsed <= 0:
        return None
    return (len(subset) - 1) / elapsed


class ServerMetricsStore:
    """Rolling request metrics and lifetime counters for the server."""

    def __init__(self, history_limit: int = METRICS_HISTORY_LIMIT):
        self.history_limit = history_limit
        self.reset()

    def reset(self):
        self.started_at = time.time()
        self._lock = Lock()
        self._latest: Optional[dict] = None
        self._recent = deque(maxlen=self.history_limit)
        self._requests_started = 0
        self._requests_completed = 0
        self._requests_failed = 0
        self._streaming_requests = 0
        self._in_flight = 0
        self._prompt_tokens_total = 0
        self._completion_tokens_total = 0
        self._generated_tokens_total = 0
        self._request_time_total_s = 0.0
        self._decode_time_total_s = 0.0
        self._last_request_at: Optional[float] = None
        self._last_error: Optional[dict] = None
        # Fork (M87 s1): serial APC memory reports of requests that ended
        # without a completed envelope (cancelled, failed, refused, zero budget).
        self._apc_memory_terminal = deque(maxlen=self.history_limit)

    def record_apc_memory(self, record: dict) -> None:
        """Fork (M87 s1): publish one terminal serial APC memory report."""
        with self._lock:
            self._apc_memory_terminal.append(dict(record))

    def begin_request(self, *, endpoint: str, model: str, stream: bool):
        with self._lock:
            self._requests_started += 1
            self._in_flight += 1
            if stream:
                self._streaming_requests += 1
            in_flight = self._in_flight
        logger.info(
            "Request started: endpoint=%s model=%s stream=%s in_flight=%d",
            endpoint,
            model,
            stream,
            in_flight,
        )

    def record_success(self, envelope: dict):
        payload = dict(envelope)
        with self._lock:
            self._requests_completed += 1
            self._in_flight = max(0, self._in_flight - 1)
            self._latest = payload
            self._recent.append(payload)
            self._last_request_at = payload.get("timestamp_unix")
            self._prompt_tokens_total += int(payload.get("prompt_tokens") or 0)
            self._completion_tokens_total += int(payload.get("completion_tokens") or 0)
            self._generated_tokens_total += int(payload.get("generated_tokens") or 0)
            self._request_time_total_s += float(payload.get("request_elapsed_s") or 0.0)
            self._decode_time_total_s += float(payload.get("decode_elapsed_s") or 0.0)
            in_flight = self._in_flight
        # Fork: the line adds session=%s cached_tokens=%d to upstream's format.
        # backend=%s is upstream's and now carries a truthful value (see
        # ``resolve_backend_label``); these two are what say whether a request
        # that took the serial cached-session path actually reused a prefix.
        _sdpa_fmt, _sdpa_args = "", ()  # Fork (M57): only under a non-auto policy
        if payload.get("sdpa_forced") is not None:
            _sdpa_fmt = " sdpa_forced=%d sdpa_auto=%d"
            _sdpa_args = (payload["sdpa_forced"], payload.get("sdpa_auto") or 0)
        _verify_text = _format_verify_counters(payload)  # Fork (M58)
        if _verify_text:  # Fork (M58): only under a non-default scan policy
            _sdpa_fmt += " %s"
            _sdpa_args += (_verify_text,)
        logger.info(
            "Request completed: endpoint=%s model=%s stream=%s backend=%s "
            "session=%s cached_tokens=%d "
            "prompt_tokens=%d generated_tokens=%d elapsed=%.3fs "
            "prefill=%.1f tok/s decode=%.1f tok/s finish_reason=%s in_flight=%d"
            + _sdpa_fmt,
            payload.get("endpoint"),
            payload.get("model"),
            payload.get("stream"),
            payload.get("backend"),
            payload.get("session_id"),
            int(payload.get("cached_tokens") or 0),
            int(payload.get("prompt_tokens") or 0),
            int(payload.get("generated_tokens") or 0),
            float(payload.get("request_elapsed_s") or 0.0),
            float(payload.get("prefill_tok_s") or 0.0),
            float(payload.get("decode_tok_s") or 0.0),
            payload.get("finish_reason"),
            in_flight,
            *_sdpa_args,
        )

    def record_failure(self, *, endpoint: str, model: str, stream: bool, error: str):
        with self._lock:
            self._requests_failed += 1
            self._in_flight = max(0, self._in_flight - 1)
            self._last_request_at = time.time()
            self._last_error = {
                "timestamp_unix": self._last_request_at,
                "endpoint": endpoint,
                "model": model,
                "stream": bool(stream),
                "error": error,
            }
            in_flight = self._in_flight
        logger.warning(
            "Request failed: endpoint=%s model=%s stream=%s error=%s in_flight=%d",
            endpoint,
            model,
            stream,
            error,
            in_flight,
        )

    def snapshot(self) -> dict:
        with self._lock:
            latest = dict(self._latest) if self._latest is not None else None
            recent = [dict(item) for item in list(self._recent)[-METRICS_RECENT_LIMIT:]]
            requests_completed = self._requests_completed
            avg_request_time = (
                self._request_time_total_s / requests_completed
                if requests_completed > 0
                else 0.0
            )
            avg_request_tok_s = (
                self._completion_tokens_total / self._request_time_total_s
                if self._request_time_total_s > 0
                else 0.0
            )
            avg_decode_tok_s = (
                self._generated_tokens_total / self._decode_time_total_s
                if self._decode_time_total_s > 0
                else 0.0
            )
            last_error = (
                dict(self._last_error) if self._last_error is not None else None
            )
            last_request_at = self._last_request_at
            apc_memory_terminal = [  # Fork (M87 s1)
                dict(item)
                for item in list(self._apc_memory_terminal)[-METRICS_RECENT_LIMIT:]
            ]
            snapshot = {
                "latest": latest,
                "recent": recent,
                "summary": {
                    "uptime_s": max(0.0, time.time() - self.started_at),
                    "requests_started": self._requests_started,
                    "requests_completed": requests_completed,
                    "requests_failed": self._requests_failed,
                    "streaming_requests": self._streaming_requests,
                    "in_flight": self._in_flight,
                    "prompt_tokens_total": self._prompt_tokens_total,
                    "completion_tokens_total": self._completion_tokens_total,
                    "generated_tokens_total": self._generated_tokens_total,
                    "avg_request_time_s": avg_request_time,
                    "avg_request_tok_s": avg_request_tok_s,
                    "avg_decode_tok_s": avg_decode_tok_s,
                    "last_request_at": last_request_at,
                    "last_error": last_error,
                },
            }
        if apc_memory_terminal:  # Fork (M87 s1): absent off the serial pool
            snapshot["apc_memory_terminal"] = apc_memory_terminal
        return snapshot


# Fork (M87 s2, scope 7): fork-only helper.
def name_request_for_policy(args, request_id: str) -> None:
    """Under the serial policy every request's memory line names it by the id
    its response carries; nothing changes without the policy."""
    policy = getattr(runtime.response_generator, "serial_prefix_policy", None)
    if args.serial_request_id is None and callable(policy) and policy():
        args.serial_request_id = request_id


# Fork (M87 s1): fork-only helper.
def _publish_terminal_apc_memory(request_id, outcome, reason, report) -> None:
    """Publish a serial request's finalized ``apc_memory`` report in /metrics
    when the request ends without a completed metrics envelope."""
    store = getattr(runtime, "metrics", None)
    record = getattr(store, "record_apc_memory", None)
    if record is None:
        return
    record(
        {
            "request_id": request_id,
            "outcome": outcome,
            "reason": reason,
            "timestamp_unix": time.time(),
            "apc_memory": report,
        }
    )


def _prompt_eval_time_from_tps(
    prompt_tokens: int, prompt_tps: Optional[float]
) -> Optional[float]:
    if prompt_tokens <= 0 or prompt_tps is None or prompt_tps <= 0:
        return None
    return prompt_tokens / prompt_tps


def _decode_elapsed_from_metrics(
    token_times: List[float],
    generated_tokens: int,
    generation_tps: Optional[float],
) -> Optional[float]:
    if len(token_times) >= 2:
        elapsed = token_times[-1] - token_times[0]
        if elapsed > 0:
            return elapsed
    if generated_tokens > 0 and generation_tps is not None and generation_tps > 0:
        return generated_tokens / generation_tps
    return None


def _format_verify_counters(payload: dict) -> str:  # Fork (M58); P426: + draft_*
    import json

    parts = []
    for key in sorted(k for k in payload if k.startswith(("verify_", "draft_"))):
        value = payload[key]
        if isinstance(value, dict):
            value = json.dumps(value, sort_keys=True, separators=(",", ":"))
        parts.append(f"{key}={value}")
    return " ".join(parts)


def _build_metrics_envelope(
    *,
    endpoint: str,
    model: str,
    stream: bool,
    backend: str,
    prompt_tokens: int,
    completion_tokens: int,
    generated_tokens: int,
    request_elapsed_s: float,
    request_started_s: float,
    token_times: Optional[List[float]] = None,
    prompt_tps: Optional[float] = None,
    generation_tps: Optional[float] = None,
    decode_elapsed_s: Optional[float] = None,
    peak_memory_gb: Optional[float] = None,
    finish_reason: Optional[str] = None,
    image_count: int = 0,
    audio_count: int = 0,
    structured_output: bool = False,
    thinking_enabled: bool = False,
    tool_parser: Optional[str] = None,
    tool_calls: bool = False,
    # Fork: ``session_id`` and ``cached_tokens`` are fork additions. ``backend``
    # alone says a request took the serial cached-session path; these two say
    # whether that serialization bought anything. A cached_session request with
    # cached_tokens=0 reused no prefix and paid the serialization for nothing,
    # which is the diagnostic that previously had to be reconstructed from
    # interleaved prefill/completed timestamps across concurrent requests.
    session_id: Optional[str] = None,
    cached_tokens: int = 0,
    sdpa_forced: Optional[int] = None,  # Fork (M57): fused_v1 request counters
    sdpa_auto: Optional[int] = None,  # Fork (M57)
    verify_counters: Optional[dict] = None,  # Fork (M58): joint_v1 request counters
    draft_counters: Optional[dict] = None,  # Fork (P426): per-request drafter counters
    apc_memory: Optional[dict] = None,  # Fork (M87 s1): serial APC memory windows
) -> dict:
    token_times = token_times or []
    ttft_s = max(0.0, token_times[0] - request_started_s) if token_times else None
    if decode_elapsed_s is None:
        decode_elapsed_s = _decode_elapsed_from_metrics(
            token_times, generated_tokens, generation_tps
        )
    decode_tok_s = None
    if generation_tps is not None and generation_tps > 0:
        decode_tok_s = generation_tps
    elif decode_elapsed_s is not None and decode_elapsed_s > 0 and generated_tokens > 0:
        decode_tok_s = generated_tokens / decode_elapsed_s
    prompt_eval_time_s = _prompt_eval_time_from_tps(prompt_tokens, prompt_tps)
    request_tok_s = (
        completion_tokens / request_elapsed_s if request_elapsed_s > 0 else 0.0
    )
    envelope = {
        "timestamp_unix": time.time(),
        "endpoint": endpoint,
        "model": model,
        "stream": bool(stream),
        "backend": backend,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "generated_tokens": int(generated_tokens),
        "reasoning_tokens": max(0, int(generated_tokens) - int(completion_tokens)),
        "total_tokens": int(prompt_tokens) + int(completion_tokens),
        "prompt_eval_time_s": prompt_eval_time_s,
        # Fork note for benchmark tables: on a prefix-cache HIT this is an
        # EFFECTIVE rate, not a hardware one. ``prompt_tps`` comes from
        # ``generate/dispatch.py``, which divides the whole logical prompt
        # (reused prefix + suffix) by the time spent prefilling the suffix only,
        # so a 91%-reused prompt reports ~10x the achievable throughput. That is
        # upstream's definition and it is the same on every path, so it is
        # consistent rather than wrong -- but the honest prefill COST on a cache
        # hit is ``prompt_eval_time_s`` (which inverts it back to real elapsed
        # seconds) or ``ttft_s``, not this rate. Cross-check ``cached_tokens``
        # before quoting it.
        "prefill_tok_s": prompt_tps,
        "ttft_s": ttft_s,
        "decode_elapsed_s": decode_elapsed_s,
        "request_elapsed_s": request_elapsed_s,
        "request_tok_s": request_tok_s,
        "decode_tok_s": decode_tok_s,
        "sliding_decode_tok_s_first_32": _token_window_rate_first(token_times, 32),
        "sliding_decode_tok_s_first_64": _token_window_rate_first(token_times, 64),
        "sliding_decode_tok_s_last_32": _token_window_rate(token_times, 32),
        "sliding_decode_tok_s_last_64": _token_window_rate(token_times, 64),
        "peak_memory_gb": peak_memory_gb,
        "finish_reason": finish_reason,
        "image_count": int(image_count),
        "audio_count": int(audio_count),
        "structured_output": bool(structured_output),
        "thinking_enabled": bool(thinking_enabled),
        "tool_parser": tool_parser,
        "tool_calls": bool(tool_calls),
        "apc_enabled": runtime.apc_manager is not None,
        # Fork: see the note on the two parameters above.
        "session_id": session_id,
        "cached_tokens": max(0, int(cached_tokens or 0)),
    }
    if sdpa_forced is not None:  # Fork (M57): absent under auto (byte-identical)
        envelope["sdpa_forced"] = int(sdpa_forced)
        envelope["sdpa_auto"] = int(sdpa_auto or 0)
    if verify_counters:  # Fork (M58): absent under per_query (byte-identical)
        envelope.update(verify_counters)
    if draft_counters:  # Fork (P426): absent when no drafter ran (byte-identical)
        envelope.update(draft_counters)
    if apc_memory is not None:  # Fork (M87 s1): absent off the serial pool
        envelope["apc_memory"] = apc_memory
    return envelope


# Fork (P426): the per-request drafter counters of ``GenerationMetrics``
_DRAFT_KEYS = ("draft_kind", "draft_rounds", "draft_n", "draft_n_accepted")


def draft_counters_of(metrics) -> Optional[dict]:  # Fork (P426)
    """A request's ``draft_*`` counters when a drafter ran (``draft_rounds`` set), else None.

    They are diffs of the drafter's lifetime counters (``speculative_stats_since``). On the ``cached_session`` path they are
    exact whatever the HTTP concurrency: the request runs inline on the daemon thread that owns the model, snapshot to diff,
    and no batch step runs meanwhile. On the ``continuous_batching`` path rounds are batch-wide, so concurrent requests share
    them (and an inline cached request between batch steps is counted too) — consumers needing exact attribution require
    ``backend=cached_session`` on the request's ``Request completed`` line (P426 does).
    """
    if getattr(metrics, "draft_rounds", None) is None:
        return None
    return {key: getattr(metrics, key, None) for key in _DRAFT_KEYS}


def load_model_resources(
    model_path: str, adapter_path: Optional[str], *, progress_callback=None
):
    """
    Loads model, processor, and config based on paths.
    Handles potential loading errors.
    """
    try:
        logger.info("Loading model: %s", model_path)
        if adapter_path:
            logger.info("Loading adapter: %s", adapter_path)
        # Use the load function from utils.py which handles path resolution and loading
        trust_remote_code = get_trust_remote_code()
        progress_kwargs = (
            {"progress_callback": progress_callback}
            if progress_callback is not None
            else {}
        )
        if runtime.distributed_worker is not None:
            model, processor = runtime.distributed_worker.load(
                model_path,
                adapter_path,
                trust_remote_code=trust_remote_code,
                **progress_kwargs,
            )
        else:
            model, processor = load(
                model_path,
                adapter_path,
                trust_remote_code=trust_remote_code,
                expert_cache_gb=get_expert_cache_gb(),
                max_kv_size=get_configured_context_limit(),
                **progress_kwargs,
            )
        if hasattr(model, "system_one"):
            from ..models.d1_lfm3_vl.d1 import REFUSAL

            raise ValueError(REFUSAL)
        config = model.config
        logger.info("Model and processor loaded successfully.")
        return model, processor, config
    except ModelLoadCancelled:
        raise
    except Exception as e:
        logger.exception("Error loading model %s: %s", model_path, e)
        raise HTTPException(status_code=400, detail=f"Failed to load model: {e}")


# =============================================================================
# ResponseGenerator - Concurrent Request Handling with Threaded Batching
# =============================================================================


@dataclass
class GenerationArguments:
    """Arguments for a generation request."""

    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = 0
    min_p: float = 0.0
    top_n_sigma: float = 0.0
    p_less: bool = False
    typical_p: float = 1.0
    seed: Optional[int] = None
    logprobs: bool = False
    repetition_penalty: Optional[float] = None
    repetition_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE
    presence_penalty: Optional[float] = None
    presence_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE
    frequency_penalty: Optional[float] = None
    frequency_context_size: Optional[int] = DEFAULT_REPETITION_CONTEXT_SIZE
    max_denoising_steps: Optional[int] = None
    block_length: Optional[int] = None
    num_to_transfer: Optional[int] = None
    max_transfer_per_step: Optional[int] = None
    editing_threshold: Optional[float] = None
    max_post_steps: Optional[int] = None
    stability_steps: Optional[int] = None
    diffusion_full_canvas: Optional[bool] = None
    diffusion_min_canvas_length: Optional[int] = None
    diffusion_max_canvas_length: Optional[int] = None
    diffusion_sampler: Optional[str] = None
    threshold: Optional[float] = None
    min_threshold: Optional[float] = None
    logit_bias: Optional[dict] = None
    enable_thinking: bool = DEFAULT_ENABLE_THINKING
    reasoning: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    thinking_budget: Optional[int] = None
    thinking_start_token: Optional[str] = None
    thinking_end_token: Optional[str] = None
    skip_special_tokens: bool = True
    logits_processors: Optional[List[Callable[[mx.array, mx.array], mx.array]]] = None
    # Per-tenant salt for APC. When set, it's mixed into ``extra_hash`` so
    # cached blocks from one tenant can't be reused (or detected via timing)
    # by another. None = no salt = single-tenant behaviour.
    tenant_id: Optional[str] = None
    min_pixels: Optional[int] = None
    max_pixels: Optional[int] = None
    resize_shape: Optional[Tuple[int, int]] = None
    # Internal rendered boundary, never accepted as an unchecked token offset.
    cache_prefix: Optional[str] = None
    cache_checkpoint_len: int = 0
    # Fork: only the ordinary chat endpoint opts into the worker's serial plan.
    serial_prefix: bool = False
    serial_request_id: Optional[str] = None
    # Fork (M87 s2): the chat id resolved for the request (header, body,
    # metadata); on the serial pool it says whose record a match is.
    serial_chat_id: Optional[str] = None
    serial_request_local: bool = False
    serial_cancel: Optional[Event] = None
    # Fork (M87 s2, scope 5): ``(prompt, raw inputs)`` a streamed serial
    # request's budget check prepared; its admission takes them, so the media
    # are read once.
    serial_prepared: Optional[tuple] = None
    emit_prompt_progress: bool = False

    def __post_init__(self):
        self.temperature = clamp_temperature(self.temperature)
        for name in ("min_pixels", "max_pixels"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        if (
            self.min_pixels is not None
            and self.max_pixels is not None
            and self.min_pixels > self.max_pixels
        ):
            raise ValueError("min_pixels must not exceed max_pixels")

    def preprocessing_kwargs(self) -> dict:
        """Per-request image options; never mutate the shared processor."""
        return {
            key: getattr(self, key)
            for key in ("min_pixels", "max_pixels", "resize_shape")
            if getattr(self, key) is not None
        }

    def diffusion_kwargs(self) -> dict:
        """Diffusion-only generation kwargs explicitly supplied by a request."""
        kw = {}
        for key in (
            "max_denoising_steps",
            "block_length",
            "num_to_transfer",
            "max_transfer_per_step",
            "editing_threshold",
            "max_post_steps",
            "stability_steps",
            "diffusion_full_canvas",
            "diffusion_min_canvas_length",
            "diffusion_max_canvas_length",
            "diffusion_sampler",
            "threshold",
            "min_threshold",
        ):
            value = getattr(self, key)
            if value is not None:
                kw[key] = value
        return kw

    def to_generate_kwargs(self) -> dict:
        """Convert to kwargs dict for generate()/stream_generate()."""
        kw = {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "top_n_sigma": self.top_n_sigma,
            "p_less": self.p_less,
            "typical_p": self.typical_p,
            "enable_thinking": self.enable_thinking,
        }
        if self.seed is not None:
            kw["seed"] = self.seed
        if self.repetition_penalty is not None:
            kw["repetition_penalty"] = self.repetition_penalty
        if self.repetition_context_size is not None:
            kw["repetition_context_size"] = self.repetition_context_size
        if self.presence_penalty is not None:
            kw["presence_penalty"] = self.presence_penalty
        if self.presence_context_size is not None:
            kw["presence_context_size"] = self.presence_context_size
        if self.frequency_penalty is not None:
            kw["frequency_penalty"] = self.frequency_penalty
        if self.frequency_context_size is not None:
            kw["frequency_context_size"] = self.frequency_context_size
        if self.logit_bias is not None:
            kw["logit_bias"] = self.logit_bias
        if self.thinking_budget is not None:
            kw["thinking_budget"] = self.thinking_budget
        if self.thinking_start_token is not None:
            kw["thinking_start_token"] = self.thinking_start_token
        if self.thinking_end_token is not None:
            kw["thinking_end_token"] = self.thinking_end_token
        if self.logits_processors is not None:
            kw["logits_processors"] = self.logits_processors
        if self.tenant_id is not None:
            kw["apc_tenant"] = self.tenant_id
        kw.update(self.diffusion_kwargs())
        kw.update(self.preprocessing_kwargs())
        return kw

    def to_template_kwargs(self) -> dict:
        """Convert to kwargs for apply_chat_template()."""
        kw = {"enable_thinking": self.enable_thinking}
        if self.reasoning is not None:
            kw["reasoning"] = self.reasoning
        if self.reasoning_effort is not None:
            kw["reasoning_effort"] = self.reasoning_effort
            # Muse Glimmer's chat template reads the reasoning_strength alias.
            kw["reasoning_strength"] = self.reasoning_effort
        if self.thinking_budget is not None:
            kw["thinking_budget"] = self.thinking_budget
        if self.thinking_start_token is not None:
            kw["thinking_start_token"] = self.thinking_start_token
        if self.thinking_end_token is not None:
            kw["thinking_end_token"] = self.thinking_end_token
        return kw


@dataclass
class GenerationContext:
    """Context returned when a request is queued."""

    uid: int
    prompt_tokens: int
    # Fork: ``backend`` is a fork addition. The GPU worker has four mutually
    # exclusive paths (continuous batching, the fork's inline per-chat
    # ``_process_cached_request``, diffusion, speculative) and only the worker
    # knows which one a given request took. Stamping it here — at the point the
    # path is chosen, next to the matching ``_log_prefill_started`` call — is
    # what lets the metrics envelope report the path that RAN. The endpoints
    # used to infer it from ``runtime.response_generator is not None``, which is
    # true for the whole process lifetime once a model is loaded and therefore
    # labelled every serial cached-session request "continuous_batching".
    # The default matches the plain BatchGenerator path, which is what a bare
    # ``GenerationContext(uid=..., prompt_tokens=...)`` construction means.
    backend: str = BACKEND_CONTINUOUS_BATCHING


@dataclass
class QueuedGenerationRequest:
    """Preprocessed generation request waiting for the GPU worker.

    Upstream's fields come first; ``prompt_cache_state`` and ``prompt`` are
    fork additions carrying the per-chat cached-request path (see
    ``ResponseGenerator.generate``). Attribute access rather than tuple
    unpacking is deliberate: the queue previously carried a 7-tuple that the
    batch loop read as ``_item[:5]``, the speculative loop as ``*_extra``, and
    the diffusion loop as a bare 5-tuple -- which raised ValueError on every
    diffusion request.
    """

    rqueue: Queue
    raw_inputs: dict
    prompt_tokens: int
    args: GenerationArguments
    thinking_budget_criteria: Optional[ThinkingBudgetCriteria] = None
    images: Optional[List] = None
    videos: Optional[List] = None
    audio: Optional[List] = None
    apc_semantic_hash: Optional[int] = None
    request_id: Optional[str] = None
    queued_at: float = field(default_factory=time.perf_counter)
    # Fork: the per-chat cached-request path (see ``ResponseGenerator.generate``).
    prompt_cache_state: Optional["PromptCacheState"] = None
    prompt: Optional[str] = None
    # Fork (M48): per-request retention plan (boundary + echo predictor); never on the session.
    session_retention: Optional[Any] = None
    # Fork (P369 round-6 F23): per-request asymmetric-rendering flag.
    is_asymmetric_rendering: Optional[bool] = None
    session: Optional[InferenceSession] = None
    # Fork: the request owns cancellation from admission through consumption.
    serial_cancel: Optional[Event] = None
    # Fork (M87 s2, scope 7): its admission under the worker's limit (_Admitted).
    admission: Optional[Any] = None

    def fail(self, error):
        _notify_queues((self.rqueue,), error, None)
        if self.session is not None and self.session is not self.rqueue:
            _notify_queues((self.session,), error, None)


@dataclass
class GenerationMetrics:
    """Runtime metrics collected while consuming generation output."""

    token_times: List[float] = field(default_factory=list)
    peak_memory: float = 0.0
    cached_tokens: int = 0
    prompt_tps: Optional[float] = None
    generation_tps: Optional[float] = None
    last_chunk_at: Optional[float] = None
    last_chunk_rate: Optional[float] = None
    generated_tokens: int = 0
    first_chunk_tokens: int = 0
    decode_progress: Optional[DecodeProgress] = None
    draft_kind: Optional[str] = None
    draft_rounds: Optional[int] = None
    draft_n_accepted: Optional[int] = None
    draft_n: Optional[int] = None
    sdpa_forced: Optional[int] = None  # Fork (M57)
    sdpa_auto: Optional[int] = None  # Fork (M57)
    verify_counters: Optional[dict] = None  # Fork (M58)
    apc_memory: Optional[dict] = None  # Fork (M87 s1): serial APC memory windows

    def record_chunk(self, chunk) -> Optional[float]:
        now = getattr(chunk, "emitted_at", None) or time.perf_counter()
        token_count = getattr(chunk, "token_count", None)
        if token_count is None:
            generation_tokens = getattr(chunk, "generation_tokens", None)
            token_count = (
                max(0, int(generation_tokens) - self.generated_tokens)
                if generation_tokens is not None
                else 1
            )
        emitted_tokens = max(0, int(token_count or 0))
        self.last_chunk_rate = None
        if emitted_tokens > 0:
            if not self.token_times:
                self.first_chunk_tokens = emitted_tokens
            self.generated_tokens += emitted_tokens
            if self.last_chunk_at is not None and now > self.last_chunk_at:
                self.last_chunk_rate = emitted_tokens / (now - self.last_chunk_at)
            self.last_chunk_at = now
            self.token_times.append(now)
        progress = getattr(chunk, "decode_progress", None)
        if progress is not None:
            self.decode_progress = progress
            self.generated_tokens = progress.tokens
            self.last_chunk_rate = progress.chunk_rate if emitted_tokens else None
        self.record_result(chunk)
        return self.last_chunk_rate

    @property
    def rate(self) -> Optional[float]:
        if self.decode_progress is not None:
            return self.decode_progress.rate
        if len(self.token_times) < 2:
            return None
        elapsed = self.token_times[-1] - self.token_times[0]
        measured_tokens = self.generated_tokens - self.first_chunk_tokens
        return measured_tokens / elapsed if elapsed > 0 else None

    def record_result(self, result) -> None:
        self.peak_memory = max(
            self.peak_memory, float(getattr(result, "peak_memory", 0.0) or 0.0)
        )
        prompt_tps = getattr(result, "prompt_tps", None)
        if prompt_tps is not None:
            self.prompt_tps = prompt_tps
        generation_tps = getattr(result, "generation_tps", None)
        if generation_tps is not None:
            self.generation_tps = generation_tps
        cached_tokens = getattr(result, "cached_tokens", None)
        if cached_tokens is not None:
            self.cached_tokens = max(self.cached_tokens, int(cached_tokens))
        draft_kind = getattr(result, "draft_kind", None)
        if draft_kind is not None:
            self.draft_kind = draft_kind
        draft_rounds = getattr(result, "draft_rounds", None)
        if draft_rounds is not None:
            self.draft_rounds = int(draft_rounds)
        draft_n_accepted = getattr(result, "draft_n_accepted", None)
        if draft_n_accepted is not None:
            self.draft_n_accepted = int(draft_n_accepted)
        draft_n = getattr(result, "draft_n", None)
        if draft_n is not None:
            self.draft_n = int(draft_n)
        for _name in ("sdpa_forced", "sdpa_auto"):  # Fork (M57)
            _value = getattr(result, _name, None)
            if _value is not None:
                setattr(self, _name, int(_value))
        _verify = getattr(result, "verify_counters", None)  # Fork (M58)
        if _verify is not None:
            self.verify_counters = dict(_verify)
        _apc_memory = getattr(result, "apc_memory", None)  # Fork (M87 s1)
        if _apc_memory is not None:
            self.apc_memory = _apc_memory


@dataclass
class StreamingToken:
    """A single token response during streaming generation.

    Diffusion models stream block-by-block: one StreamingToken per denoised
    block, with ``token_count`` carrying the number of tokens in the block.
    """

    text: str
    token: int
    logprobs: float
    finish_reason: Optional[str]
    peak_memory: float = 0.0
    prompt_tps: Optional[float] = None
    generation_tps: Optional[float] = None
    draft_kind: Optional[str] = None
    draft_rounds: Optional[int] = None
    draft_n_accepted: Optional[int] = None
    draft_n: Optional[int] = None
    top_logprobs: Optional[List[Tuple[int, float]]] = None
    cached_tokens: int = 0
    token_count: int = 1
    emitted_at: Optional[float] = None
    sdpa_forced: Optional[int] = None  # Fork (M57): fused_v1 request counters
    sdpa_auto: Optional[int] = None  # Fork (M57)
    verify_counters: Optional[dict] = None  # Fork (M58): joint_v1 request counters
    prompt_progress: Optional[dict] = None
    apc_memory: Optional[dict] = None  # Fork (M87 s1): serial APC memory windows


class _SerialPoolReset:
    # Fork (M87 s1): a control item the GPU worker runs between requests.
    def __init__(self):
        self.done = Event()
        self.error: Optional[BaseException] = None
        self.result: Optional[dict] = None

    def run(self, generator) -> None:
        try:
            pool = generator.__dict__.get("serial_pool")
            if pool is None:
                self.result = {"status": "declined", "reason": "no_serial_pool"}
            else:
                losses = pool.clear("reset") or []
                self.result = {"status": "cleared", "losses": list(losses)}
                _apc_serial.print_reset_line("request", self.result)
        except BaseException as error:  # reported to the waiting HTTP thread
            self.error = error
        finally:
            self.done.set()

    def fail(self, _error) -> None:
        """Never run: the waiter sees the worker end and reports its teardown."""


class _SerialMemoryReport:
    # Fork (M87 s1): one serial request's ``apc_memory`` report, published once:
    # on stderr, and in /metrics (the envelope for a completed request, the
    # terminal record for any other end).
    def __init__(self, pool, windows, request_id):
        self.pool = pool
        self.windows = windows
        self.request_id = request_id
        self.report: Optional[dict] = None

    @property
    def published(self) -> bool:
        return self.report is not None

    def finish(self, outcome: str = "done", reason: Optional[str] = None):
        if self.report is not None:
            return self.report
        self.windows.finish(outcome, reason)
        report = self.pool.request_report(self.windows)
        self.report = report
        _apc_serial.print_memory_line(self.request_id, report)
        if outcome != "done":
            _publish_terminal_apc_memory(self.request_id, outcome, reason, report)
        return report


class _Admitted:
    # Fork (M87 s2, scope 7): one request's admission under the worker's limit:
    # its windows from ``admission`` to ``retire``, its report, and its charge.
    def __init__(self, pool, request_id):
        self.windows = _apc_serial.MemoryWindows(request_id)
        self.report = _SerialMemoryReport(pool, self.windows, request_id)
        self.charge = None
        self.uid = None  # reserved, its context sent, while it waits
        self.version = None  # the ledger's version at its last attempt
        self.beat = 0.0
        # The allocator-cache limit is held before the first edge.
        pool.begin_outside(self.windows)
        self.windows.begin("admission")

    def heartbeat(self, sink) -> None:
        # A waiting stream is kept alive like a long prefill.
        now = time.monotonic()
        if sink is not None and now - self.beat >= CACHED_PATH_HEARTBEAT_INTERVAL_SECS:
            self.beat = now
            sink.put(KeepAlive())

    def retire(self, outcome="done", reason=None) -> None:
        if self.report.published:
            return
        try:
            if outcome != "refused" and self.windows.current_kind != "admission":
                self.windows.begin("retire")
            report = self.report.finish(outcome, reason)
        finally:
            self.report.pool.finish_outside(self.windows)
        if outcome == "done":  # the final chunk left before the rows were released
            _publish_terminal_apc_memory(
                self.report.request_id, outcome, reason, report
            )


class _DiffusionBlockEmitter:
    """Incrementally group diffusion results into block streaming tokens."""

    def __init__(self):
        self.block_text: List[str] = []
        self.last_token = 0
        self.emitted_tokens = 0

    def feed(self, result) -> "Generator[StreamingToken, None, None]":
        if result.is_draft:
            return
        if result.text:
            self.block_text.append(result.text)
        if result.token is not None:
            self.last_token = int(result.token)
        if not result.diffusion_block_complete and not result.finish_reason:
            return
        if result.finish_reason or self.block_text:
            token_count = max(result.generation_tokens - self.emitted_tokens, 0)
            self.emitted_tokens = result.generation_tokens
            yield StreamingToken(
                text="".join(self.block_text),
                token=self.last_token,
                logprobs=None,
                finish_reason=result.finish_reason,
                peak_memory=result.peak_memory,
                prompt_tps=result.prompt_tps,
                generation_tps=result.generation_tps,
                cached_tokens=result.cached_tokens,
                token_count=token_count,
            )
            self.block_text = []


def _diffusion_block_chunks(results) -> "Generator[StreamingToken, None, None]":
    """Group diffusion engine results into block-by-block streaming tokens.

    The diffusion engine emits a canvas's tokens right after that canvas
    finishes denoising, followed by a block-boundary marker. Each completed
    block becomes one StreamingToken; the final token carries the finish
    reason (plus any text flushed by detokenizer finalization).
    """
    emitter = _DiffusionBlockEmitter()
    for result in results:
        for chunk in emitter.feed(result):
            yield chunk
            if chunk.finish_reason:
                return


class _TokenIterator:
    # Fork: __next__ wraps upstream's body in a `while True` so KeepAlive heartbeats
    # from the daemon's prefill loop reset the queue timer without being visible to
    # the consumer (upstream has no KeepAlive). Everything else is upstream's.
    """Closeable iterator over queued tokens for one generation request.

    close() cancels unfinished requests and is safe while another thread is
    blocked in __next__ waiting for the next token.
    """

    def __init__(
        self,
        rqueue,
        uid,
        cancel_fn,
        queue_timeout,
        *,
        serial_cancel=None,
        worker_alive=None,
    ):
        self._rqueue = rqueue
        self._uid = uid
        self._cancel_fn = cancel_fn
        self._queue_timeout = queue_timeout
        self._serial_cancel = serial_cancel
        self._worker_alive = worker_alive
        self._started = serial_cancel is None
        self._ended = False
        self._closed = False
        self._lock = Lock()

    def __iter__(self):
        return self

    def __next__(self):
        if self._ended:
            raise StopIteration
        deadline = None
        while True:
            timeout = self._queue_timeout
            if self._serial_cancel is not None:
                if self._serial_cancel.is_set():
                    self._ended = True
                    raise StopIteration
                # Poll for close and worker shutdown while queued. Only a
                # dequeue heartbeat (or a token) arms the per-token deadline.
                if self._started and timeout is not None and deadline is None:
                    deadline = time.monotonic() + timeout
                timeout = (
                    0.1
                    if deadline is None
                    else min(0.1, max(0, deadline - time.monotonic()))
                )
            try:
                item = self._rqueue.get(timeout=timeout)
            except QueueEmpty as exc:
                if self._serial_cancel is not None:
                    if self._serial_cancel.is_set():
                        self._ended = True
                        raise StopIteration from None
                    if not self._worker_alive():
                        self._ended = True
                        raise RuntimeError("The generation worker stopped.") from exc
                    if deadline is None or time.monotonic() < deadline:
                        continue
                # Consumer is stalled or upstream is wedged — treat as cancel.
                self.close()
                label = (
                    "without a timeout"
                    if self._queue_timeout is None
                    else f"for {self._queue_timeout:g}s"
                )
                raise RuntimeError(
                    "Timed out waiting "
                    f"{label} for the next generated token. "
                    "Increase MLX_VLM_TOKEN_QUEUE_TIMEOUT for long "
                    "prefills, or reduce the prompt size."
                ) from exc
            # KeepAlive heartbeats from the daemon's prefill loop reset the
            # queue timer but are invisible to the consumer.
            if self._serial_cancel is not None and self._serial_cancel.is_set():
                self._ended = True
                raise StopIteration
            self._started = True
            if isinstance(item, KeepAlive):
                deadline = None
                continue
            if item is None:
                self._ended = True
                raise StopIteration
            if isinstance(item, Exception):
                self._ended = True
                raise item
            if getattr(item, "finish_reason", None):
                self._ended = True
            return item

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if not self._ended:
            self._cancel_fn(self._uid)

    def __del__(self):
        # Mirror generator semantics: implicit close on GC.
        try:
            self.close()
        except Exception:
            pass


class ResponseGenerator:
    """
    Continuous batching for concurrent requests via a single GPU thread.

    A dedicated thread owns all GPU work (BatchGenerator). FastAPI async
    handlers submit requests to a queue and read tokens back from
    per-request queues. Multiple requests are batched together for
    higher throughput — same pattern as mlx-lm's server.
    """

    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        vision_cache=None,
        kv_bits=None,
        kv_key_bits=None,
        kv_value_bits=None,
        kv_key_scheme=None,
        kv_value_scheme=None,
        kv_group_size=DEFAULT_KV_GROUP_SIZE,
        kv_quant_scheme=DEFAULT_KV_QUANT_SCHEME,
        quantized_kv_start=DEFAULT_QUANTIZED_KV_START,
        top_logprobs_k=0,
        apc_manager: Optional["_apc.APCManager"] = None,
        draft_model_path: Optional[str] = None,
        draft_kind: Optional[str] = None,
        prefill_step_size: Optional[int] = None,
        load_progress_callback=None,
        draft_block_size=_DRAFT_BLOCK_SIZE_FROM_ENV,
        draft_loader=load_local_drafter,
    ):
        self.model_path = model_path
        self.load_progress_callback = load_progress_callback
        self.adapter_path = adapter_path
        self.model = None
        self.processor = None
        self.config = None
        self.stop_tokens = set()
        self.vision_cache = vision_cache
        self.draft_model_path = draft_model_path
        self.draft_kind_override = draft_kind
        self.draft_block_size = draft_block_size
        self.draft_loader = draft_loader
        self.draft_model = None
        self.kv_bits = kv_bits
        self.kv_key_bits = kv_key_bits
        self.kv_value_bits = kv_value_bits
        self.kv_key_scheme = kv_key_scheme
        self.kv_value_scheme = kv_value_scheme
        self.kv_group_size = kv_group_size
        self.kv_quant_scheme = kv_quant_scheme
        self.quantized_kv_start = quantized_kv_start
        self.top_logprobs_k = top_logprobs_k
        self.apc_manager = apc_manager
        self.prefill_step_size = (
            get_prefill_step_size()
            if prefill_step_size is None
            else int(prefill_step_size)
        )
        self.apc_mode = None
        self.tokenizer = None
        self.requests: Queue = Queue()
        self._admission_lock = Lock()
        self._stop = False
        self._ready = Event()
        # Fork: model loading and request-loop readiness are separate states.
        self._requests_ready = False
        self._load_error: Optional[Exception] = None
        self._cancelled: set = set()
        self._cancel_lock = Lock()
        self._tokenizer_lock = Lock()
        self._gpu_drained = False
        if runtime.distributed_worker is not None:
            runtime.distributed_worker.track_generator(self)
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def ready_for_requests(self) -> bool:
        """Fork: report completed request-loop setup until stop or worker exit."""
        return self._requests_ready and not self._stop

    def _effective_prefill_step_size(self) -> int:
        prefill_step_size = getattr(self, "prefill_step_size", None)
        return (
            get_prefill_step_size()
            if prefill_step_size is None
            else int(prefill_step_size)
        )

    def reset_serial_pool(self, timeout: float = 120.0) -> dict:
        """Fork (M87 s1): clear every hot slot and warm entry on the GPU thread.

        Returns the worker's result: ``{"status": "cleared", "losses": [...]}``
        (each chat with reason ``reset``), or ``{"status": "declined",
        "reason": ...}`` when the worker did not run the reset (stopping or
        gone; its own teardown then owns the pool, see ``serial_teardown``).
        """
        pool = self.__dict__.get("serial_pool")
        if pool is None:
            return {"status": "declined", "reason": "no_serial_pool"}
        thread = getattr(self, "_thread", None)
        if thread is None or not thread.is_alive() or self._stop:
            return {"status": "declined", "reason": "worker_stopping"}
        item = _SerialPoolReset()
        self.requests.put(item)
        deadline = time.monotonic() + timeout
        while not item.done.wait(0.5):
            if not thread.is_alive():
                return {
                    "status": "declined",
                    "reason": "worker_exited",
                    "teardown": self.__dict__.get("serial_teardown"),
                }
            if time.monotonic() > deadline:
                raise TimeoutError("serial APC reset did not reach the GPU worker")
        if item.error is not None:
            raise item.error
        return item.result or {"status": "declined", "reason": "not_run"}

    def stop_and_join(self, timeout: float = 10.0):
        with self._admission_lock:
            self._stop = True
            self.requests.put(None)
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.info(
                "Generation thread still draining in-flight requests; "
                "letting it finish in the background."
            )

    def worker_exited(self) -> bool:
        """True once the generation thread has ended and can take no requests."""
        thread = getattr(self, "_thread", None)
        return thread is not None and not thread.is_alive()

    def _fail_queued_requests(self):
        # Nothing reads the queue once the worker ends; answer what is left so
        # those callers do not block until their client times out.
        error = self._load_error or RuntimeError(_WORKER_STOPPED)
        while True:
            try:
                request = self.requests.get_nowait()
            except QueueEmpty:
                return
            if request is not None:
                request.fail(error)

    def wait_until_ready(self, timeout: Optional[float] = None):
        if not self._ready.wait(timeout):
            raise RuntimeError("Timed out waiting for generation thread to load model.")
        if self._load_error is not None:
            raise self._load_error
        return self.model, self.processor, self.config

    def _cancel(self, uid):
        with self._cancel_lock:
            self._cancelled.add(uid)

    def _drain_cancellations(self) -> set:
        with self._cancel_lock:
            pending, self._cancelled = self._cancelled, set()
            return pending

    def _apply_cancellations(self, batch_gen, active, pending=None):
        for uid in self._drain_cancellations() if pending is None else pending:
            if batch_gen is None or uid not in active:
                continue
            if not batch_gen.remove(uid):
                self._cancel(uid)
                continue
            info = active.pop(uid)
            info["outcome"] = "cancelled"  # Fork (M87 s2): its charge ends cancelled
            logger.info(
                "Generation cancelled: request=%s generated_tokens=%d",
                info.get("request_id", uid),
                int(info.get("generated_tokens", 0) or 0),
            )
            try:
                info["rqueue"].put(None)
            except Exception:
                pass

    def _initialize_model(self):
        # Fork (M77): the configured drafter kind, before any drafter is loaded ("mtp" = MTP ON).
        draft_loader = getattr(self, "draft_loader", load_local_drafter)
        draft_kind = self.draft_kind_override
        draft_model_path = self.draft_model_path
        if draft_loader is load_local_drafter:
            # Fork: local direct constructors historically honor the environment.
            draft_kind = draft_kind or os.environ.get("MLX_VLM_DRAFT_KIND")
            draft_model_path = draft_model_path or os.environ.get("MLX_VLM_DRAFT_MODEL")
        configured_draft_kind = draft_kind
        sable_preference = _sable_mtp_verify_preference(configured_draft_kind)
        if sable_preference:  # Fork: report the runtime before loading weights.
            from .. import mtp_verify_scan as _mv

            _mv.log_sable_runtime_versions()
        callback = getattr(self, "load_progress_callback", None)
        model, processor, config = load_model_resources(
            self.model_path,
            self.adapter_path,
            **({"progress_callback": callback} if callback is not None else {}),
        )
        # Fork: resolve eligibility before selecting packed kernels or serial APC.
        self.kv_bits = kv_bits_for_model(model, getattr(self, "kv_bits", None))
        if callback is not None:
            callback({"stage": "initializing_generator"})

        # M34: layer-scoped expert-budget expansion, applied to the TARGET
        # model only -- read here (after load, before any drafter is loaded
        # below) so a speculative drafter, loaded as a wholly separate
        # nn.Module further down, is never touched. "" (as well as unset) is
        # off -- cli.py always writes this var so a stale ambient export can
        # never silently leak through.
        moe_expand_spec = os.environ.get("MLX_VLM_MOE_EXPAND")
        if moe_expand_spec:
            _apply_moe_expand_and_log(model, moe_expand_spec)

        tq4_mode = (
            _resolve_tq4_mode_from_env(  # Fork (M72): resolve + environment first
                kv_bits=getattr(self, "kv_bits", None),
                kv_quant_scheme=getattr(self, "kv_quant_scheme", None),
                draft_kind=configured_draft_kind,  # Fork (M77)
            )
        )
        tq4_gate = _resolve_tq4_exact_verify_below_from_env(  # Fork (M86 W4)
            tq4_mode, draft_kind=configured_draft_kind
        )
        self.attention_policy = _apply_attention_policy_from_env(model)  # Fork (M57)
        # Fork: TQ4 requires the strict verifier stamp before its own self-test.
        if tq4_mode is not None:
            sable_preference = None
        if not sable_preference:
            _mtp_tq4 = {} if tq4_mode is None else {"tq4_mode": tq4_mode}  # Fork (M72)
            self.mtp_verify_policy = _apply_mtp_verify_from_env(  # Fork (M58)
                model,
                draft_kind=configured_draft_kind,
                kv_bits=self.kv_bits,
                kv_quant_scheme=getattr(self, "kv_quant_scheme", None),
                **_mtp_tq4,
            )
        # Fork (M77): "mtp" keeps the M72 call (the omitted draft_kind means MTP ON).
        _tq4_dk = (
            {}
            if tq4_mode is None or configured_draft_kind == "mtp"
            else {"draft_kind": configured_draft_kind}
        )
        if tq4_gate is not None:  # Fork (M86 W4)
            _tq4_dk["exact_verify_below"] = tq4_gate
        self.tq4_attention = _apply_tq4_attention_from_env(  # Fork (M72)
            model, tq4_mode, **_tq4_dk
        )
        _apply_lazy_embeddings_from_env(model)  # Fork (M57)

        stop_tokens = set(
            resolve_eos_token_ids(
                getattr(config, "eos_token_id", None),
                getattr(processor, "tokenizer", processor),
            )
        )
        stop_tokens.update(getattr(processor, "additional_eos_token_ids", ()))

        # Some model configs only list <eos> but omit chat-template stop
        # tokens like <end_of_turn>. Resolve them from the tokenizer's vocab
        # so the BatchGenerator path stops cleanly at turn boundaries (the
        # stream_generate path does the same merge in generate/dispatch.py).
        _stop_tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        _chat_stop_tokens = ["<end_of_turn>", "<|endoftext|>", "<|im_end|>"]
        if hasattr(_stop_tokenizer, "convert_tokens_to_ids"):
            unk = getattr(_stop_tokenizer, "unk_token_id", None)
            for tok in _chat_stop_tokens:
                tid = _stop_tokenizer.convert_tokens_to_ids(tok)
                if tid is not None and tid != unk:
                    stop_tokens.add(tid)

        draft_model = None
        if draft_loader is load_local_drafter:
            # Fork: validate the requested drafter after the attention/TQ4 checks.
            from ..speculative.drafters import require_draft_config

            require_draft_config(draft_kind, draft_model_path)
        if draft_model_path:
            if callback is not None:
                callback({"stage": "loading_draft", "draft_model": draft_model_path})
            logger.info(
                "Loading speculative drafter (%s): %s",
                draft_kind or "auto",
                draft_model_path,
            )
        if draft_loader is not None and draft_model_path:
            draft_model, resolved_kind = draft_loader(
                model,
                draft_model_path,
                draft_kind,
                self._effective_draft_block_size(),
            )
            if draft_model is not None and draft_kind is None:
                logger.info("Auto-detected speculative draft kind: %s", resolved_kind)
            elif draft_model is not None and resolved_kind != draft_kind:
                logger.warning(
                    "Drafter requires draft kind %s; using it instead of %s.",
                    resolved_kind,
                    draft_kind,
                )
            draft_kind = resolved_kind
            if draft_model is not None:
                logger.info("Drafter ready; speculative decoding enabled.")
        elif draft_kind == "suffix":
            # Drafter-free n-gram / prompt-lookup speculation: no weights, no
            # extra memory. Construct the proposer from the same env knobs the
            # CLI sets (MLX_VLM_SUFFIX_MIN_MATCH / _DRAFT_BLOCK_SIZE / _COOLDOWN).
            from ..speculative.suffix_decoding import SuffixDecodingProposer

            min_match_env = os.environ.get("MLX_VLM_SUFFIX_MIN_MATCH")
            cooldown_env = os.environ.get("MLX_VLM_DRAFT_COOLDOWN")
            draft_model = SuffixDecodingProposer(
                min_match=int(min_match_env) if min_match_env else 2,
                max_draft=_get_draft_block_size_from_env(),
                cooldown=int(cooldown_env) if cooldown_env else None,
            )
            print(
                "Drafter-free suffix decoding enabled "
                f"(min_match={draft_model.min_match}, "
                f"max_draft={draft_model.max_draft or 'default'}, "
                f"cooldown={draft_model.cooldown or 'off'})."
            )

        if (
            sable_preference
        ):  # Fork: consult the app preference after drafter validation.
            self.mtp_verify_policy = _mv.apply_sable_preference(
                model,
                preference=sable_preference,
                draft_model=draft_model,
                draft_kind=draft_kind,
                kv_bits=self.kv_bits,
            )
        elif (
            self.mtp_verify_policy is not None
        ):  # Fork (M58): the default path imports nothing
            from .. import mtp_verify_scan as _mv

            _mv.require_loaded_mtp_drafter(
                self.mtp_verify_policy, draft_model, draft_kind
            )
        if (
            tq4_mode is not None
            and configured_draft_kind in (None, "")
            and draft_model is not None
        ):  # Fork (M77): a mode configured with no drafter must not serve with one loaded
            from .. import tq4_attention as _t4

            _t4._fail(
                f"{tq4_mode} was configured with no drafter but a {draft_kind!r} drafter "
                "was loaded; refusing"
            )
        self.model = model
        self.processor = processor
        self.config = config
        self.stop_tokens = stop_tokens
        self.draft_model = draft_model
        self.draft_kind = draft_kind
        self.tokenizer = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        # Fork: warm the thinking-delimiter encode cache while this is still
        # single-threaded. Continuous batching shares this one tokenizer across
        # every request thread, and HF's fast tokenizer raises "Already
        # borrowed" when a plain .encode() races another thread's padded encode.
        # Doing it here means no request thread ever takes the cold miss for a
        # standard delimiter. Same reason stop_tokens is resolved above rather
        # than per request.
        prewarm_special_token_encodes(self.tokenizer)

        self.apc_mode = None
        if self.apc_manager is not None:
            language_model = getattr(model, "language_model", model)
            self.apc_mode = _apc.model_apc_mode(language_model)

    def _serial_before_user_configured(self):
        # Fork: expose eligibility for an intermediate checkpoint, independent of hits.
        if os.environ.get("MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER") != "1":
            return False
        manager = self._serial_text_apc()
        # Fork (M87 s1): under the pool the capture budget, not residency, decides.
        capture = (
            _apc_serial.SERIAL_CAPTURE_BUDGET
            if isinstance(
                getattr(manager, "serial_pool", None), _apc_serial.SerialSlotPool
            )
            else getattr(manager, "_exact_cache_max", 0)
        )
        return (
            manager is not None
            and capture > 1
            and manager.checkpoint_interval_tokens > 0
        )

    @property
    def _serial_prefix_state(self):
        """Fork (M87 s1): the writable serial slot; under the pool, the MRU hot slot."""
        pool = self.__dict__.get("serial_pool")
        if pool is not None:
            state = pool.mru_state()
            if state is None:
                # No hot slot: an empty owner, as the single slot reads when cleared.
                state = self.__dict__.get("_serial_empty_state")
                if state is None:
                    state = self.__dict__["_serial_empty_state"] = (
                        _new_prompt_cache_state()
                    )
            return state
        return self.__dict__.get("_serial_prefix_state_owner")

    @_serial_prefix_state.setter
    def _serial_prefix_state(self, value):
        self.__dict__["_serial_prefix_state_owner"] = value

    def _build_serial_pool(self):
        """Fork (M87 s1): the hot / warm / cold pool for the serial text path."""
        if not self.serial_prefix_policy():
            return None
        manager = self._serial_text_apc()
        if manager is None:
            return None
        inputs = _apc_serial.read_serial_inputs()
        limit = (
            int(inputs.limit_gb * (1 << 30))
            if inputs.limit_gb is not None
            else int(manager._working_set_bytes or 0)
        )
        if limit <= 0:
            raise _apc_serial.APCSerialFeasibilityError(
                "apc_memory_limit_gb is unset and the device reports no "
                "working-set size; set --apc-memory-limit-gb"
            )
        _apc_serial.sync_streams()
        baseline = int(mx.get_active_memory())
        context = get_configured_context_limit() or 0
        capacity = max(int(get_kv_prealloc_tokens() or 0), int(context))
        # One actual floor from the resolved layout and codec (never 0).
        kv_options = {
            key: getattr(self, key, None)
            for key in (
                "kv_bits",
                "kv_group_size",
                "kv_quant_scheme",
                "quantized_kv_start",
                "kv_key_bits",
                "kv_value_bits",
                "kv_key_scheme",
                "kv_value_scheme",
            )
        }
        floor = _apc_serial.measure_floor_bytes(self.model, capacity, **kv_options)
        # Fork (M87 s2, scope 7): the floor's part on layers whose batch cache
        # keeps every row's full floor, read from the same layout (only a
        # quantized KV layout can hold one).
        pinned, layer = 0, (0, 0)
        if any(kv_options.get(k) for k in ("kv_bits", "kv_key_bits", "kv_value_bits")):
            pinned = _apc_serial.measure_pinned_floor_bytes(
                self.model, capacity, **kv_options
            )
        # Fork (M87 s3): a join or a leave copies one layer at a time wherever a
        # batch decodes plainly: no drafter, MTP (never batched) or suffix (kept
        # off the batch engine).  A speculative batch keeps stage 2's charge,
        # and so does a floor short of the context (a row could outgrow it).
        kind = getattr(self, "draft_kind", None)
        batch_draft = None if kind == "suffix" else getattr(self, "draft_model", None)
        whole = int(get_kv_prealloc_tokens() or 0) >= capacity
        plain = _effective_prefill_draft(batch_draft, kind)[0] is None
        if pinned and whole and plain:
            layer = _apc_serial.measure_layer_floor_bytes(
                self.model, capacity, **kv_options
            )
        # Scope 5 (C462): each step's workspace bound, from the model config,
        # the served prefill step and the resolved layout / attention kernels.
        step = getattr(self, "prefill_step_size", None)
        # Fork (M87 s3): how a packed layer is read outside the m72 mode.
        tile = (0, 0)
        if pinned:
            tile = _apc_serial.measure_packed_tile(self.model, capacity, **kv_options)
        workspace = _apc_serial.serial_step_workspace(
            self.model,
            capacity,
            int(step) if step else get_prefill_step_size(),
            kv_bits=getattr(self, "kv_bits", None),
            kv_key_bits=getattr(self, "kv_key_bits", None),
            kv_value_bits=getattr(self, "kv_value_bits", None),
            kv_quant_scheme=getattr(self, "kv_quant_scheme", None),
            tq4_mode=getattr(self, "tq4_attention", None),
            attention_policy=getattr(self, "attention_policy", None),
            # Fork (M87 s2): the codec's own kernel check, read where it runs.
            host_kernels=not _turboquant_metal(),
            packed_tile=tile,
        )
        if workspace is None:
            # The served path never charges a zero workspace (C462).
            missing = ", ".join(_apc_serial.missing_text_dimensions(self.model))
            raise _apc_serial.APCSerialFeasibilityError(
                "serial APC is requested but the step workspace bound cannot be "
                f"derived: the model's text config lacks {missing}"
            )
        # The MTP drafter's own cache is outside the slot and the floor (C462).
        draft_model = getattr(self, "draft_model", None)
        draft_kind = getattr(self, "draft_kind", None)
        drafter = _apc_serial.serial_drafter_cache(
            draft_model, draft_kind, workspace.prefill_step
        )
        lacking = _apc_serial.missing_drafter_dimensions(draft_model, draft_kind)
        if lacking:
            raise _apc_serial.APCSerialFeasibilityError(
                "serial APC is requested but the MTP drafter's cache bound cannot "
                f"be derived: the drafter's text config lacks {', '.join(lacking)}"
            )
        pool = _apc_serial.SerialSlotPool(
            manager,
            max_hot=inputs.max_hot,
            limit_bytes=limit,
            state_factory=_new_prompt_cache_state,
            baseline_bytes=baseline,
            floor_bytes=floor,
            workspace=workspace,
            drafter=drafter,
            pinned_floor_bytes=pinned,
        )
        # Fork (M87 s3): read by WorkerAdmission (``_layered_charge``).
        pool.layer_floor_bytes, pool.decode_kv_elements = layer
        try:
            pool.check_feasible()
        except _apc_serial.APCSerialFeasibilityError:
            manager.serial_pool = None
            raise
        print(
            f"SABLE_APC serial_pool max_hot={pool.max_hot} limit_bytes={limit} "
            f"baseline_bytes={baseline} floor_bytes={floor} "
            f"step_workspace_bytes={pool.load_workspace_bytes} "
            f"drafter_token_bytes={0 if drafter is None else drafter.token_bytes} "
            f"warm_budget_bytes={pool.warm_budget}",
            file=sys.stderr,
            flush=True,
        )
        return pool

    def _effective_draft_block_size(self):
        size = getattr(self, "draft_block_size", _DRAFT_BLOCK_SIZE_FROM_ENV)
        return (
            _get_draft_block_size_from_env()
            if size is _DRAFT_BLOCK_SIZE_FROM_ENV
            else size
        )

    def generate(
        self,
        prompt: str,
        images: Optional[List] = None,
        audio: Optional[List] = None,
        args: Optional[GenerationArguments] = None,
        videos: Optional[List] = None,
        prompt_cache_state: Optional["PromptCacheState"] = None,
        session_retention: Optional[Any] = None,
        is_asymmetric_rendering: Optional[bool] = None,  # Fork (P369 round-6 F23)
        session: Optional[InferenceSession] = None,
    ) -> Tuple[GenerationContext, "_TokenIterator"]:
        """Submit a generation request to the GPU thread.

        When ``prompt_cache_state`` is provided, the GPU thread routes the
        request through the cached-request path (``_process_cached_request``):
        prefix match against the cached token_ids, snapshot-restore + cache
        trim on rewind, prefill the suffix only, and update the cache state at
        the end of generation. Without it (default), the request flows through
        the standard continuous-batching path (BatchGenerator).
        """
        self.wait_until_ready()
        if self._stop:
            raise RuntimeError(_WORKER_STOPPED)
        args = args or GenerationArguments(max_tokens=get_server_max_tokens())
        # Fork: the per-chat cache and live inference checkpoint have different owners.
        if session is not None and prompt_cache_state is not None:
            raise ValueError("An inference checkpoint cannot use the per-chat cache.")
        if (
            session is not None
            and is_diffusion_model(self.model)
            and not callable(
                getattr(self.model.language_model, "generate_blocks", None)
            )
        ):
            raise ValueError("This diffusion model does not expose resumable blocks.")
        serial = (
            session is None
            and self.serial_prefix_policy()
            and (
                getattr(args, "serial_prefix", False) or prompt_cache_state is not None
            )
            and getattr(self, "draft_kind", None) not in ("dflash", "eagle3")
            and not is_diffusion_model(self.model)
        )
        if serial:
            # No HTTP admission owns a pointer into the worker's live slot.
            prompt_cache_state = None
        # Fork: retain path-specific structured output and drafter policy.
        _conflict = _drafter_conflict(
            getattr(self, "draft_kind", None),
            self.draft_model is not None,
            args,
            cached=serial or prompt_cache_state is not None,
        )
        if _conflict is not None:
            raise ValueError(_conflict)
        rqueue: Queue = Queue()
        request_started_at = time.perf_counter()

        # CPU preprocessing and thinking-token resolution share tokenizer state.
        # Keep both on the caller side and serialize them so the GPU worker never
        # races request threads through the mutable fast-tokenizer backend.
        # GPU work (vision encoder) stays deferred to the GPU thread.
        tokenizer_lock = getattr(self, "_tokenizer_lock", None)
        with tokenizer_lock if tokenizer_lock is not None else nullcontext():
            prepared, args.serial_prepared = args.serial_prepared, None
            if serial and prepared is not None and prepared[0] is prompt:
                raw_inputs = prepared[1]  # Fork (M87 s2): media read once
            else:
                raw_inputs = self._preprocess_request(
                    prompt, images, audio, videos, **args.preprocessing_kwargs()
                )
            args.cache_checkpoint_len = 0
            if args.cache_prefix and not (images or audio or videos):
                prefix_inputs = self._preprocess_request(args.cache_prefix)
                full_ids = raw_inputs["input_ids"].reshape(-1).tolist()
                prefix_ids = prefix_inputs["input_ids"].reshape(-1).tolist()
                for actual, expected in zip(full_ids, prefix_ids):
                    if actual != expected:
                        break
                    args.cache_checkpoint_len += 1
            # Fork (C461): the budget's delimiter scans read this render's
            # provenance (the call keeps its two-argument shape).
            scan_token = _THINKING_SCAN_PROMPT.set(prompt)
            try:
                thinking_budget_criteria = self._make_thinking_budget_criteria(
                    args, raw_inputs.get("input_ids")
                )
            finally:
                _THINKING_SCAN_PROMPT.reset(scan_token)
        prompt_tokens = _count_prompt_tokens(raw_inputs)
        _apply_generation_budget(args, prompt_tokens)

        # Evaluate lazy processor outputs (including nested crops and masks)
        # on the request thread whose MLX streams own them.
        mx.eval(raw_inputs)

        apc_semantic_hash = None
        if (
            getattr(self, "apc_mode", None) is not None
            and not self.serial_prefix_policy()
        ):
            pixel_values = raw_inputs.get("pixel_values")
            image_hash = 0
            if pixel_values is not None:
                image_hash = _apc.hash_image_payload(pixel_values=pixel_values)
            elif images is not None:
                image_hash = _apc.hash_image_payload(image_ref=images)
            apc_semantic_hash = _apc.semantic_extra_hash(
                tenant=getattr(args, "tenant_id", None),
                image_hash=image_hash,
                media={
                    "audio": raw_inputs.get("input_features"),
                    "video": raw_inputs.get("pixel_values_videos"),
                    "second_per_grid_ts": _apc.video_timing_key(raw_inputs),
                },
                model=getattr(self.model, "language_model", self.model),
                processor=self.processor,
            )

        # Fork: cached-path consumers need the original prompt string
        # (stream_generate accepts a string and re-tokenizes internally against
        # the cache's prefix). Carrying it through the queue lets the daemon
        # dispatch to either path with full context.
        request_id = getattr(args, "serial_request_id", None) or f"{id(rqueue):x}"
        if runtime.distributed_worker is not None:
            from .distributed_schedule import request_scope

            scope = request_scope.get()
            if scope is None:
                raise ValueError(
                    "Distributed generation requires a coordinator request ID"
                )
            request_id = scope.next_id()
        queued_request = QueuedGenerationRequest(
            rqueue=rqueue,
            raw_inputs=raw_inputs,
            prompt_tokens=prompt_tokens,
            args=args,
            thinking_budget_criteria=thinking_budget_criteria,
            images=images,
            videos=videos,
            audio=audio,
            apc_semantic_hash=apc_semantic_hash,
            request_id=request_id,
            queued_at=request_started_at,
            prompt_cache_state=prompt_cache_state,
            prompt=prompt,
            session_retention=session_retention,
            is_asymmetric_rendering=is_asymmetric_rendering,
            session=session,
            serial_cancel=(
                (getattr(args, "serial_cancel", None) or Event()) if serial else None
            ),
        )
        logger.info(
            "Generation queued: request=%s prompt_tokens=%d max_tokens=%d "
            "images=%d audio=%d videos=%d",
            request_id,
            prompt_tokens,
            args.max_tokens,
            len(images or []),
            len(audio or []),
            len(videos or []),
        )
        with self._admission_lock:
            if self._stop:
                raise RuntimeError(_WORKER_STOPPED)
            self.requests.put(queued_request)

        if serial:
            cancelled = queued_request.serial_cancel
            ctx = GenerationContext(
                uid=id(rqueue),
                prompt_tokens=prompt_tokens,
                backend=BACKEND_CACHED_SESSION,
            )
            return ctx, _TokenIterator(
                rqueue,
                ctx.uid,
                lambda uid: cancelled.set(),
                get_token_queue_timeout(),
                serial_cancel=cancelled,
                worker_alive=self._thread.is_alive,
            )

        # Block until the GPU thread sends back the context
        ctx = rqueue.get()
        if isinstance(ctx, Exception):
            raise ctx

        if session is not None:
            session.context = ctx
            return ctx, session.reader(timeout=get_token_queue_timeout())

        return ctx, _TokenIterator(
            rqueue, ctx.uid, self._cancel, get_token_queue_timeout()
        )

    def _cpu_preprocess(
        self, prompt, images=None, audio=None, videos=None, **preprocessing_kwargs
    ) -> dict:
        """CPU-only: tokenize text, load/resize images. Thread-safe."""
        add_special_tokens = should_add_special_tokens(
            self.model.config.model_type, self.processor
        )
        image_token_index = getattr(self.model.config, "image_token_index", None)
        return prepare_inputs(
            self.processor,
            images=images,
            audio=audio,
            videos=videos,
            prompts=prompt,
            image_token_index=image_token_index,
            add_special_tokens=add_special_tokens,
            **preprocessing_kwargs,
        )

    def _preprocess_request(
        self, prompt, images=None, audio=None, videos=None, **preprocessing_kwargs
    ) -> dict:
        if videos is None:
            return self._cpu_preprocess(prompt, images, audio, **preprocessing_kwargs)
        return self._cpu_preprocess(
            prompt, images, audio, videos, **preprocessing_kwargs
        )

    def _token_iterator(self, rqueue: Queue, uid: int):
        """Yield StreamingToken items from rqueue until the daemon signals
        end-of-stream (None sentinel), raises (Exception item), or stalls
        for ``TOKEN_QUEUE_TIMEOUT_SECS`` of total silence.

        ``KeepAlive`` heartbeats from the daemon during prefill are filtered
        out — they reset the queue timer without surfacing to the caller. If
        the iterator exits before the daemon finishes (client disconnect,
        timeout, exception), it cancels the uid so the daemon can stop
        generating and free resources.

        This is the iterator used by the cached-request path. The
        continuous-batching path uses ``_TokenIterator`` (which carries its
        own configurable timeout and close()).
        """
        # Mark ended before yielding the final token so a consumer that
        # closes immediately after seeing finish_reason isn't treated as a
        # client abort.
        ended = False
        try:
            while True:
                item = rqueue.get(timeout=TOKEN_QUEUE_TIMEOUT_SECS)
                if isinstance(item, KeepAlive):
                    continue
                if item is None:
                    ended = True
                    break
                if isinstance(item, Exception):
                    ended = True
                    raise item
                if getattr(item, "finish_reason", None):
                    ended = True
                yield item
                if ended:
                    break
        finally:
            if not ended:
                self._cancel(uid)

    # Fork: explicit operator declaration. A caller's tenant header can only
    # further restrict reuse inside this boundary.
    def serial_prefix_policy(self):
        return (
            os.environ.get("MLX_VLM_SERIAL_TEXT_APC") == "1"
            and getattr(self, "apc_manager", None) is not None
            and runtime.distributed_worker is None
        )

    def _serial_text_apc(self, request: Optional[QueuedGenerationRequest] = None):
        if not self.serial_prefix_policy():
            return None
        manager = self.apc_manager
        tenant = os.environ.get("APC_DEFAULT_TENANT")
        if (
            not tenant
            or manager.disk is not None
            or self.apc_mode != "exact"
            or (
                self.kv_bits
                and (
                    self.kv_bits != 4
                    or self.kv_quant_scheme != "turboquant"
                    or self.quantized_kv_start != 0
                    or any(
                        getattr(self, name, None) is not None
                        for name in (
                            "kv_key_bits",
                            "kv_value_bits",
                            "kv_key_scheme",
                            "kv_value_scheme",
                        )
                    )
                )
            )
        ):
            return None
        if request is not None and (
            request.args.tenant_id != tenant or request.args.serial_request_local
        ):
            return None
        if request is not None and self.__dict__.get("serial_pool") is not None:
            # Fork (M87 s2, scope 5): the pool serves media by identity; an
            # input it does not know makes the request uncached there, with
            # the reason in its memory line.
            return manager
        if request is not None and (
            request.images
            or request.audio
            or request.videos
            or any(
                request.raw_inputs.get(key) is not None
                for key in (
                    "pixel_values",
                    "pixel_values_videos",
                    "image_grid_thw",
                    "video_grid_thw",
                    "input_features",
                    "input_values",
                    "inputs_embeds",
                    "position_ids",
                    "rope_deltas",
                    "mm_token_type_ids",
                )
            )
        ):
            return None
        return manager

    @staticmethod
    def _report_serial_cancel(request_id, stage, generated_tokens):
        print(
            f"SABLE_APC request={request_id} cancellation_consumed=1 "
            f"stage={stage} emitted_tokens={generated_tokens}",
            file=sys.stderr,
            flush=True,
        )

    def _serial_zero_budget_report(self, request):
        """Fork (M87 s1): the finalized ``apc_memory`` report of a zero-budget
        serial reply (one admission window; no slot or entry is touched)."""
        pool = self.__dict__.get("serial_pool")
        serial = getattr(request, "serial_cancel", None) is not None
        # Fork (M87 s2, scope 7): a batch request under the policy reports too.
        if pool is None or (serial and self._serial_text_apc(request) is None):
            return None
        windows = _apc_serial.MemoryWindows(self._request_log_id(request))
        pool.begin_request(windows)
        try:
            windows.begin("admission")
            windows.finish("done", "zero_budget")
            report = pool.request_report(windows)
            _apc_serial.print_memory_line(windows.request_id, report)
            return report
        finally:
            pool.finish_request()

    def _process_serial_request(self, request):
        # All live-state inspection and mutation starts here on the GPU owner.
        if request.serial_cancel.is_set():
            self._report_serial_cancel(self._request_log_id(request), "queued", 0)
            request.rqueue.put(None)
            return
        request.rqueue.put(KeepAlive())
        self._log_prefill_started(request, backend=BACKEND_CACHED_SESSION)
        manager = self._serial_text_apc(request)
        if manager is None:
            print(
                f"SABLE_APC request={request.request_id} route=bypass restored_tokens=0 "
                f"prefill_tokens={request.prompt_tokens} reason=ineligible",
                file=sys.stderr,
                flush=True,
            )
        self.__dict__["_serial_memory_report"] = None
        failure = None
        try:
            self._process_cached_request(
                rqueue=request.rqueue,
                prompt=request.prompt,
                images=request.images,
                args=request.args,
                prompt_tokens=request.prompt_tokens,
                prompt_cache_state=(
                    self._serial_prefix_state if manager is not None else None
                ),
                session_retention=request.session_retention,
                is_asymmetric_rendering=request.is_asymmetric_rendering,
                apc_manager=manager,
                serial_request=request,
            )
        except BaseException as error:
            failure = error
            raise
        finally:
            # Fork (M87 s1): the request-lifetime cleanup.  The pool's
            # begin_request lowers the allocator-cache limit inside
            # _process_cached_request, before the request setup that precedes
            # its own publishing finally: a setup failure there still
            # publishes the request's report (failed + reason), then the limit
            # is restored (finish_request is a no-op when nothing was lowered).
            try:
                report = self.__dict__.pop("_serial_memory_report", None)
                if report is not None and not report.published:
                    report.finish(
                        "failed",
                        type(failure).__name__ if failure is not None else "setup",
                    )
            finally:
                pool = (
                    getattr(self, "serial_pool", None) if manager is not None else None
                )
                if pool is not None:
                    pool.finish_request()

    def _process_cached_request(
        self,
        rqueue: Queue,
        prompt: str,
        images: Optional[List],
        args: GenerationArguments,
        prompt_tokens: int,
        prompt_cache_state: Optional["PromptCacheState"],
        session_retention=None,
        is_asymmetric_rendering: Optional[bool] = None,  # Fork (P369 round-6 F23)
        apc_manager: Optional["_apc.APCManager"] = None,
        serial_request: Optional[QueuedGenerationRequest] = None,
        audio: Optional[List] = None,  # Fork (C495)
        videos: Optional[List] = None,  # Fork (C495)
    ) -> None:
        """Run one inline decoder on the GPU-owning thread.

        Legacy callers provide their own session state. APC requests can use
        the worker's sole writable slot, and eligible drafters still run
        through the existing inline generation path.
        """
        uid = id(rqueue)

        # Send back the GenerationContext so generate() can return its
        # iterator on the caller side. Mirrors the BatchGenerator path, except
        # for the backend label: this path is B=1 and serial (see the docstring
        # above), so the metrics envelope must not report it as batched.
        if serial_request is None:
            rqueue.put(
                GenerationContext(
                    uid=uid,
                    prompt_tokens=prompt_tokens,
                    backend=BACKEND_CACHED_SESSION,
                )
            )

        # Build kwargs for stream_generate. Mirrors the legacy fallback call
        # in chat_completions_endpoint, plus prompt_cache_state.
        gen_kwargs = args.to_generate_kwargs()
        gen_kwargs["prompt_cache_state"] = prompt_cache_state
        serial_pool = serial_windows = serial_report = None  # Fork (M87 s1)
        apc_memory_reported = False
        if apc_manager is not None:
            gen_kwargs["apc_manager"] = apc_manager
        if serial_request is not None:
            if args.temperature > 0 and args.seed is None:
                gen_kwargs["seed"] = secrets.randbits(32)
            gen_kwargs["_serial_apc"] = apc_manager is not None
            gen_kwargs["_serial_request_id"] = serial_request.request_id
            gen_kwargs["_serial_before_user"] = self.serial_before_user
            gen_kwargs["_serial_cancelled"] = serial_request.serial_cancel.is_set
            # Fork (M87 s2, scope 5): generated from the inputs the admission
            # counted; the media are not fetched or prepared again.
            gen_kwargs["_serial_inputs"] = serial_request.raw_inputs
            if apc_manager is not None:
                gen_kwargs["_serial_context_limit"] = get_configured_context_limit()
            if args.cache_prefix is not None:
                gen_kwargs["_serial_prefix_limit"] = args.cache_checkpoint_len
            # Fork (M87 s1): the hot / warm / cold pool owns the writable slots.
            serial_pool = (
                getattr(self, "serial_pool", None) if apc_manager is not None else None
            )
            if serial_pool is not None:
                # Fork (M87 s2): a chat that waited for running rows goes on in
                # the windows and the report it opened then.
                waited = getattr(serial_request, "admission", None)
                if waited is not None and waited.report.published:
                    waited = None  # cancelled while it waited: that is reported
                serial_windows = (
                    waited.windows
                    if waited is not None
                    else _apc_serial.MemoryWindows(serial_request.request_id)
                )
                # The pool sets its allocator-cache limit before the first edge.
                serial_pool.begin_request(serial_windows)
                serial_report = (
                    waited.report
                    if waited is not None
                    else _SerialMemoryReport(
                        serial_pool, serial_windows, serial_request.request_id
                    )
                )
                # Published by the request-lifetime cleanup if setup fails.
                self.__dict__["_serial_memory_report"] = serial_report
                if waited is None:
                    serial_windows.begin("admission")
                gen_kwargs["prompt_cache_state"] = None
                gen_kwargs["_serial_pool"] = serial_pool
                gen_kwargs["_serial_chat_id"] = args.serial_chat_id  # M87 s2
            audio, videos = serial_request.audio, serial_request.videos
        if audio:
            gen_kwargs["audio"] = audio
        if videos:
            gen_kwargs["video"] = videos
        if session_retention is not None:
            gen_kwargs["session_retention"] = session_retention  # Fork (M48)
            gen_kwargs["_session_retention_context_limit"] = (
                get_configured_context_limit()
            )
        if is_asymmetric_rendering is not None:
            gen_kwargs["is_asymmetric_rendering"] = is_asymmetric_rendering
        # L1: thread the server-configured prefill step (--prefill-step-size, e.g.
        # 512) into the cached path. Without it, generate_step falls back to
        # DEFAULT_PREFILL_STEP_SIZE (2048), 4x-ing the QK^2 prefill scratch and
        # OOMing at long context. generate_step nullifies it internally when
        # chunked prefill isn't enabled, so passing it is always safe.
        gen_kwargs.setdefault(
            "prefill_step_size",
            (
                self._effective_prefill_step_size()
                if serial_request is not None
                else get_prefill_step_size()
            ),
        )
        # Thread the KV pre-alloc floor independently of kv_bits: fp16 caches
        # (kv_bits is None, e.g. Ornith) still benefit from pre-allocating the
        # KV buffer up front to avoid incremental reallocation during decode.
        _prealloc = get_kv_prealloc_tokens()
        if _prealloc is not None:
            gen_kwargs["kv_prealloc_tokens"] = _prealloc
        # Fork (M57): per-request sdpa decision counters (None under auto).
        _attn_policy = getattr(self, "attention_policy", None)
        _attn_snapshot = _attn_policy.snapshot() if _attn_policy is not None else None
        # Fork (M58): per-request verification-scan counters (None under per_query).
        # NOTE (M58 F5): only this serial inline path reports verify_* counters; the
        # continuous-batching `_step` path reports none, like M57's sdpa_* (not fixed here).
        _verify_policy = getattr(self, "mtp_verify_policy", None)
        _verify_snapshot = (
            _verify_policy.snapshot() if _verify_policy is not None else None
        )
        if self.kv_bits is not None:
            gen_kwargs["kv_bits"] = self.kv_bits
            gen_kwargs["kv_group_size"] = self.kv_group_size
            gen_kwargs["kv_quant_scheme"] = self.kv_quant_scheme
            gen_kwargs["quantized_kv_start"] = self.quantized_kv_start
            for key in (
                "kv_key_bits",
                "kv_value_bits",
                "kv_key_scheme",
                "kv_value_scheme",
            ):
                if getattr(self, key, None) is not None:
                    gen_kwargs[key] = getattr(self, key)
        # Speculative decoding on this inline single-chat path (B==1) via
        # generate_step: suffix (drafter-free) and mtp (O40) both wire through;
        # structured output falls back to plain decode (grammar-blind drafts, no
        # grammar mask on the speculative path); eagle3/dflash use the batched
        # paths only. See _inline_draft_kwargs.
        _draft_kwargs = _inline_draft_kwargs(
            getattr(self, "draft_kind", None),
            getattr(self, "draft_model", None),
            args,
        )
        spec_snapshot = None
        if _draft_kwargs:
            gen_kwargs.update(_draft_kwargs)
            _dbs = _get_draft_block_size_from_env()
            if _dbs is not None:
                gen_kwargs["draft_block_size"] = _dbs
            # Snapshot the drafter's lifetime counters so the final chunk can
            # report this request's draft stats — the same snapshot-and-diff
            # the batched path uses (exact at B==1, which this path is). The
            # chunks themselves never carry draft_* fields, so without this
            # the response reports null counters while speculation is live.
            spec_snapshot = speculative_stats_snapshot(_draft_kwargs["draft_model"])

        # Local import to avoid a circular dependency at module load and so
        # the cached-path heartbeat tests can monkeypatch
        # ``sys.modules["mlx_vlm.generate"].stream_generate``.
        from .. import apc as cold_apc
        from ..generate import stream_generate as _stream_generate

        # Heartbeat watchdog. stream_generate yields nothing during prefill —
        # only after the first generated token. On a fresh cache (no prefix to
        # reuse) with a large prompt, that initial silence can exceed the
        # iterator's queue timeout. The BatchGenerator path solves this by
        # emitting heartbeats per prefill chunk inside _step; here we run a
        # per-request timer thread that pings rqueue while we wait. Heartbeats
        # stop as soon as the for-loop exits; the thread is daemon so a stuck
        # join never blocks process shutdown.
        heartbeat_done = Event()

        def _heartbeat_pump():
            while not heartbeat_done.wait(timeout=CACHED_PATH_HEARTBEAT_INTERVAL_SECS):
                rqueue.put(KeepAlive())

        heartbeat_thread = Thread(
            target=_heartbeat_pump, daemon=True, name=f"cached-heartbeat-{uid}"
        )
        heartbeat_thread.start()

        tel_start = time.perf_counter()
        tel_last_time = tel_start
        tel_last_at = 0
        tel_n = 0
        # C91: dispatch's chunks carry a CUMULATIVE ``generation_tokens``; its
        # finalization chunk (detokenizer flush) repeats the last count on
        # length termination and reports a real +1 on EOS/stop. Each
        # StreamingToken must carry the INCREMENT, exactly as
        # ``_DiffusionBlockEmitter`` does, or the endpoint's per-chunk sum
        # over-counts length-terminated requests by one.
        counted_tokens = 0

        def open_stream(**retry_kwargs):
            return _stream_generate(
                model=self.model,
                processor=self.processor,
                prompt=prompt,
                image=images if images else None,
                vision_cache=self.vision_cache,
                **gen_kwargs,
                **retry_kwargs,
            )

        def stream_with_cold_recovery():
            """Recheck the failed cold charge after unwinding the generation attempt."""
            retry = {}
            while True:
                stream = None
                yielded = False
                completed = False
                try:
                    try:
                        stream = open_stream(**retry)
                        for chunk in stream:
                            yielded = True
                            yield chunk
                        completed = True
                    except MemoryError as error:
                        if yielded or not isinstance(
                            error, cold_apc.APCColdCapacityError
                        ):
                            raise
                        stage, required = error.stage, error.required_bytes
                        if serial_windows is not None:
                            # Fork (M87 s1): this attempt was refused; a retry
                            # opens its own admission window.
                            serial_windows.mark("refused", f"cold_capacity:{stage}")
                            serial_windows.begin("admission")
                    finally:
                        getattr(stream, "close", lambda: None)()
                        stream = None
                except BaseException:
                    if retry:
                        mx.clear_cache()
                    raise

                if completed:
                    if retry and serial_request.serial_cancel.is_set():
                        mx.clear_cache()
                    return

                # The exception traceback can keep the failed graph and KV cache
                # live until the exception handler has exited.
                gc.collect()
                if serial_request.serial_cancel.is_set():
                    mx.clear_cache()
                    return
                if retry:
                    mx.clear_cache()
                    print(
                        f"SABLE_APC request={serial_request.request_id} "
                        f"recovery=exhausted stage={stage} required_bytes={required}",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise cold_apc.APCColdCapacityUnavailable()

                # Allocator cache bytes fund both this check and the replay.
                admitted = apc_manager.serial_headroom(required)
                print(
                    f"SABLE_APC request={serial_request.request_id} recovery=recheck "
                    f"stage={stage} required_bytes={required} admitted={int(admitted)}",
                    file=sys.stderr,
                    flush=True,
                )
                if not admitted:
                    mx.clear_cache()
                    raise cold_apc.APCColdCapacityUnavailable()
                if serial_request.serial_cancel.is_set():
                    mx.clear_cache()
                    return
                retry["_serial_cold_retry"] = (stage, required)

        def finish_apc_memory(outcome="done", reason=None):
            # Fork (M87 s1): mark the open window with the actual outcome, close
            # it and publish the finalized report once (_SerialMemoryReport).
            if serial_report is None:
                return None
            return serial_report.finish(outcome, reason)

        terminal = {"outcome": None, "reason": None}

        # Fork (P369 round-2 F5): hold the stream so every exit closes it NOW; a
        # closed (not exhausted) stream retires the session (see dispatch).
        stream = None
        try:
            stream = (
                stream_with_cold_recovery()
                if serial_request is not None and apc_manager is not None
                else open_stream()
            )
            inline = getattr(serial_request, "admission", None)  # Fork (M87 s2)
            if inline is not None and inline.charge is None:
                inline = None  # served by the pool: its windows are the pool's
            for chunk in stream:
                if inline is not None and inline.windows.current_kind == "prefill":
                    inline.windows.begin("decode")  # Fork (M87 s2): first token
                # Serial APC has a queue-safe request-owned cancellation event.
                if serial_request is not None and serial_request.serial_cancel.is_set():
                    self._report_serial_cancel(
                        serial_request.request_id, "running", counted_tokens
                    )
                    return
                with self._cancel_lock:
                    if uid in self._cancelled:
                        self._cancelled.discard(uid)
                        terminal["outcome"] = "cancelled"  # Fork (M87 s1)
                        self._report_serial_cancel(
                            f"{uid:x}", "running", counted_tokens
                        )
                        return

                # Convert GenerationResult chunks to StreamingToken format so
                # the endpoint's existing chunk loop works unchanged.
                token_id = chunk.token
                if hasattr(token_id, "item"):
                    token_id = int(token_id.item())
                token_id = int(token_id) if token_id is not None else 0

                # GenerationResult.logprobs is the full log-prob vector for the
                # next token; the BatchGenerator path passes a scalar per-token
                # logprob in StreamingToken.logprobs. Extract the chosen
                # token's log-prob to match.
                lp_scalar = 0.0
                if chunk.logprobs is not None:
                    try:
                        lp_scalar = float(chunk.logprobs[token_id].item())
                    except (IndexError, TypeError, AttributeError):
                        lp_scalar = 0.0

                # Fork: copy the measurements the chunk carries onto the token.
                # ``GenerationMetrics.record_result`` is duck-typed and reads
                # these off whatever it is handed, so a field omitted here is
                # not an error -- it silently takes StreamingToken's default,
                # and the default is indistinguishable from a real measurement:
                #   cached_tokens -> 0, reported to clients as
                #     ``usage.prompt_tokens_details.cached_tokens`` == "no prefix
                #     reused", on the one path where reuse actually happens;
                #   prompt_tps -> None, which the metrics envelope has no
                #     fallback for, so it logged ``prefill=0.0 tok/s`` for every
                #     cached request including cold ones.
                # ``generation_tps`` is dispatch's decode-only rate (its ``tic``
                # is reset after prefill), so passing it makes this path report
                # the same measurement the inline ``backend=generate`` path does.
                # ``emitted_at`` stamps production time; without it
                # ``record_chunk`` timestamps at CONSUMPTION, charging the async
                # queue hand-off to decode. Same ``time.perf_counter`` clock as
                # the endpoints' ``request_start``, so the two are comparable.
                # ``getattr`` rather than attribute access because this
                # conversion is duck-typed by design (``record_result`` reads its
                # own inputs the same way) and several tests drive it with
                # minimal chunk stand-ins; a real ``GenerationResult`` always
                # carries all four. Note this is NOT the defaulting that caused
                # the bug -- that was omitting the keyword entirely, so a present
                # value could never arrive. tests/test_cached_tokens_reporting.py
                # asserts each field's real value reaches the response body.
                # Per-request draft counters on the FINAL chunk, mirroring the
                # batched path (_step): diff the drafter's lifetime counters
                # against the pre-request snapshot. Same null-not-zero
                # semantics — a wired request that ran no rounds (e.g. the
                # ar.py processor fallback dropped it to plain decode) reports
                # None, so a tripwire reads it as NOT engaged.
                draft_rounds = draft_accepted = draft_total = None
                request_draft_kind = None
                if chunk.finish_reason is not None and spec_snapshot is not None:
                    draft_rounds, draft_accepted, draft_total = speculative_stats_since(
                        _draft_kwargs["draft_model"], spec_snapshot
                    )
                    if draft_rounds is not None:
                        request_draft_kind = _draft_kwargs["draft_kind"]

                cumulative = getattr(chunk, "generation_tokens", None)
                if cumulative is None:
                    # Stand-ins without a cumulative count: charge one token AND
                    # advance the counter, so a later chunk that does carry a
                    # cumulative count cannot re-charge it (C99 finding 2).
                    token_count = 1
                    counted_tokens += 1
                else:
                    token_count = max(int(cumulative) - counted_tokens, 0)
                    counted_tokens = max(counted_tokens, int(cumulative))

                _sdpa = (None, None)  # Fork (M57)
                if chunk.finish_reason is not None and _attn_snapshot is not None:
                    _sdpa = _attn_policy.since(_attn_snapshot)
                _verify = None  # Fork (M58)
                if chunk.finish_reason is not None and _verify_snapshot is not None:
                    _verify = _verify_policy.since(_verify_snapshot)
                _apc_memory = None  # Fork (M87 s1): the slot is parked by now
                if chunk.finish_reason is not None and not apc_memory_reported:
                    _apc_memory = finish_apc_memory()
                    apc_memory_reported = _apc_memory is not None
                rqueue.put(
                    StreamingToken(
                        sdpa_forced=_sdpa[0],  # Fork (M57)
                        sdpa_auto=_sdpa[1],  # Fork (M57)
                        verify_counters=_verify,  # Fork (M58)
                        text=chunk.text,
                        token=token_id,
                        logprobs=lp_scalar,
                        finish_reason=chunk.finish_reason,
                        peak_memory=chunk.peak_memory,
                        prompt_tps=getattr(chunk, "prompt_tps", None),
                        generation_tps=getattr(chunk, "generation_tps", None),
                        cached_tokens=getattr(chunk, "cached_tokens", 0) or 0,
                        draft_kind=request_draft_kind,
                        draft_rounds=draft_rounds,
                        draft_n_accepted=draft_accepted,
                        draft_n=draft_total,
                        token_count=token_count,
                        emitted_at=time.perf_counter(),
                        apc_memory=_apc_memory,  # Fork (M87 s1)
                    )
                )

                if STREAM_TELEMETRY_INTERVAL > 0 and chunk.finish_reason is None:
                    tel_n += token_count  # tokens, not chunks (C99 finding 4)
                    if tel_n - tel_last_at >= STREAM_TELEMETRY_INTERVAL:
                        now = time.perf_counter()
                        window_n = tel_n - tel_last_at
                        window_dt = now - tel_last_time
                        elapsed = now - tel_start
                        rolling_tps = window_n / window_dt if window_dt > 0 else 0.0
                        avg_tps = tel_n / elapsed if elapsed > 0 else 0.0
                        logger.info(
                            "Stream Telemetry | uid=%d | tokens=%d | "
                            "rolling_tps=%.2f | avg_tps=%.2f | elapsed=%.1fs | cached",
                            uid,
                            tel_n,
                            rolling_tps,
                            avg_tps,
                            elapsed,
                        )
                        tel_last_at = tel_n
                        tel_last_time = now
            if serial_request is not None and serial_request.serial_cancel.is_set():
                self._report_serial_cancel(
                    serial_request.request_id, "running", counted_tokens
                )
        except Exception as e:
            # Fork (M87 s1): the actual outcome of the request's open window.
            refused = isinstance(
                e,
                (
                    cold_apc.APCAdmissionError,
                    cold_apc.APCColdCapacityError,
                    cold_apc.APCColdCapacityUnavailable,
                ),
            )
            terminal["outcome"] = "refused" if refused else "failed"
            terminal["reason"] = type(e).__name__
            if getattr(serial_request, "admission", None) is not None:
                serial_request.admission.ended = (
                    terminal["outcome"],
                    terminal["reason"],
                )
            logger.error(
                "Error in cached-request generation (uid=%d): %s",
                uid,
                e,
                exc_info=True,
            )
            rqueue.put(e)
        finally:
            try:
                getattr(stream, "close", lambda: None)()  # Fork (P369 round-2 F5)
                if not apc_memory_reported:
                    # Fork (M87 s1): cancelled, failed or refused requests.
                    outcome = terminal["outcome"]
                    if outcome is None:
                        cancelled = (
                            serial_request is not None
                            and serial_request.serial_cancel.is_set()
                        )
                        outcome = "cancelled" if cancelled else "done"
                    finish_apc_memory(outcome, terminal["reason"])
            finally:
                if serial_pool is not None:
                    serial_pool.finish_request()
                # Stop heartbeats before delivering the terminal sentinel.
                heartbeat_done.set()
                heartbeat_thread.join(timeout=1.0)
                rqueue.put(None)

    # -- internals --

    @staticmethod
    def _request_log_id(request: QueuedGenerationRequest) -> str:
        if request.request_id is None:
            request.request_id = f"{id(request.rqueue):x}"
        return request.request_id

    def _log_prefill_started(
        self, request: QueuedGenerationRequest, *, backend: str
    ) -> dict:
        request_id = self._request_log_id(request)
        now = time.perf_counter()
        logger.info(
            "Prefill started: request=%s backend=%s prompt_tokens=%d "
            "images=%d audio=%d videos=%d",
            request_id,
            backend,
            request.prompt_tokens,
            len(request.images or []),
            len(request.audio or []),
            len(request.videos or []),
        )
        return {
            "request_id": request_id,
            "queued_at": request.queued_at,
            "prefill_started_at": now,
            "prefill_processed": -1,
            "emit_prompt_progress": request.args.emit_prompt_progress,
            "prompt_tokens": request.prompt_tokens,
            "generated_tokens": 0,
            "decode_started_at": None,
            "last_token_at": None,
        }

    @staticmethod
    def _emit_prompt_progress(info, status, processed, total):
        queue = info.get("rqueue")
        if queue is not None and info.get("emit_prompt_progress", False):
            queue.put(
                StreamingToken(
                    text="",
                    token=0,
                    logprobs=0,
                    finish_reason=None,
                    token_count=0,
                    prompt_progress={
                        "status": status,
                        "processed_tokens": int(processed),
                        "total_tokens": int(total),
                    },
                )
            )

    def _log_prefill_progress(self, batch_gen, active: dict) -> None:
        """Report each chunked-prefill step without changing generation output."""
        prompt_batch = getattr(batch_gen, "_prompt_batch", None)
        if prompt_batch is None:
            return
        processed_columns = int(
            getattr(prompt_batch, "_processed_prompt_columns", 0) or 0
        )
        remaining = getattr(prompt_batch, "_inputs_embeds", None)
        remaining_columns = (
            int(remaining.shape[1]) if getattr(remaining, "ndim", 0) >= 2 else 0
        )
        total_columns = processed_columns + remaining_columns
        uids = list(getattr(prompt_batch, "uids", []))
        suffix_lengths = list(getattr(prompt_batch, "_suffix_lens", []))
        cached_tokens = list(getattr(prompt_batch, "_cached_tokens_per_row", []))
        left_padding = list(getattr(prompt_batch, "_left_padding_per_row", []))
        right_padding = getattr(prompt_batch, "_right_pad_per_row", None)

        for index, uid in enumerate(uids):
            info = active.get(uid)
            if info is None:
                continue
            suffix_len = (
                int(suffix_lengths[index])
                if index < len(suffix_lengths)
                else total_columns
            )
            cached = int(cached_tokens[index]) if index < len(cached_tokens) else 0
            if right_padding is not None:
                suffix_processed = min(suffix_len, processed_columns)
            else:
                pad = int(left_padding[index]) if index < len(left_padding) else 0
                suffix_processed = min(suffix_len, max(0, processed_columns - pad))
            processed = cached + suffix_processed
            total = cached + suffix_len
            if processed <= int(info.get("prefill_processed", -1)):
                continue
            info["prefill_processed"] = processed
            self._emit_prompt_progress(info, "in_progress", processed, total)
            percent = 100.0 * processed / total if total > 0 else 100.0
            logger.info(
                "Prefill progress: request=%s tokens=%d/%d (%.1f%%)",
                info.get("request_id", uid),
                processed,
                total,
                percent,
            )

    @staticmethod
    def _log_prefill_completed(uid, info: dict, prompt_response) -> None:
        prompt_tokens = int(getattr(prompt_response, "prompt_tokens", 0) or 0)
        cached_tokens = int(getattr(prompt_response, "cached_tokens", 0) or 0)
        prompt_tps = float(getattr(prompt_response, "prompt_tps", 0.0) or 0.0)
        prompt_time = float(getattr(prompt_response, "prompt_time", 0.0) or 0.0)
        if prompt_time <= 0 and prompt_tps > 0:
            prompt_time = prompt_tokens / prompt_tps
        info["prefill_processed"] = prompt_tokens
        ResponseGenerator._emit_prompt_progress(
            info, "completed", prompt_tokens, prompt_tokens
        )
        logger.info(
            "Prefill completed: request=%s prompt_tokens=%d cached_tokens=%d "
            "elapsed=%.3fs rate=%.1f tok/s",
            info.get("request_id", uid),
            prompt_tokens,
            cached_tokens,
            prompt_time,
            prompt_tps,
        )

    @staticmethod
    def _log_decode_progress(
        uid,
        info: dict,
        *,
        token: int,
        text: str,
        finish_reason: Optional[str],
        token_count: int = 1,
    ) -> float:
        emitted_at = time.perf_counter()
        session = info.get("rqueue")
        now = (
            session.generation_time
            if isinstance(session, InferenceSession)
            else emitted_at
        )
        previous_tokens = int(info.get("generated_tokens", 0) or 0)
        emitted_tokens = max(0, int(token_count or 0))
        generated_tokens = previous_tokens + emitted_tokens
        info["generated_tokens"] = generated_tokens
        request_id = info.get("request_id", uid)

        previous_token_at = info.get("last_token_at")
        token_rate = None
        if emitted_tokens > 0:
            if previous_token_at is not None and now > previous_token_at:
                token_rate = emitted_tokens / (now - previous_token_at)
            info["last_token_at"] = now
        progress_rate_text = "n/a" if token_rate is None else f"{token_rate:.1f} tok/s"

        decode_started_at = info.get("decode_started_at")
        if decode_started_at is None:
            decode_started_at = now
            info["decode_started_at"] = now
            queued_at = float(info.get("queued_at", now) or now)
            logger.info(
                "Decode started: request=%s time_to_first_token=%.3fs",
                request_id,
                max(0.0, emitted_at - queued_at),
            )

        elapsed = max(0.0, now - decode_started_at)
        first_chunk_tokens = int(info.get("decode_first_chunk_tokens", 0) or 0)
        if first_chunk_tokens == 0:
            first_chunk_tokens = emitted_tokens
            info["decode_first_chunk_tokens"] = emitted_tokens
        measured_tokens = max(0, generated_tokens - first_chunk_tokens)
        rate = measured_tokens / elapsed if elapsed > 0 else 0.0
        interval = get_log_progress_interval()
        crossed_interval = interval > 0 and (
            generated_tokens // interval > previous_tokens // interval
        )
        debug_enabled = logger.isEnabledFor(logging.DEBUG)
        if debug_enabled:
            logger.debug(
                "Decode progress: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%s token_number=%d token_id=%s text=%r",
                request_id,
                generated_tokens,
                elapsed,
                progress_rate_text,
                generated_tokens,
                token,
                text,
            )

        if finish_reason is not None:
            logger.info(
                "Decode completed: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%.1f tok/s finish_reason=%s",
                request_id,
                generated_tokens,
                elapsed,
                rate,
                finish_reason,
            )
        elif crossed_interval and not debug_enabled:
            logger.info(
                "Decode progress: request=%s generated_tokens=%d elapsed=%.3fs "
                "rate=%s",
                request_id,
                generated_tokens,
                elapsed,
                progress_rate_text,
            )
        return emitted_at

    def _make_sampler(self, args: GenerationArguments) -> Optional[Callable]:
        if args.temperature == 0:
            return None
        # Fork: one sampler for every filter, so that a request's seed always counts and
        # every rank of a distributed worker draws from the same row/position keys.
        return _PositionedTargetSampler(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            seed=args.seed,
            top_n_sigma=args.top_n_sigma,
            p_less=args.p_less,
            typical_p=args.typical_p,
        )

    def _make_logits_processors(
        self, args: GenerationArguments, input_ids: Optional[mx.array] = None
    ) -> List[Callable[[mx.array, mx.array], mx.array]]:
        processors = make_logits_processors(
            args.logit_bias,
            args.repetition_penalty,
            args.repetition_context_size,
            args.presence_penalty,
            args.presence_context_size,
            args.frequency_penalty,
            args.frequency_context_size,
        )
        if args.logits_processors is not None:
            request_processors = args.logits_processors
            already_closed = (
                input_ids is not None
                and self._prompt_thinking_already_closed(args, input_ids)
            )
            if args.enable_thinking and not already_closed:
                request_processors = self._wrap_processors_until_thinking_done(
                    args, request_processors
                )
            processors.extend(request_processors)
        return processors

    def _thinking_token_ids(self, args: GenerationArguments) -> Tuple[int, int]:
        tokenizer = self.tokenizer
        thinking_start_token = args.thinking_start_token or DEFAULT_THINKING_START_TOKEN
        thinking_end_token = args.thinking_end_token or DEFAULT_THINKING_END_TOKEN
        thinking_start_token_id = cached_special_token_encode(
            tokenizer, thinking_start_token
        )[-1]
        thinking_end_token_id = cached_special_token_encode(
            tokenizer, thinking_end_token
        )[-1]
        return thinking_start_token_id, thinking_end_token_id

    def _prompt_has_open_thinking(
        self, args: GenerationArguments, input_ids: mx.array, prompt=None
    ) -> bool:
        # Fork (C461): with the render's provenance (``prompt``, or the one
        # ``generate`` is preprocessing) the template's markers decide; the
        # decoded ids cannot tell a quoted opener from a real one.
        if not args.enable_thinking:
            return False
        prompt = _THINKING_SCAN_PROMPT.get() if prompt is None else prompt
        if has_provenance(prompt):
            text = trusted_view(prompt)
            if prompt_is_inside_thinking(text):
                return True
            start, end = args.thinking_start_token, args.thinking_end_token
            if start:
                last_start = text.rfind(start)
                last_end = text.rfind(end) if end else -1
                return last_start >= 0 and last_end < last_start
            return False
        # Detect an open thinking block across ALL registered formats, not
        # just the hardcoded <think>. Gemma 4 opens with <|think|> (system
        # block) and unsloth-Qwen with a tail <think>; the prior token-scan
        # looked only for <think>, so for Gemma it never registered as
        # thinking and the budget criteria silently no-op'd. Decode the
        # prompt and reuse the registry detector the streaming splitter
        # uses, so the two can't drift (see prompt_utils.ThinkingFormat).
        tokens = input_ids.flatten().tolist()
        text: Optional[str] = None
        try:
            text = self.tokenizer.decode(tokens)
        except Exception:
            text = None

        if text is not None:
            if prompt_is_inside_thinking(text):
                return True
            # Preserve the explicit per-request token override path (rare; not
            # in the registry) — honor a custom opener/closer pair if supplied.
            start = args.thinking_start_token
            end = args.thinking_end_token
            if start:
                last_start = text.rfind(start)
                last_end = text.rfind(end) if end else -1
                if last_start >= 0 and last_end < last_start:
                    return True
            return False

        # Decode unavailable or failed. Fall back to upstream's token-id scan
        # rather than reporting "not thinking": returning False here silently
        # disables the structured-processor delay and the thinking-budget
        # criteria, which is a wrong answer rather than a missing one.
        return self._prompt_has_open_thinking_by_token_ids(args, tokens)

    def _prompt_has_open_thinking_by_token_ids(
        self, args: GenerationArguments, tokens: List[int]
    ) -> bool:
        """Upstream's id-scan detector: last opener id occurs after last closer."""
        try:
            start_id, end_id = self._thinking_token_ids(args)
        except Exception:
            return False
        try:
            last_start = len(tokens) - 1 - tokens[::-1].index(start_id)
        except ValueError:
            return False
        try:
            last_end = len(tokens) - 1 - tokens[::-1].index(end_id)
        except ValueError:
            last_end = -1
        return last_start > last_end

    def _prompt_thinking_already_closed(
        self, args: GenerationArguments, input_ids: mx.array
    ) -> bool:
        if not args.enable_thinking:
            return False
        thinking_start_token_id, thinking_end_token_id = self._thinking_token_ids(args)
        tokens = input_ids.flatten().tolist()
        try:
            last_start = len(tokens) - 1 - tokens[::-1].index(thinking_start_token_id)
        except ValueError:
            return False
        try:
            last_end = len(tokens) - 1 - tokens[::-1].index(thinking_end_token_id)
        except ValueError:
            return False
        return last_end > last_start

    def _wrap_processors_until_thinking_done(
        self,
        args: GenerationArguments,
        processors: List[Callable[[mx.array, mx.array], mx.array]],
    ) -> List[Callable[[mx.array, mx.array], mx.array]]:
        thinking_start_token = args.thinking_start_token or DEFAULT_THINKING_START_TOKEN
        thinking_end_token = args.thinking_end_token or DEFAULT_THINKING_END_TOKEN
        return [
            ThinkingAwareLogitsProcessor(
                processor=processor,
                tokenizer=self.tokenizer,
                thinking_start_token=thinking_start_token,
                thinking_end_token=thinking_end_token,
                enable_thinking=True,
            )
            for processor in processors
        ]

    def _make_thinking_budget_criteria(
        self, args: GenerationArguments, input_ids: mx.array, prompt=None
    ) -> Optional[ThinkingBudgetCriteria]:
        if args.thinking_budget is None:
            return None
        tokenizer = self.tokenizer
        thinking_start_token = args.thinking_start_token or DEFAULT_THINKING_START_TOKEN
        thinking_end_token = args.thinking_end_token or DEFAULT_THINKING_END_TOKEN
        prompt = _THINKING_SCAN_PROMPT.get() if prompt is None else prompt
        prompt_preopens_thinking = self._prompt_has_open_thinking(
            args, input_ids, prompt=prompt
        )
        # Fork: feed the criteria the model's real delimiters via the registry,
        # preferring a single-token closer so the forced close sequence is
        # exact. The hardcoded <think>/</think> are not real tokens for
        # families like Gemma 4 (opener <|think|>, closer <channel|>); see
        # prompt_utils.THINKING_FORMATS. Mirrors the dispatch.py path.
        # Fork (C461): detected on the template's bytes when provenance exists.
        fmt = detect_thinking_format(
            trusted_view(prompt)
            if has_provenance(prompt)
            else tokenizer.decode(input_ids.flatten().tolist())
        )
        if fmt is not None:
            thinking_start_token = fmt.openers[0]
            thinking_end_token = fmt.closers[0]
            for _closer in fmt.closers:
                if len(cached_special_token_encode(tokenizer, _closer)) == 1:
                    thinking_end_token = _closer
                    break
        return ThinkingBudgetCriteria(
            tokenizer=tokenizer,
            thinking_budget=args.thinking_budget,
            thinking_end_token=thinking_end_token,
            thinking_start_token=thinking_start_token,
            enable_thinking=args.enable_thinking,
            prompt_preopens_thinking=prompt_preopens_thinking,
        )

    def _gpu_embed(
        self,
        raw_inputs: dict,
        images=None,
        apc_semantic_hash: Optional[int] = None,
    ) -> Tuple[mx.array, dict]:
        """GPU-only: run vision encoder if needed. Must run on GPU thread."""
        input_ids = raw_inputs.get("input_ids")
        pixel_values = raw_inputs.get("pixel_values")
        mask = raw_inputs.get("attention_mask")
        data_kwargs = {
            k: v
            for k, v in raw_inputs.items()
            if k not in ["input_ids", "pixel_values", "attention_mask"]
        }
        # Pass vision cache for image feature caching
        if (
            pixel_values is not None
            and self.vision_cache is not None
            and images is not None
        ):
            data_kwargs["vision_cache"] = self.vision_cache
            data_kwargs["_image_key"] = processed_image_key(pixel_values, **data_kwargs)

        # Always call get_input_embeddings — BatchGenerator requires inputs_embeds
        embed = self.model.get_input_embeddings(
            input_ids, pixel_values, mask=mask, **data_kwargs
        )
        # Remove cache kwargs before passing to BatchGenerator
        data_kwargs.pop("vision_cache", None)
        data_kwargs.pop("_image_key", None)
        gen_kwargs = {
            **data_kwargs,
            **{k: v for k, v in embed.to_dict().items() if v is not None},
        }
        if apc_semantic_hash is not None:
            gen_kwargs["_apc_semantic_hash"] = apc_semantic_hash
        return input_ids, gen_kwargs

    def _collect_pending_requests(
        self,
        *,
        active: bool,
        capacity: Optional[int] = None,
        idle_timeout: float = 0.1,
        coalesce_s: float = 0.0,
    ):
        """Collect the first queued request, then drain immediately available peers.

        When ``capacity`` is set, admit at most ``capacity`` new requests and leave
        the rest queued (backpressure), so the running batch never exceeds
        ``--max-num-seqs`` concurrent sequences.
        """
        pending = []
        should_stop = False

        def append_item(item):
            nonlocal should_stop
            if item is None:
                if self._stop and not pending:
                    should_stop = True
                return
            pending.append(item)

        def _has_room():
            return capacity is None or len(pending) < capacity

        try:
            if active:
                if _has_room():
                    append_item(self.requests.get_nowait())
            else:
                append_item(self.requests.get(timeout=idle_timeout))
        except QueueEmpty:
            pass

        if pending and coalesce_s > 0:
            time.sleep(coalesce_s)

        while not should_stop and _has_room():
            try:
                append_item(self.requests.get_nowait())
            except QueueEmpty:
                break

        return pending, should_stop

    def _run(self):
        try:
            self._run_impl()
        finally:
            self._requests_ready = False  # Fork: fail readiness before cleanup.
            with self._admission_lock:
                self._stop = True
            self._fail_queued_requests()
            # Never release a loader's CPU producers/arrays while Metal may
            # still be waiting on them, including the cancelled-init path.
            if runtime.distributed_worker is not None:
                self._synchronize_streams()
            wire_context = getattr(self, "_wire_context", None)
            if wire_context is not None:
                wire_context.__exit__(None, None, None)
            manager = getattr(self, "apc_manager", None)
            try:
                # Fork: retire the APC disk writer after the final request/store.
                if manager is not None:
                    manager.close()
            except Exception:
                logger.exception("Error closing APC after generation worker shutdown")
            finally:
                # The worker can finish after an unload timeout. Release its
                # model owners before clearing Metal's allocator cache.
                self.model = self.processor = self.tokenizer = self.draft_model = None
                pool = self.__dict__.pop("serial_pool", None)  # Fork (M87 s1)
                self.__dict__.pop("worker_admission", None)  # Fork (M87 s2)
                if pool is not None:
                    pool.admission = None
                    pool.outside.clear()
                    pool.release_cache_limit()
                    # The worker owns serial-pool teardown (unload, model swap):
                    # every slot and entry, on this thread, each loss recorded
                    # ``reset`` and published.
                    try:
                        losses = pool.clear("reset") or []
                        teardown = {"status": "cleared", "losses": list(losses)}
                    except Exception as error:
                        logger.exception("Error clearing the serial APC slot pool")
                        teardown = {"status": "failed", "reason": type(error).__name__}
                    self.__dict__["serial_teardown"] = teardown
                    _apc_serial.print_reset_line("teardown", teardown)
                    pool.manager.serial_pool = None
                del pool
                self._serial_prefix_state = None
                self.apc_manager = None
                del manager
                clear_mlx_streams()
                mx.clear_cache()
                self._gpu_drained = True
                if runtime.distributed_worker is not None:
                    runtime.distributed_worker.generator_drained(self)

    # -- Fork (M87 s2, scope 7): the limit covers every request of the worker --
    def _admit_outside_pool(self, request, key, cancelled) -> str:
        """Charge work outside the pool before its first model work.

        ``admit``: room was made in scope 4's order and the charge holds until
        its row ends.  ``wait``: running rows hold the room; it stays first in
        line, its stream kept alive (a batch request gets its context, so it
        can be cancelled).  ``end``: refused with stage 1's capacity error,
        cancelled, or the worker stops; the request is answered.
        """
        admission = self.worker_admission
        held = getattr(request, "admission", None)
        if held is None:
            held = request.admission = _Admitted(
                admission.pool, self._request_log_id(request)
            )
        session = getattr(request, "session", None)
        if held.uid is not None and held.uid in cancelled:
            held.retire("cancelled", "waiting")
            _notify_queues((request.rqueue,), None)  # goes at once
            return "end"
        if self._stop and held.version is not None:
            request.fail(RuntimeError(_WORKER_STOPPED))
            held.retire("failed", "stopped")
            return "end"
        if held.version == admission.version:  # nothing has ended since
            held.heartbeat(None if session is not None else request.rqueue)
            return "wait"
        charge = admission.charge_for(
            prompt_tokens=request.prompt_tokens,
            max_tokens=request.args.max_tokens,
            inputs=request.raw_inputs,
            key=key,
        )
        charge.owner = held
        decision = admission.decide(charge, held.windows)
        held.version = admission.version
        if decision == "admit":
            held.charge = charge
            held.windows.begin("prefill")
            return "admit"
        if decision == "refuse":
            held.windows.mark("refused", "capacity")
            held.retire("refused", "capacity")
            request.fail(_apc.APCColdCapacityUnavailable())
            return "end"
        if held.uid is None and key is not None:
            held.uid = getattr(self, "_next_request_uid", 0)
            self._next_request_uid = held.uid + 1
            request.rqueue.put(
                GenerationContext(
                    uid=held.uid,
                    prompt_tokens=request.prompt_tokens,
                    backend=BACKEND_CONTINUOUS_BATCHING,
                )
            )
        held.heartbeat(None if session is not None else request.rqueue)
        return "wait"

    def _serial_turn(self, request, cancelled) -> str:
        """``run``, ``wait`` or ``end`` for a request on the serial route.

        A chat the pool cannot take is charged like a batch row and runs
        inline.  One the pool serves waits while running rows hold what it may
        need (a cold floor, a chunk at the full capacity, its towers) and their
        end would make it; it is never refused here.
        """
        admission = self.__dict__.get("worker_admission")
        held = getattr(request, "admission", None)
        if admission is None or request.serial_cancel.is_set():
            if held is not None:
                held.retire("cancelled", "queued")
            return "run"
        if self._serial_text_apc(request) is None:
            step = self._admit_outside_pool(request, None, cancelled)
            return "run" if step == "admit" else step
        if held is not None and self._stop:
            request.fail(RuntimeError(_WORKER_STOPPED))
            held.retire("failed", "stopped")
            return "end"
        if held is not None and held.version == admission.version:
            held.heartbeat(request.rqueue)
            return "wait"
        pool = admission.pool
        worst = pool.floor_bytes + pool.load_workspace_bytes
        worst += _apc_admission.media_bytes(self.model, request.raw_inputs)
        if admission.serial_may_start(worst):
            return "run"
        if held is None:
            held = request.admission = _Admitted(pool, self._request_log_id(request))
        held.version = admission.version
        held.heartbeat(request.rqueue)
        return "wait"

    def _end_inline(self, request) -> None:
        """Release an inline request's charge once it has run to its end."""
        held = getattr(request, "admission", None)
        admission = self.__dict__.get("worker_admission")
        if admission is None or held is None or held.charge is None:
            return
        if held.charge.key is None:
            admission.release(held.charge)
            cancel = getattr(request, "serial_cancel", None)
            ended = (
                ("cancelled", None) if cancel and cancel.is_set() else ("done", None)
            )
            held.retire(*getattr(held, "ended", ended))

    def _settle_admission(self, suspended) -> None:
        """Release the charges of rows that left their batch; open each running
        row's decode window; a paused row waits for its resume, admitted like
        new work; a paused row disposed of ends."""
        admission = self.__dict__.get("worker_admission")
        if admission is None:
            return
        for charge in admission.settle():
            held, info = charge.owner, charge.info or {}
            session = info.get("rqueue")
            if isinstance(session, InferenceSession) and session in suspended:
                admission.paused[session] = held
                held.windows.begin("admission")
            elif held is not None:
                held.retire(info.get("outcome", "failed"), info.get("reason"))
        for charge in admission.charges:
            held = charge.owner
            started = (charge.info or {}).get("decode_started_at") is not None
            if started:  # Fork (M87 s3): the prompt part is given back
                admission.first_token(charge)
            if held is not None and started and held.windows.current_kind == "prefill":
                held.windows.begin("decode")
        for session, held in list(admission.paused.items()):
            if session not in suspended:
                del admission.paused[session]
                if held.charge not in admission.charges:
                    held.retire("failed", "disposed")

    def _new_batch(self, args):
        engine = BatchGenerator(
            self.model.language_model,
            self.processor,
            stop_tokens=self.stop_tokens,
            sampler=self._make_sampler(args),
            kv_bits=self.kv_bits,
            kv_key_bits=getattr(self, "kv_key_bits", None),
            kv_value_bits=getattr(self, "kv_value_bits", None),
            kv_key_scheme=getattr(self, "kv_key_scheme", None),
            kv_value_scheme=getattr(self, "kv_value_scheme", None),
            kv_group_size=self.kv_group_size,
            kv_quant_scheme=self.kv_quant_scheme,
            quantized_kv_start=self.quantized_kv_start,
            kv_prealloc_tokens=get_kv_prealloc_tokens(),  # Fork: full-cap KV floor
            compute_logprobs=bool(args.logprobs),
            top_logprobs_k=self.top_logprobs_k if args.logprobs else 0,
            stream=_get_generation_stream(),  # Fork: worker stream
            manage_wired_limit=False,
            apc_manager=None if self.serial_prefix_policy() else self.apc_manager,
            # Fork: suffix stays on the inline single-sequence path.
            draft_model=None if self.draft_kind == "suffix" else self.draft_model,
            draft_kind=None if self.draft_kind == "suffix" else self.draft_kind,
            draft_block_size=self._effective_draft_block_size(),
            greedy_sampling=args.temperature == 0,
            prefill_step_size=self._effective_prefill_step_size(),
        )
        # Fork: unrelated requests share this engine. Distributed ranks fail together.
        engine.isolate_row_errors = runtime.distributed_worker is None
        return engine

    def _start_batch_request(self, request, batch_gen, active, *, log_state=None):
        rqueue = request.rqueue
        raw_inputs = request.raw_inputs
        prompt_tokens = request.prompt_tokens
        args = request.args
        images = request.images
        if log_state is None:
            log_state = self._log_prefill_started(
                request, backend=BACKEND_CONTINUOUS_BATCHING
            )
        if batch_gen is None:
            batch_gen = self._new_batch(args)

        # Vision encoder runs on the GPU thread; text tokenization
        # already happened on the caller thread.
        coordinator = getattr(batch_gen, "apc", None)
        if coordinator is not None:
            coordinator.prepare_prefill(
                prompt_tokens,
                prefill_step_size=self._effective_prefill_step_size(),
            )
        input_ids, gen_kwargs = self._gpu_embed(
            raw_inputs,
            images,
            apc_semantic_hash=request.apc_semantic_hash,
        )
        has_embeds = bool(gen_kwargs.get("inputs_embeds") is not None)
        if args.cache_checkpoint_len:
            gen_kwargs["_apc_checkpoint_len"] = args.cache_checkpoint_len
        # Preserve tenant isolation for manually queued requests
        # that predate server-side semantic hash computation.
        if request.apc_semantic_hash is None and getattr(args, "tenant_id", None):
            gen_kwargs["_apc_tenant"] = args.tenant_id

        # Drain pending text-only prompts before inserting an
        # embed-bearing request — multi-row PromptProcessingBatch
        # admission expects all rows to carry inputs_embeds (the
        # mixed APC path concatenates them per-row).
        if has_embeds and any(
            not (s[3] and s[3].get("inputs_embeds") is not None)
            for s in batch_gen.unprocessed_prompts
        ):
            try:
                self._flush(batch_gen, active)
            except Exception as error:
                error.shared_batch = True  # Fork (C485): not only this request's.
                raise

        try:
            thinking_budget_criteria = request.thinking_budget_criteria
            # Cancellation IDs must be unique across compatible batch groups.
            batch_gen.uid_count = getattr(self, "_next_request_uid", 0)
            admitted = getattr(
                request, "admission", None
            )  # Fork (M87 s2): reserved uid
            if admitted is not None and admitted.uid is not None:
                batch_gen.uid_count = admitted.uid
            session = getattr(request, "session", None)
            (uid,) = batch_gen.insert(
                [input_ids.squeeze(0).tolist()],
                max_tokens=args.max_tokens,
                prompt_kwargs=[gen_kwargs],
                logits_processors=[self._make_logits_processors(args, input_ids)],
                thinking_budget_criteria=[thinking_budget_criteria],
                # Fork: retain the request's own seed when using the ordinary sampler.
                seeds=[DEFAULT_SEED if args.seed is None else int(args.seed)],
                **({"resumable": True} if session is not None else {}),
            )
            # Fork (C485): known to the request loop from here on, so that no later
            # failure can leave a row that nobody removes.
            info = active[uid] = {"rqueue": session or rqueue, **log_state}
            self._next_request_uid = max(
                getattr(self, "_next_request_uid", 0), batch_gen.uid_count
            )
            if admitted is not None and admitted.charge is not None:
                admitted.charge.bind(uid, info)  # Fork (M87 s2): held while it runs
        except Exception as e:
            scheduler = getattr(self, "distributed_schedule", None)
            if scheduler is not None:
                scheduler.fail(e)
            request.fail(e)
            return batch_gen

        if admitted is None or admitted.uid is None:  # Fork (M87 s2): else sent
            rqueue.put(
                GenerationContext(
                    uid=uid,
                    prompt_tokens=prompt_tokens,
                    backend=BACKEND_CONTINUOUS_BATCHING,
                )
            )
        info |= {
            "streamer": _ServerTokenStreamer(
                self.tokenizer,
                make_streaming_detokenizer(self.processor),
            ),
            "gen_kwargs": gen_kwargs if has_embeds else None,
            "prompt_tps": None,
            "cached_tokens": 0,
            "spec_snapshot": (
                speculative_stats_snapshot(self.draft_model)
                if self.draft_model is not None
                else None
            ),
        }
        self._emit_prompt_progress(info, "started", 0, prompt_tokens)
        return batch_gen

    @staticmethod
    def _ordinary_key(request):
        """Group ordinary requests by the settings their batch applies to every row.

        Fork (C485): the seed is not one of them, because each row keeps its own.
        The prefix keeps them apart from continuations, which can leave a batch.
        """
        args = request.args
        return (
            "ordinary",
            *(getattr(args, name) for name in _BATCH_SETTINGS if name != "seed"),
        )

    def _join_group(self, groups, key, request, log_state):
        """Start ``request`` in the batch for ``key``; its failure is its own."""
        # Fork (C485): the groups own a new engine before anything else can fail.
        engine, active = groups.get(key, (None, {}))
        if engine is None:
            engine = self._new_batch(request.args)
        groups[key] = (engine, active)
        try:
            self._start_batch_request(request, engine, active, log_state=log_state)
        except Exception as error:
            if getattr(error, "shared_batch", False):
                self._fail_group(groups, key, error)
                raise
            sink = getattr(request, "session", None) or request.rqueue
            for uid in [u for u, info in active.items() if info["rqueue"] is sink]:
                del active[uid]
                try:
                    engine.remove(uid)
                except Exception as failure:
                    self._fail_group(groups, key, failure, drop=True)
            raise

    def _batch_key(self, request):
        """Group explicit continuations by decoder compatibility."""
        args = request.args
        key = tuple(getattr(args, name) for name in _BATCH_SETTINGS)
        if runtime.distributed_worker is not None:
            # Rank-local identities cannot appear in synchronized batch keys.
            if self.draft_model is not None and request.session is not None:
                if self.draft_kind not in ("dflash", "mtp"):
                    return (*key, request.request_id)
            return key
        # Fork: only eligible DSpark batches can detach one speculative row.
        # MTP continues to fall back to plain batching.
        kind = getattr(self, "draft_kind", None)
        draft = self.draft_model
        if draft is not None and kind in ("dflash", "eagle3"):
            share = (
                kind == "dflash"
                and getattr(getattr(draft, "config", None), "model_type", None)
                in ("mistral_large4_dspark", "inkling2_dspark")
                and not any(
                    getattr(args, attr, None)
                    for attr in (
                        "thinking_budget",
                        "logits_processors",
                        "logit_bias",
                        "repetition_penalty",
                        "presence_penalty",
                        "frequency_penalty",
                    )
                )
                and getattr(args, "thinking_budget", None) is None
            )
            if not share:
                key += (id(request.session),)
        return key

    @staticmethod
    def _checkpoint_bytes(checkpoint, info):
        return cache_nbytes(
            [
                getattr(checkpoint, "prompt_cache", checkpoint),
                getattr(checkpoint, "hidden", None),
                getattr(checkpoint, "shared_kv_states", None),
                getattr(checkpoint, "prompt_tokens", None),
                getattr(checkpoint, "_batch_state", None),
                info.get("gen_kwargs"),
            ]
        )

    def _schedule_continuations(self, groups, suspended, capacity, decisions=None):
        """Detach paused rows; readmit ready checkpoints within the shared limit."""
        for key, (engine, active) in list(groups.items()):
            for uid, info in list(active.items()):
                session = info["rqueue"]
                if not isinstance(session, InferenceSession):
                    continue
                try:
                    if decisions is None:
                        session.check()
                        paused = session.paused
                    else:
                        paused, error = decisions[session]
                        if error:
                            raise ValueError(error)
                    if not paused:
                        session.distributed_state = "running"
                        continue
                    checkpoint = engine.suspend(uid)
                    session.distributed_state = "paused"
                    suspended[session] = (key, checkpoint, uid, info)
                    del active[uid]
                except Exception as error:
                    if decisions is None and getattr(engine, "broken", None):
                        # Fork (M87 s3, A 5): the leave failed part way; the whole
                        # batch ends now and nothing reads it again (nor this
                        # frame, which the error's traceback keeps).
                        self._fail_group(groups, key, error, drop=True)
                        engine = None
                        break
                    session.dispose(str(error))
                    session.distributed_state = "disposed"
                    try:
                        engine.remove(uid)
                    except Exception as failure:
                        if decisions is not None:
                            raise
                        # Fork: this row would fail again on every pass, before
                        # the request queue is read. End its batch instead.
                        self._fail_group(groups, key, failure)
                        break
                    active.pop(uid, None)

        # Fork (M87 s2, scope 7): a paused row's charge ends; resuming is admitted.
        admission = self.__dict__.get("worker_admission") if decisions is None else None
        if admission is not None:
            self._settle_admission(suspended)
        budget = get_continuation_cache_bytes()  # Fork (C485)
        sizes = {
            session: self._checkpoint_bytes(state[1], state[3])
            for session, state in suspended.items()
        }
        resident = sum(sizes.values())
        for session in sorted(
            suspended,
            key=(
                (lambda s: suspended[s][2])
                if decisions is not None
                else (lambda s: s.touched)
            ),
        ):
            key, checkpoint, uid, info = suspended[session]
            try:
                if decisions is None:
                    session.check()
                    paused = session.paused
                else:
                    paused, error = decisions[session]
                    if error:
                        raise ValueError(error)
                if decisions is None and resident > budget:
                    raise ValueError(
                        "The inference checkpoint was evicted to release cache memory. Regenerate the response."
                    )
                if paused:
                    continue
                running = sum(len(active) for _, active in groups.values())
                if capacity is not None and running >= capacity:
                    continue
                engine, active = groups[key]
                if engine is None:
                    # Recreate the compatible engine from its sampling settings.
                    # A dedicated speculative group can also have a session ID suffix.
                    args = GenerationArguments(**dict(zip(_BATCH_SETTINGS, key)))
                    engine = self._new_batch(args)
                    groups[key] = (engine, active)
                held = None if admission is None else admission.paused.get(session)
                if held is not None:
                    # Fork (M87 s2, scope 7): like new work, never past a waiter;
                    # charged what it adds, not the checkpoint it holds.
                    if self.__dict__.get("_admission_waiting"):
                        continue
                    if isinstance(checkpoint, tuple):
                        # Paused before its first decode token: it holds its
                        # prompt inputs, no KV, and prefills again on resume.
                        # Charged like new work; the inputs it holds stay
                        # counted once, in the continuation budget.
                        _, prompt, max_tokens, inputs = checkpoint[:4]
                        charge = admission.charge_for(
                            prompt_tokens=len(prompt),
                            max_tokens=max_tokens,
                            inputs=inputs if isinstance(inputs, dict) else None,
                            key=key,
                        )
                    else:
                        charge = admission.charge_for(
                            prompt_tokens=held.charge.width,
                            max_tokens=0,
                            key=key,
                            holds=sizes[session],
                        )
                    charge.owner = held
                    decision = admission.decide(charge, held.windows)
                    if decision == "wait":
                        continue
                    if decision == "refuse":
                        raise ValueError(str(_apc.APCColdCapacityUnavailable()))
                manager = getattr(engine, "apc_manager", None)
                if manager is not None and decisions is None:
                    # Concatenation can allocate the entire merged cache before
                    # releasing either input, not just the incoming row.
                    live_cache = getattr(
                        getattr(engine, "_generation_batch", None), "prompt_cache", None
                    )
                    merge_bytes = sizes[session] + cache_nbytes(live_cache)
                    if not manager._make_room(merge_bytes):
                        continue
                try:
                    engine.resume(checkpoint)
                except Exception as failure:
                    if decisions is None:
                        # Fork: a merge that failed halfway leaves the peers'
                        # rows and caches in doubt; never step them again.
                        self._fail_group(groups, key, failure, drop=True)
                    raise
                session.distributed_state = "running"
                active[uid] = info
                if held is not None:  # Fork (M87 s2): held while it runs again
                    charge.bind(uid, info)
                    held.charge = charge
                    del admission.paused[session]
                    decoding = info.get("decode_started_at") is not None
                    held.windows.begin("decode" if decoding else "prefill")
            except Exception as error:
                session.dispose(str(error))
                session.distributed_state = "disposed"
                try:
                    BatchGenerator.discard(checkpoint)
                except Exception:
                    if decisions is not None:
                        raise
                    logger.exception("Error discarding a suspended batch")
            resident -= sizes[session]
            del suspended[session]

    def _step_group(self, engine, active):
        # Attribute this batch's work to its sessions, excluding queueing,
        # pause time, checkpoint extraction/restoration, and other batch groups.
        with ExitStack() as stack:
            for info in active.values():
                session = info["rqueue"]
                if isinstance(session, InferenceSession):
                    stack.enter_context(session.generating())
            self._step(engine, active)

    @staticmethod
    def _synchronize_streams():
        mx.synchronize(mx.default_stream(mx.cpu))
        mx.synchronize(mx.default_stream(mx.default_device()))
        # Fork: the worker's canonical stream.
        mx.synchronize(_get_generation_stream())

    def _initialize_distributed(self, worker):
        # All ranks exchange exactly one result, even if a target failed
        # before other ranks had a chance to initialize their drafter.
        error = draft = None
        try:
            self._initialize_engine()
            if self.draft_model_path:
                draft = {
                    "snapshot": Path(self.draft_model_path).name,
                    "kind": self.draft_kind,
                    "block_size": self._effective_draft_block_size(),
                }
            worker.check_loading_cancelled()
        except Exception as exc:
            # Retain the loader frames and their arrays until GPU completion.
            error = exc
        self._synchronize_streams()
        worker.finish_loading(error, draft)

    def _initialize_engine(self):
        # Fork: the serial engine is part of the load, so its refusal fails the load.
        self._initialize_model()
        self._serial_prefix_state = (
            _new_prompt_cache_state() if self.serial_prefix_policy() else None
        )
        # Fork (M87 s1): the eligible serial path runs the slot pool; its
        # after-load feasibility refusal fails the load.
        self.serial_pool = self._build_serial_pool()
        self.worker_admission = None
        if self.serial_pool is not None:
            self._serial_prefix_state = None
            # Fork (M87 s2, scope 7): the limit covers the worker's other requests.
            self.worker_admission = _apc_admission.WorkerAdmission(
                self.serial_pool, self.model
            )
        self.serial_before_user = False
        if "MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER" in os.environ:
            self.serial_before_user = self._serial_before_user_configured()
            print(
                f"SABLE_APC serial_before_user={int(self.serial_before_user)}",
                file=sys.stderr,
                flush=True,
            )

    def _run_impl(self):
        """Own batch scheduling and publish each decode phase before prefill."""
        try:
            worker = runtime.distributed_worker
            if worker is None:
                self._initialize_engine()
            else:
                self._initialize_distributed(worker)
        except ModelLoadCancelled as e:
            # Do not retain loader frames and their partially materialized weights.
            self._load_error = ModelLoadCancelled(str(e))
            self._ready.set()
            logger.info("Model loading cancelled: %s", self.model_path)
            return
        except Exception as e:
            self._load_error = e
            self._ready.set()
            logger.exception("Error loading model in generation thread: %s", e)
            return

        self._ready.set()

        # Diffusion models cannot run through the AR batch generator.
        if is_diffusion_model(self.model):
            self._run_diffusion()
            return

        generation_stream = (
            _get_generation_stream()
        )  # Fork: use the worker's canonical stream.
        self._wire_context = wired_limit(self.model, [generation_stream])
        self._wire_context.__enter__()

        if runtime.distributed_worker is not None:
            self._run_distributed()
            return

        groups, suspended = {}, {}
        admitting = deque()
        try:
            self._run_batches(groups, suspended, admitting)
        finally:
            self._requests_ready = False  # Fork: request loop ended; cleanup follows.
            self._release_batches(groups, suspended, admitting)

    def _release_batches(self, groups, suspended, admitting=(), scheduler=None):
        """End what the request loop still owns; one failure never skips the rest."""
        error = self._load_error or RuntimeError(_WORKER_STOPPED)
        if scheduler is not None:
            scheduler.fail_pending(error)
        for request in admitting:
            request.fail(error)
            if getattr(request, "admission", None) is not None:  # Fork (M87 s2)
                request.admission.retire("failed", "stopped")
        for _, active in groups.values():
            for info in active.values():
                output = info["rqueue"]
                if isinstance(output, InferenceSession):
                    output.dispose(str(error))
                else:
                    _notify_queues((output,), error, None)
        for session, (_, checkpoint, _, _) in suspended.items():
            session.dispose("The model was unloaded. Regenerate the response.")
            try:
                BatchGenerator.discard(checkpoint)
            except Exception:
                logger.exception("Error discarding a suspended batch")
        for engine, _ in groups.values():
            _close_batch(engine)
        admission = self.__dict__.get("worker_admission")  # Fork (M87 s2)
        if admission is not None:
            for charge in list(admission.charges):
                admission.release(charge)
                if charge.owner is not None:
                    charge.owner.retire("failed", "stopped")
            for held in admission.paused.values():
                held.retire("failed", "stopped")
            admission.paused.clear()
            admission.clear()  # what left rows still counted

    def _fail_group(self, groups, key, error, *, drop=False):
        """Report ``error`` to one group's requests and drop its rows.

        ``drop`` also ends the engine, for a failure that leaves its state in doubt.
        """
        engine, active = groups[key]
        logger.error("Error in generation batch", exc_info=error)
        _notify_queues((info["rqueue"] for info in active.values()), error, None)
        # Fork (M87 s3, A 5): a batch a join or leave left half changed is
        # never filtered or evaluated again.
        drop = drop or bool(getattr(engine, "broken", None))
        if not drop:
            try:
                for uid in list(active):
                    engine.remove(uid)
            except Exception:
                # Removal evaluates arrays and can hit the same Metal
                # out-of-memory error. Drop the engine instead of
                # letting the error end the worker thread.
                logger.exception("Error releasing a failed batch")
                drop = True
        if drop:
            _close_batch(engine)
            groups[key] = (None, active)
            # Fork (M87 s3): the clients keep the error; its finished frames
            # must not keep the dropped engine's arrays.
            traceback.clear_frames(error.__traceback__)
            mx.clear_cache()
        active.clear()

    def _run_batches(self, groups, suspended, admitting):
        # Fork (C485): every request joins the batch of its own settings, or takes
        # the inline cache route.
        max_num_seqs = get_max_num_seqs()
        self._requests_ready = True  # Fork: ordinary request-loop setup completed.
        admission = self.__dict__.get("worker_admission")  # Fork (M87 s2, scope 7)
        if admission is not None:
            admission.groups = groups
        while not (
            self._stop
            and not any(group for _, group in groups.values())
            and not admitting
            and self.requests.empty()
        ):
            failed = False
            try:
                # Poll the request queue — non-blocking when generating, short
                # blocking wait when idle so we don't spin.
                # Fork (C485): the rows of an ordinary batch cannot pause.
                if suspended or any(key[0] != "ordinary" for key in groups):
                    continuation_capacity = (
                        None
                        if max_num_seqs is None
                        else max(0, max_num_seqs - len(admitting))
                    )
                    self._schedule_continuations(
                        groups, suspended, continuation_capacity
                    )
                running = sum(len(group) for _, group in groups.values())
                active_batch = bool(running or admitting)
                coalesce_s = (
                    get_speculative_batch_coalesce_s()
                    if not active_batch and self.draft_model is not None
                    else 0.0
                )
                capacity = (
                    None
                    if max_num_seqs is None
                    else max(0, max_num_seqs - running - len(admitting))
                )
                new_items, should_stop = self._collect_pending_requests(
                    active=active_batch,
                    capacity=capacity,
                    coalesce_s=coalesce_s,
                )
                if should_stop and not running and not admitting:
                    break
                # Fork (M87 s1): GPU-thread control items (serial pool reset).
                admitting.extend(
                    item
                    for item in new_items
                    if not (
                        isinstance(item, _SerialPoolReset) and item.run(self) is None
                    )
                )

                # Drop abandoned requests before doing more work.
                cancelled = self._drain_cancellations()
                for key, (engine, group) in groups.items():
                    try:
                        self._apply_cancellations(engine, group, cancelled)
                    except Exception as error:
                        failed = True
                        self._fail_group(groups, key, error)
                self._settle_admission(suspended)  # Fork (M87 s2): ended rows

                # Fork (C485): a finished batch still holds its last prompt cache.
                # Release it before the next prompt needs the memory.
                for key, (engine, group) in list(groups.items()):
                    if not group and not any(
                        state[0] == key for state in suspended.values()
                    ):
                        _close_batch(engine)
                        del groups[key]

                self._admission_waiting = False  # Fork (M87 s2)
                while admitting:
                    request = admitting[0]
                    held = False  # Fork (M87 s2): the head waits; nothing passes it
                    try:
                        rqueue = request.rqueue
                        raw_inputs = request.raw_inputs
                        prompt_tokens = request.prompt_tokens
                        args = request.args
                        images = request.images
                        prompt_cache_state = request.prompt_cache_state
                        serial = getattr(request, "serial_cancel", None) is not None
                        if serial and (
                            args.max_tokens is None
                            or int(args.max_tokens) > 0
                            or request.serial_cancel.is_set()
                        ):
                            # Fork (M87 s2, scope 7): admitted under the limit.
                            step = self._serial_turn(request, cancelled)
                            if step == "wait":
                                held = self._admission_waiting = True
                                break
                            try:
                                if step != "end":
                                    self._process_serial_request(request)
                            finally:
                                self._end_inline(request)
                            continue
                        if (
                            prompt_cache_state is None
                            and args.max_tokens is not None
                            and int(args.max_tokens) <= 0
                        ):
                            # Fork (P369 round-6 F26): a zero budget is answered
                            # before any embedding / generator construction / prefill,
                            # and (round-7 F29) before the "Prefill started" line.
                            if not serial:
                                rqueue.put(
                                    GenerationContext(
                                        uid=id(rqueue),
                                        prompt_tokens=prompt_tokens,
                                        backend=BACKEND_CONTINUOUS_BATCHING,
                                    )
                                )
                            sink = getattr(request, "session", None) or rqueue
                            # Fork (M87 s2): a batch request's line is printed only.
                            zero_report = self._serial_zero_budget_report(request)
                            sink.put(
                                StreamingToken(
                                    text="",
                                    token=0,
                                    logprobs=0.0,
                                    finish_reason="length",
                                    cached_tokens=0,  # no prefix reused (nothing ran)
                                    prompt_tps=None,  # no prefill ran
                                    token_count=0,
                                    emitted_at=time.perf_counter(),
                                    # Fork (M87 s1): the pool's report, nothing converted.
                                    apc_memory=zero_report if serial else None,
                                )
                            )
                            sink.put(None)
                            continue

                        # A continuation is never served by the inline cache route.
                        session = getattr(request, "session", None)
                        cached = prompt_cache_state is not None and session is None
                        if admission is not None:
                            # Fork (M87 s2, scope 7): charged before its first model
                            # work; it waits while running rows hold the room.
                            key = None
                            if not cached:
                                key = (
                                    self._ordinary_key(request)
                                    if session is None
                                    else self._batch_key(request)
                                )
                            step = self._admit_outside_pool(request, key, cancelled)
                            if step == "wait":
                                held = self._admission_waiting = True
                                break
                            if step == "end":
                                continue
                        # Fork: decide the path label BEFORE logging it. Upstream
                        # passes the "continuous_batching" literal here because
                        # upstream has only one path out of this loop; the fork's
                        # cached-session dispatch below is a second one, and logging
                        # first would label every serial cached request as batched.
                        backend_label = (
                            BACKEND_CACHED_SESSION
                            if cached
                            else BACKEND_CONTINUOUS_BATCHING
                        )
                        log_state = self._log_prefill_started(
                            request, backend=backend_label
                        )
                        formatted_prompt = request.prompt
                        # Dispatch cached requests to the dedicated handler. They
                        # run inline on this daemon thread (the one that owns the
                        # model) and skip continuous batching — single-chat
                        # semantics, snapshot rewind, prefix reuse.
                        if cached:
                            try:
                                self._process_cached_request(
                                    rqueue=rqueue,
                                    prompt=formatted_prompt,
                                    images=images,
                                    audio=request.audio,
                                    videos=request.videos,
                                    args=args,
                                    prompt_tokens=prompt_tokens,
                                    prompt_cache_state=prompt_cache_state,
                                    session_retention=request.session_retention,
                                    is_asymmetric_rendering=request.is_asymmetric_rendering,
                                )
                            finally:
                                # Fork: (C495) batched text keeps the adapter it has.
                                restore = getattr(self.model, "set_modality", None)
                                if request.audio and restore is not None:
                                    restore(has_image=True)
                                self._end_inline(request)  # Fork (M87 s2)
                            continue

                        key = (
                            self._ordinary_key(request)
                            if session is None
                            else self._batch_key(request)
                        )
                        self._join_group(groups, key, request, log_state)
                    except Exception as error:
                        # Fork (C485): no other request shares this failure.
                        failed = True
                        logger.exception("Error starting a request")
                        request.fail(error)
                        admitted = getattr(request, "admission", None)  # Fork (M87 s2)
                        if admitted is not None and admitted.charge is None:
                            admitted.retire("failed", type(error).__name__)
                    except BaseException as error:
                        request.fail(error)
                        raise
                    finally:
                        if not held:
                            admitting.popleft()

                # Ordinary batches first: a continuation's prompt never delays them.
                for key, (engine, group) in sorted(
                    groups.items(), key=lambda item: item[0][0] != "ordinary"
                ):
                    if not group:
                        continue
                    # Fork (C485): ordinary batches used to be one batch. They still
                    # read one prompt at a time and share its other limits.
                    engine.peers = tuple(
                        other
                        for name, (other, rows) in groups.items()
                        if rows
                        and other is not engine
                        and name[0] == key[0] == "ordinary"
                    )
                    try:
                        self._step_group(engine, group)
                        if admission is not None:  # Fork (M87 s2): lingering KV
                            admission.stepped(key)
                    except Exception as error:
                        failed = True
                        self._fail_group(groups, key, error)
                    finally:
                        engine.peers = ()  # Never keep a finished batch alive.
                self._settle_admission(suspended)  # Fork (M87 s2): ended rows

            except Exception as e:
                # Requests still in ``admitting`` are tried on the next pass.
                failed = True
                logger.exception("Error in generation thread")
                for key in groups:
                    self._fail_group(groups, key, e, drop=True)

            if failed:
                mx.clear_cache()
                gc.collect()

    def _run_distributed(self):
        # Fork: run the synchronized scheduler only for an explicit worker.
        from .distributed_schedule import DistributedBatchScheduler

        groups, suspended = {}, {}
        admitting = deque()
        scheduler = DistributedBatchScheduler(runtime.distributed_worker)
        self.distributed_schedule = scheduler
        try:
            self._requests_ready = True  # Fork: distributed scheduler setup completed.
            self._run_distributed_batches(scheduler, groups, suspended, admitting)
        finally:
            self._requests_ready = False  # Fork: distributed request loop ended.
            self._release_batches(groups, suspended, admitting, scheduler)

    def _run_distributed_batches(self, scheduler, groups, suspended, admitting):
        max_num_seqs = get_max_num_seqs()
        while True:
            try:
                scheduler.continuations(self, groups, suspended, max_num_seqs)
                new_items, cancelled, should_stop = scheduler.next(
                    self, groups, max_num_seqs
                )
                admitting.extend(new_items)
            except Exception as error:
                self._load_error = error
                break
            if should_stop:
                break
            for engine, active in groups.values():
                for uid in cancelled.intersection(active):
                    if not engine.remove(uid):
                        self._cancel(uid)
                        continue
                    active.pop(uid)["rqueue"].put(None)
            while admitting:
                request = admitting[0]
                try:
                    key = self._batch_key(request)
                    engine, active = groups.get(key, (None, {}))
                    engine = self._start_batch_request(request, engine, active)
                    groups[key] = (engine, active)
                except Exception as error:
                    scheduler.fail(error)
                    request.fail(error)
                admitting.popleft()

            for key, (engine, active) in list(groups.items()):
                if not active:
                    if not any(state[0] == key for state in suspended.values()):
                        _close_batch(engine)
                        del groups[key]
                    continue
                try:
                    self._step_group(engine, active)
                except Exception as error:
                    scheduler.fail(error)
                    self._fail_group(groups, key, error)

    def _run_diffusion(self):
        """Run diffusion requests, retaining paused iterators at block boundaries.

        Only one request executes on the GPU at a time. A paused session keeps
        its model-owned canvas/cache and yields the worker to another request.
        """
        uid_counter = 0
        active = {}
        cancelled: set = set()
        generation_stream = (
            _get_generation_stream()
        )  # Fork: use the worker's canonical stream.
        self._wire_context = wired_limit(self.model, [generation_stream])
        self._wire_context.__enter__()

        def release(uid, error=None):
            output, iterator = active.pop(uid)
            try:
                with mx.stream(generation_stream):
                    iterator.close()
            except Exception as close_error:
                logger.exception("Error closing diffusion iterator")
                error = error or close_error
            if error is not None:
                if isinstance(output, InferenceSession):
                    output.dispose(str(error))
                else:
                    output.put(error)
            output.put(None)

        try:
            self._requests_ready = True  # Fork: diffusion request-loop setup completed.
            while not self._stop:
                cancelled.update(self._drain_cancellations())
                for uid, (output, _) in list(active.items()):
                    try:
                        if isinstance(output, InferenceSession):
                            output.check()
                        if uid in cancelled:
                            release(uid)
                    except Exception as error:
                        release(uid, error)
                cancelled.clear()

                runnable = [
                    uid
                    for uid, (output, _) in active.items()
                    if not isinstance(output, InferenceSession) or not output.paused
                ]
                limit = get_max_num_seqs()
                new_items, should_stop = self._collect_pending_requests(
                    active=bool(runnable),
                    capacity=None if limit is None else max(0, limit - len(runnable)),
                )
                if should_stop:
                    break
                for request in new_items:
                    uid_counter += 1
                    uid = uid_counter
                    session = getattr(request, "session", None)
                    output = session or request.rqueue
                    context = GenerationContext(
                        uid=uid,
                        prompt_tokens=request.prompt_tokens,
                        backend=BACKEND_DIFFUSION,
                    )
                    if session is not None:
                        session.owner = self
                        session.context = context
                    active[uid] = (
                        output,
                        self._generate_diffusion(
                            uid,
                            output,
                            request.raw_inputs,
                            request.args,
                            cancelled,
                            self._log_prefill_started(
                                request, backend=BACKEND_DIFFUSION
                            ),
                            apc_semantic_hash=request.apc_semantic_hash,
                        ),
                    )
                    request.rqueue.put(context)

                # Preserve serial scheduling for ordinary requests; paused ones
                # no longer block the queue. Re-check pause after admission.
                for uid, (output, iterator) in list(active.items()):
                    if isinstance(output, InferenceSession) and output.paused:
                        continue
                    try:
                        timing = (
                            output.generating()
                            if isinstance(output, InferenceSession)
                            else nullcontext()
                        )
                        with timing, mx.stream(generation_stream):
                            next(iterator)
                    except StopIteration:
                        release(uid)
                        mx.clear_cache()
                    except Exception as error:
                        logger.exception("Error in diffusion generation")
                        release(uid, error)
                        mx.clear_cache()
                    break
        finally:
            self._requests_ready = False  # Fork: diffusion loop ended or failed.
            for uid in list(active):
                release(
                    uid, ValueError("The model was unloaded. Regenerate the response.")
                )

    def _generate_diffusion(
        self,
        uid,
        rqueue,
        raw_inputs,
        args,
        cancelled,
        log_state=None,
        apc_semantic_hash=None,
    ):
        log_state = log_state or {"request_id": uid, "generated_tokens": 0}
        input_ids = raw_inputs.get("input_ids")
        if input_ids is not None and input_ids.ndim == 1:
            input_ids = input_ids[None]
        tokenizer = self.tokenizer
        if hasattr(tokenizer, "stopping_criteria"):
            tokenizer.stopping_criteria.reset(self.config.eos_token_id)
        skip_special_token_ids = (
            set(getattr(tokenizer, "all_special_ids", None) or [])
            if args.skip_special_tokens
            else set()
        )

        stream_kwargs = {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "mm_token_type_ids": raw_inputs.get("mm_token_type_ids"),
        }
        prefill_step_size = self._effective_prefill_step_size()
        if prefill_step_size > 0:
            stream_kwargs["prefill_step_size"] = prefill_step_size
        if isinstance(rqueue, InferenceSession):
            stream_kwargs["_rng"] = DiffusionRNG(args.seed)
        elif args.seed is not None:
            stream_kwargs["seed"] = args.seed
        stream_kwargs["manage_wired_limit"] = False
        if args.logits_processors is not None:
            stream_kwargs["logits_processors"] = args.logits_processors
        stream_kwargs.update(args.diffusion_kwargs())
        if self.apc_manager is not None and self.apc_mode is not None:
            stream_kwargs["_apc_manager"] = self.apc_manager
            stream_kwargs["_apc_semantic_hash"] = int(apc_semantic_hash or 0)

        emitter = _DiffusionBlockEmitter()
        prefill_logged = False

        def on_result(result):
            nonlocal prefill_logged
            if not prefill_logged and getattr(result, "prompt_tps", None) is not None:
                prompt_tps = float(result.prompt_tps or 0.0)
                prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
                logger.info(
                    "Prefill completed: request=%s prompt_tokens=%d cached_tokens=%d "
                    "elapsed=%.3fs rate=%.1f tok/s",
                    log_state.get("request_id", uid),
                    prompt_tokens,
                    int(getattr(result, "cached_tokens", 0) or 0),
                    prompt_tokens / prompt_tps if prompt_tps > 0 else 0.0,
                    prompt_tps,
                )
                prefill_logged = True
            for chunk in emitter.feed(result):
                chunk.emitted_at = self._log_decode_progress(
                    uid,
                    log_state,
                    token=chunk.token,
                    text=chunk.text,
                    finish_reason=chunk.finish_reason,
                    token_count=chunk.token_count,
                )
                rqueue.put(chunk)
                if chunk.finish_reason:
                    return False
            cancelled.update(self._drain_cancellations())
            if uid in cancelled:
                cancelled.discard(uid)
                return False
            return True

        incremental = callable(
            getattr(self.model.language_model, "generate_blocks", None)
        )
        results = stream_diffusion_generate_from_kwargs(
            self.model,
            self.processor,
            tokenizer,
            input_ids,
            raw_inputs.get("pixel_values"),
            raw_inputs.get("attention_mask"),
            skip_special_token_ids,
            stream_kwargs,
            skip_special_tokens=args.skip_special_tokens,
            on_result=None if incremental else on_result,
        )
        try:
            for result in results:
                if not on_result(result):
                    return
                if result.diffusion_block_complete:
                    yield
        finally:
            results.close()

    def _step(self, batch_gen, active, gen_kwargs=None):
        """Publish ready decode tokens before advancing bounded prompt work."""
        # Fork: custom legacy engines may still expose only next().
        decode_step = getattr(batch_gen, "decode_step", None)
        prefill_step = getattr(batch_gen, "prefill_step", None)
        phased = callable(decode_step) and callable(prefill_step)
        try:
            if phased:
                responses = decode_step()
                self._publish(responses, active, batch_gen)
                prompt_responses = prefill_step()
            else:
                prompt_responses, responses = batch_gen.next(**(gen_kwargs or {}))
        except _apc.APCAdmissionError as error:
            # Fork (M87 s3, A 5): a half-changed batch fails as a whole.
            if error.uid not in active or getattr(batch_gen, "broken", None):
                raise
            self._end_request(batch_gen, active, error.uid, error)
            return
        self._log_prefill_progress(batch_gen, active)
        for prompt_response in prompt_responses:
            if prompt_response.uid in active:
                info = active[prompt_response.uid]
                info["prompt_tps"] = prompt_response.prompt_tps
                info["cached_tokens"] = getattr(prompt_response, "cached_tokens", 0)
                self._log_prefill_completed(prompt_response.uid, info, prompt_response)
                # Decode caches now own the context. Do not retain the full
                # prompt embedding tensor in every paused continuation.
                info["gen_kwargs"] = None
        if not phased:
            self._publish(responses, active, batch_gen)
        # A row that got no token in this step is in its prefill. Emit one KeepAlive
        # to its rqueue so the iterator's queue-get timer treats this as 'slow but
        # progressing' rather than a daemon hang, also beside rows that decode
        # (Fork, M87 s3, C508). One heartbeat per step (not a flood); a real
        # response counts as activity on its own, so its row gets no ping.
        served = {response.uid for response in responses}
        for uid, info in active.items():
            rqueue = info.get("rqueue")
            if uid in served or rqueue is None or isinstance(rqueue, InferenceSession):
                continue
            try:
                rqueue.put(KeepAlive())
            except Exception:
                pass

    @staticmethod
    def _end_request(engine, active, uid, error):
        """End one request with ``error``; the other rows of its batch continue."""
        engine.remove(uid)
        _notify_queues([active.pop(uid)["rqueue"]], error, None)

    def _publish(self, responses, active, engine):
        # Fork: fork-only helper. The rows of a batch belong to unrelated requests, so a
        # failure in one row's grammar, sampling penalties or text ends that row only.
        if getattr(self, "distributed_schedule", None) is not None:
            self._emit_responses(responses, active)  # Ranks never end a row alone.
            return
        for response in responses:
            try:
                self._emit_responses([response], active)
            except Exception as error:
                if _is_backend_error(error):
                    raise
                logger.error("Error in one request of a batch", exc_info=error)
                self._end_request(engine, active, response.uid, error)

    def _emit_responses(self, responses, active):
        scheduler = getattr(self, "distributed_schedule", None)
        if scheduler is not None:
            scheduler.verify_step(responses)
        for r in responses:
            if r.uid not in active:
                continue

            if getattr(r, "error", None) is not None:  # Fork: see _publish.
                raise r.error

            info = active[r.uid]
            rqueue = info["rqueue"]

            tok = r.token
            token_count = 0 if tok is None else 1
            if tok is None:
                text = info["streamer"].finalize()
                tok = 0
            elif hasattr(tok, "item"):
                tok = tok.item()
                text = self._stream_text(info, tok, r.finish_reason)
            else:
                text = self._stream_text(info, tok, r.finish_reason)

            lp = r.token_logprob

            emitted_at = self._log_decode_progress(
                r.uid,
                info,
                token=tok,
                text=text,
                finish_reason=r.finish_reason,
                token_count=token_count,
            )

            draft_rounds = draft_accepted = draft_total = None
            request_draft_kind = None
            if r.finish_reason is not None and info.get("spec_snapshot") is not None:
                draft_rounds, draft_accepted, draft_total = speculative_stats_since(
                    self.draft_model, info["spec_snapshot"]
                )
                if draft_rounds is not None:
                    request_draft_kind = self.draft_kind

            rqueue.put(
                StreamingToken(
                    text=text,
                    token=tok,
                    logprobs=lp,
                    finish_reason=r.finish_reason,
                    # Fork (M87 s1): the process high-water accumulator.
                    peak_memory=(
                        _apc_serial.process_peak_memory_gb() if r.finish_reason else 0
                    ),
                    prompt_tps=info.get("prompt_tps"),
                    draft_kind=request_draft_kind,
                    draft_rounds=draft_rounds,
                    draft_n_accepted=draft_accepted,
                    draft_n=draft_total,
                    top_logprobs=getattr(r, "top_logprobs", None),
                    cached_tokens=info.get("cached_tokens", 0),
                    token_count=token_count,
                    emitted_at=emitted_at,
                )
            )

            if r.finish_reason is not None:
                rqueue.put(None)
                info["outcome"] = "done"  # Fork (M87 s2): its charge ends done
                del active[r.uid]

    def _stream_text(self, info: dict, token: int, finish_reason: Optional[str]) -> str:
        """Convert one generated token into a streaming text segment."""
        return info["streamer"].advance(token, finish_reason)

    def _flush(self, batch_gen, active):
        """Drain all pending text-only prompts before inserting an image request."""
        while batch_gen.has_pending_prompts:
            self._step(batch_gen, active)

    def validate_context_budget(
        self,
        prompt: str,
        images: Optional[List] = None,
        audio: Optional[List] = None,
        args: Optional[GenerationArguments] = None,
        videos: Optional[List] = None,
    ):
        """Validate request size before opening a streaming response."""
        if get_configured_context_limit() is None:
            return
        self.wait_until_ready()
        args = args or GenerationArguments(max_tokens=get_server_max_tokens())
        raw_inputs = self._preprocess_request(
            prompt, images, audio, videos, **args.preprocessing_kwargs()
        )
        if args.serial_prefix and (images or audio or videos):
            # Fork (M87 s2, scope 5): the serial admission takes these,
            # evaluated on the thread whose streams made them.
            mx.eval(raw_inputs)
            args.serial_prepared = (prompt, raw_inputs)
        # Floor-rejection check only; the real clamp mutates args in submit().
        # log_clamp=False: suppress the clamp WARNING here — it will be logged
        # at submit time when _apply_generation_budget runs on the streaming path.
        _resolve_generation_budget(
            _count_prompt_tokens(raw_inputs), args.max_tokens, log_clamp=False
        )
