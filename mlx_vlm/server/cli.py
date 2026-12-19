import argparse
import logging
import os
import sys  # Fork: used by the fork's fail-loud config validation

import uvicorn

from ..generate import (
    DEFAULT_KV_GROUP_SIZE,
    DEFAULT_KV_QUANT_SCHEME,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_QUANTIZED_KV_START,
)
from ..snapshot import DEFAULT_RING_SIZE  # Fork: the snapshot ring is fork-only
from .generation import (  # Fork: generation_defaults + thinking getters are fork
    DEFAULT_ENABLE_THINKING,
    GenerationArguments,
    get_log_progress_interval,
    get_server_generation_defaults,
    get_server_max_pixels,
    get_server_max_tokens,
    get_server_min_pixels,
    get_server_thinking_budget,
    get_server_thinking_end_token,
    get_server_thinking_start_token,
)
from .model_discovery import MODEL_PATHS_ENV
from .request_normalization import (  # Fork: chat compaction switch (v0.7.6 sync)
    CHAT_COMPACTION_ENV,
    chat_compaction_enabled,
)
from .runtime import runtime
from .runtime_config import (
    DEFAULT_EMBEDDING_IMAGE_BATCH_SIZE,
    RuntimeConfig,
    positive_int,
)
from .session_manager import (  # Fork: session manager is fork
    _env_choice,
    _env_float,
    _env_int,
)
from .session_manager import (
    configure as _configure_session_manager,  # Fork: session manager is fork
)

DEFAULT_SERVER_HOST = "0.0.0.0"
DEFAULT_SERVER_PORT = 8080

# Fork: the log name is overridable so an embedding host can namespace our logger.
_LOG_NAME = os.environ.get("MLX_VLM_LOG_NAME", "mlx_vlm")
logger = logging.getLogger(f"{_LOG_NAME}.server")


def _configure_moe_expand(moe_expand_arg):
    """Validate `--moe-expand` and forward it via the env var
    `server/generation.py`'s generation thread reads.

    ALWAYS writes the var -- including clearing it to `""` when the flag is
    omitted -- rather than only setting it when given. mlx-serve spawns the
    worker without an explicit `env=`, inheriting the router process's full
    environment; a stale `MLX_VLM_MOE_EXPAND` export left over from an
    earlier invocation in the same shell/session would otherwise silently
    enable expansion on a run whose cmdline (and provenance fingerprint) say
    native. `generation.py` already treats `""` the same as unset (falsy).
    """
    if moe_expand_arg:
        # Fail loud and fast at startup (not per-request) on a malformed string.
        from ..models.moe_expand import parse_moe_expand

        parse_moe_expand(moe_expand_arg)
    os.environ["MLX_VLM_MOE_EXPAND"] = moe_expand_arg or ""


def _resolve_attention_policy(name):  # Fork (M57)
    from ..attention_policy import resolve_policy

    return resolve_policy(name)


def _model_num_attention_heads(model_path):
    """Read the language model's query-head count from config.json (cheap: only the
    config file is fetched, not weights). Returns None if it can't be determined."""
    import json

    try:
        if model_path and os.path.isdir(model_path):
            cfg_file = os.path.join(model_path, "config.json")
        else:
            from huggingface_hub import hf_hub_download

            cfg_file = hf_hub_download(model_path, "config.json")
        with open(cfg_file, encoding="utf-8") as f:
            cfg = json.load(f)
        tc = cfg.get("text_config", cfg)
        return tc.get("num_attention_heads") or cfg.get("num_attention_heads")
    except Exception as e:  # noqa: BLE001 - best-effort; fall back to a safe default
        logger.warning(
            "cache-limit auto-derive: could not read num_attention_heads (%s)", e
        )
        return None


def _derive_cache_limit_gb(model_path, max_kv_size, prefill_step, policy=None):
    """Auto-size the buffer-pool cap to one full-attention layer's QK^T score tensor at
    the model's MAX context, so it never undershoots at runtime (real ctx <= max_kv_size).

    cap = ceil( n_heads x prefill_step x max_kv_size x 2 bytes / 1e9 ) + 2 GB margin

    The +2 GB and round-up cover the co-resident transients (Q/MLP/dequant/hidden,
    measured ~1 GB) and absorb estimation slack. Heads come from the model config;
    fallback is 32 (the largest in this stack) so the fallback over- rather than
    under-shoots (undershoot only costs prefill speed, never correctness).
    """
    import math

    if not (max_kv_size and prefill_step):
        return None
    heads = _model_num_attention_heads(model_path) or 32
    scores_gb = heads * prefill_step * max_kv_size * 2 / 1e9
    # Fork (M57): `policy` is accepted but does not shrink the pool: the batched
    # path and the row recursion still run unfused at full size (Amendment 2 G3).
    return math.ceil(scores_gb) + 2.0


def _apply_mlx_memory_limits(
    cache_limit_gb,
    memory_limit_frac,
    model_path=None,
    max_kv_size=None,
    prefill_step=None,
    policy=None,  # Fork (M57)
):
    """Bound MLX's Metal allocator at server startup.

    Long-context prefill's apparent "memory leak" is reclaimable buffer-pool
    retention (``get_cache_memory``), not KV/weights: the pool grows toward
    physical RAM and pages before MLX's default limit (~device size) evicts it.
    ``cache_limit_gb`` caps the pool (RSS ≈ active_peak + cache_limit_gb); when not
    given explicitly it is auto-derived from the model's heads x prefill_step x
    max_kv_size. ``memory_limit_frac`` sets a total-memory backstop so MLX evicts the
    pool before the OS swaps, and adapts to each machine's physical RAM.
    """
    import mlx.core as mx

    GB = 1024**3
    if not (cache_limit_gb and cache_limit_gb > 0):
        derived = _derive_cache_limit_gb(
            model_path, max_kv_size, prefill_step, policy=policy  # Fork (M57)
        )
        if derived:
            logger.info(
                "MLX buffer-pool cache limit auto-derived: %.0f GB "
                "(heads x %s step x %s ctx x 2B + 2GB margin)",
                derived,
                prefill_step,
                max_kv_size,
            )
            cache_limit_gb = derived
    if cache_limit_gb and cache_limit_gb > 0:
        mx.set_cache_limit(int(cache_limit_gb * GB))
        logger.info("MLX buffer-pool cache limit: %.1f GB", cache_limit_gb)
    if memory_limit_frac and memory_limit_frac > 0:
        try:
            phys = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, AttributeError, OSError):
            phys = 0
        try:
            rec = int(mx.device_info().get("max_recommended_working_set_size", 0))
        except Exception:
            rec = 0
        candidates = [v for v in (int(memory_limit_frac * phys), rec) if v > 0]
        if candidates:
            limit = min(candidates)
            mx.set_memory_limit(limit)
            logger.info(
                "MLX memory limit: %.1f GB (%.2f×%.0f GB phys; rec WSS %.1f GB)",
                limit / GB,
                memory_limit_frac,
                (phys / GB) if phys else 0,
                (rec / GB) if rec else 0,
            )


def validate_kv_prealloc_tokens(kv_prealloc_tokens, max_kv_size):
    if kv_prealloc_tokens is None or max_kv_size is None:
        return
    if int(kv_prealloc_tokens) > int(max_kv_size):
        raise ValueError(
            f"kv_prealloc_tokens ({kv_prealloc_tokens}) must be <= max_kv_size "
            f"({max_kv_size}); a floor above the cap can never be honored."
        )


def main():
    # Fork: this parser carries ~17 fork flag groups on top of upstream's —
    # KV-quant split schemes and --kv-prealloc-tokens, the snapshot ring, session
    # management, APC, EpiCache, the suffix drafter, registry generation_defaults,
    # MLX memory limits, and the extra preload targets (image/TTS/STT). Upstream's
    # own flags are unchanged; --log-progress-interval below is upstream's
    # (cfcc36d9) and is NOT fork work.
    parser = argparse.ArgumentParser(description="MLX VLM Http Server.")
    parser.add_argument(
        "--host",
        type=str,
        default=DEFAULT_SERVER_HOST,
        help="Host for the HTTP server (default:0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_SERVER_PORT,
        help="Port for the HTTP server (default: 8080)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading models from Hugging Face Hub.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Pre-load a language model in the background; monitor readiness and progress at /health.",
    )
    distributed_mode = parser.add_mutually_exclusive_group()
    distributed_mode.add_argument(
        "--distributed-config",
        help="Cluster JSON for distributed=true; an optional launch section starts workers automatically.",
    )
    distributed_mode.add_argument(
        "--distributed-worker",
        action="store_true",
        help="Run a dedicated collective worker under mlx.launch, not a public coordinator.",
    )
    parser.add_argument(
        "--distributed-backend",
        choices=("jaccl", "ring", "mpi", "nccl"),
        default="jaccl",
    )
    parser.add_argument(
        "--distributed-model-dir",
        help="Absolute shared staging path on every distributed worker.",
    )
    parser.add_argument(
        "--image-model",
        type=str,
        default=None,
        help="Pre-load an image generation model at startup.",
    )
    parser.add_argument(
        "--mesh-model",
        type=str,
        default=None,
        help="Pre-load an image-to-3D model for /v1/meshes.",
    )
    parser.add_argument(
        "--tts-model",
        type=str,
        default=None,
        help="Pre-load a text-to-speech model at startup.",
    )
    parser.add_argument(
        "--stt-model",
        type=str,
        default=None,
        help="Pre-load a speech-to-text model at startup.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help="Pre-load an embedding model at startup.",
    )
    parser.add_argument(
        "--embedding-image-batch-size",
        type=positive_int,
        default=os.environ.get(
            "MLX_VLM_EMBEDDING_IMAGE_BATCH_SIZE", DEFAULT_EMBEDDING_IMAGE_BATCH_SIZE
        ),
        help="Maximum images per embedding batch (default: %(default)s); must be positive.",
    )
    parser.add_argument(
        "--decision-model",
        type=str,
        default=None,
        help="Pre-load a decision model at startup.",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=None,
        help="Pre-load a supported reranker model at startup.",
    )
    parser.add_argument(
        "--model-dir",
        action="append",
        default=None,
        help=(
            "Additional model directory, or parent directory containing model folders. "
            "Repeat for multiple paths. Overrides MLX_VLM_MODEL_PATHS."
        ),
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Adapter weights to load with the model.",
    )
    parser.add_argument(
        "--vision-cache-size",
        type=int,
        default=20,
        help="Max number of cached vision features (default: 20).",
    )
    parser.add_argument(
        "--min-pixels",
        type=int,
        default=get_server_min_pixels(),
        help="Default minimum image pixel area for supported processors; requests may override it.",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=get_server_max_pixels(),
        help="Default maximum image pixel area for supported processors; requests may override it.",
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=os.environ.get("PREFILL_STEP_SIZE", DEFAULT_PREFILL_STEP_SIZE),
        help="Prompt-token budget per batch step, including padding "
        "(default: %(default)s). Lower values reduce pauses in active streams.",
    )
    parser.add_argument(
        "--moe-expand",
        type=str,
        default=None,
        help=(
            "M34 layer-scoped expert-budget expansion for the loaded MoE "
            "language model, as 'LS-LE:N:T:D' (absolute 0-based decoder-layer "
            "range inclusive, expanded expert budget, keep-threshold in "
            "[0,1], decay floor in (0,1]), e.g. '27-39:20:0.8:0.5'. Applied to "
            "the TARGET model only; a speculative drafter is never expanded."
        ),
    )
    parser.add_argument(
        "--log-progress-interval",
        type=int,
        default=get_log_progress_interval(),
        help=(
            "Decoded tokens between progress log messages; 0 disables periodic "
            "decode progress (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=get_server_max_tokens(),
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        default=DEFAULT_ENABLE_THINKING,
        help=(
            "Enable thinking mode by default for requests that do not set "
            "enable_thinking explicitly."
        ),
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=get_server_thinking_budget(),
        help=(
            "Default maximum number of tokens allowed inside a thinking block. "
            "Requests can override this with thinking_budget."
        ),
    )
    parser.add_argument(
        "--thinking-start-token",
        type=str,
        default=get_server_thinking_start_token(),
        help=(
            "Default token that opens a thinking block. Requests can override "
            "this with thinking_start_token."
        ),
    )
    parser.add_argument(
        "--thinking-end-token",
        "--thinking-eos-token",
        dest="thinking_end_token",
        type=str,
        default=get_server_thinking_end_token(),
        help=(
            "Default token that closes a thinking block. Requests can override "
            "this with thinking_end_token."
        ),
    )
    parser.add_argument(
        "--generation-defaults",
        type=str,
        default=None,
        help=(
            "JSON object of per-model generation defaults (temperature/top_p/top_k/min_p/"
            "presence_penalty/max_tokens/thinking_budget/enable_thinking/…), applied only "
            "when a request omits the field (request params always win). Forwarded opaquely "
            "by mlx-serve from the registry's generation_defaults block. Unknown keys and "
            "invalid JSON fail at startup."
        ),
    )
    parser.add_argument(
        "--kv-bits",
        type=float,
        default=None,
        help="Number of bits for KV cache quantization (e.g. 3.5 for TurboQuant).",
    )
    parser.add_argument(
        "--kv-key-bits",
        type=float,
        default=None,
        help="Override the TurboQuant key bit-width (defaults to floor(--kv-bits)).",
    )
    parser.add_argument(
        "--kv-value-bits",
        type=float,
        default=None,
        help="Override the TurboQuant value bit-width (defaults to ceil(--kv-bits)).",
    )
    parser.add_argument(
        "--kv-key-scheme",
        type=str,
        choices=("uniform", "turboquant"),
        default=None,
        help="Override the KV quantization backend for keys only.",
    )
    parser.add_argument(
        "--kv-value-scheme",
        type=str,
        choices=("uniform", "turboquant"),
        default=None,
        help="Override the KV quantization backend for values only.",
    )
    parser.add_argument(
        "--kv-quant-scheme",
        type=str,
        choices=("uniform", "turboquant"),
        default=DEFAULT_KV_QUANT_SCHEME,
        help="KV cache quantization backend.",
    )
    parser.add_argument(
        "--kv-quant-mode",
        type=str,
        choices=("mse", "prod"),
        default="mse",
        help=(
            "TurboQuant key codec mode: 'mse' (default) or 'prod' (MSE coarse + "
            "1-bit QJL residual; higher attention fidelity at ~equal storage)."
        ),
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        default=DEFAULT_KV_GROUP_SIZE,
        help="Group size for uniform KV cache quantization.",
    )
    parser.add_argument(
        "--max-kv-size",
        type=int,
        default=None,
        help="Maximum KV cache size in tokens.",
    )
    parser.add_argument(
        "--kv-prealloc-tokens",
        type=int,
        default=None,
        help="Pre-allocate every KV cache to this fixed token floor on first fill "
        "(no mid-generation realloc). Must be <= --max-kv-size.",
    )
    parser.add_argument(
        "--quantized-kv-start",
        type=int,
        default=DEFAULT_QUANTIZED_KV_START,
        help="Start index for quantized KV cache.",
    )
    parser.add_argument(
        "--cache-limit-gb",
        type=float,
        default=None,
        help=(
            "Cap MLX's Metal buffer-reuse pool (get_cache_memory) at this many GB. "
            "Bounds RSS to ~= active_peak + cache_limit_gb instead of letting the pool "
            "grow toward physical RAM during long-context prefill. Should be >= one "
            "attention layer's score tensor at your max context (~6 GB for <=128K, "
            "~10 GB for 256K). Default: unset (MLX default ~= device size)."
        ),
    )
    parser.add_argument(
        "--memory-limit-frac",
        type=float,
        default=None,
        help=(
            "Set MLX's total-memory limit to this fraction of physical RAM (capped at "
            "the Metal recommended working-set size). MLX evicts the buffer pool before "
            "crossing it, preventing OS swap. e.g. 0.85. Default: unset."
        ),
    )
    parser.add_argument(
        "--expert-cache-gb",
        type=float,
        default=None,
        help="For an mlx_vlm.moe_offload checkpoint, bound the resident routed-"
        "expert set to this many GB (default: 70%% of the GPU's recommended "
        "working set). Ignored for a normal, non-offloaded checkpoint.",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default=None,
        help=(
            "Speculative drafter path or HF id. Qwen3.5/3.6/3.8 checkpoints "
            "with bundled MTP weights can use the same path as --model."
        ),
    )
    parser.add_argument(
        "--draft-kind",
        type=str,
        default=None,
        choices=["dflash", "eagle3", "mtp", "suffix"],
        help="Drafter family -- 'dflash', 'eagle3', 'mtp' (native/assistant MTP), or "
        "'suffix' (drafter-free n-gram / prompt-lookup; needs no --draft-model). "
        "Default: auto-detected from the drafter's HF model_type.",
    )
    parser.add_argument(
        "--draft-block-size",
        type=int,
        default=None,
        help="Override the drafter's configured block size. For "
        "--draft-kind suffix, the maximum draft (proposal) length.",
    )
    parser.add_argument(
        "--suffix-min-match",
        type=int,
        default=None,
        help="Drafter-free suffix decoding: minimum n-gram match length "
        "(--draft-kind suffix). Default: 2.",
    )
    parser.add_argument(
        "--draft-cooldown",
        type=int,
        default=None,
        help="Drafter-free suffix decoding: after N consecutive 0-accept "
        "rounds, pause proposing for a growing window (then probe). "
        "Default: off.",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=None,
        help=(
            "Maximum number of sequences decoded concurrently in the continuous "
            "batch. Requests beyond this wait in the queue (backpressure), bounding "
            "peak memory. Default: unbounded. Maps to MLX_VLM_MAX_NUM_SEQS."
        ),
    )
    parser.add_argument(
        "--top-logprobs-k",
        type=int,
        default=None,
        help=(
            "Server-side cap for per-token top_logprobs (0-20, default 0 = "
            "disabled). Maps to the TOP_LOGPROBS_K env var."
        ),
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help=(
            "Optional bearer token required for inference, model discovery, and "
            "management endpoints. "
            "Maps to the MLX_VLM_SERVER_API_KEY env var."
        ),
    )
    # Fork (M87 s1): the serial text APC policy's two knobs.
    parser.add_argument(
        "--apc-max-hot",
        type=str,
        default=None,
        help=(
            "Serial text APC: the most writable (hot) chat slots kept at their "
            "preallocated floor (integer >= 1, default 2). Maps to the "
            "MLX_VLM_APC_MAX_HOT env var."
        ),
    )
    parser.add_argument(
        "--apc-memory-limit-gb",
        type=str,
        default=None,
        help=(
            "Serial text APC: the memory threshold (GB, binary) for weights, hot "
            "slots, the warm store and the working set. Default: the device's "
            "recommended working set. Maps to the MLX_VLM_APC_MEMORY_LIMIT_GB env var."
        ),
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        default=False,
        help="Enable auto-reload for development.",
    )
    parser.add_argument(
        "--cache-session-max",
        type=int,
        default=_env_int("MLX_VLM_CACHE_SESSION_MAX", 8),
        help=(
            "Maximum number of per-chat PromptCacheState sessions retained "
            "concurrently. Used for prefix-cache reuse across turns and "
            "DeltaNet snapshot rewind on hybrid models. LRU eviction at this "
            "cap. Set to 0 to disable per-chat caching entirely. Env fallback: "
            "MLX_VLM_CACHE_SESSION_MAX. Default: 8."
        ),
    )
    parser.add_argument(
        "--cache-chat-id-header",
        type=str,
        default=os.environ.get("MLX_VLM_CACHE_CHAT_ID_HEADER", "X-MLX-VLM-Chat-Id"),
        help=(
            "HTTP header name carrying the chat_id used to key per-chat "
            "PromptCacheState. Falls back to body fields chat_id / "
            "metadata.chat_id if the header is absent. Env fallback: "
            "MLX_VLM_CACHE_CHAT_ID_HEADER. Default: X-MLX-VLM-Chat-Id."
        ),
    )
    parser.add_argument(
        "--cache-anon-sessions",
        type=str,
        default=_env_choice("MLX_VLM_CACHE_ANON_SESSIONS", "on", ["on", "off"]),
        choices=["on", "off"],
        help=(
            "Route requests that arrive without an explicit chat_id to the "
            "per-chat session whose stored turn-hash chain shares the longest "
            "prefix with this request. Default: on. Turn off in multi-user "
            "deployments where cache-hit timing could be a side-channel. Env "
            "fallback: MLX_VLM_CACHE_ANON_SESSIONS."
        ),
    )
    parser.add_argument(
        "--cache-session-shrink",
        type=str,
        default=_env_choice("MLX_VLM_SESSION_SHRINK_ON_RETIRE", "off", ["on", "off"]),
        choices=["on", "off"],
        help=(
            "D6: after each turn, shrink that session's KV cache back down "
            "to its actual used length (releasing any kv_prealloc_tokens "
            "floor) instead of leaving it floored while idle in the LRU "
            "pool. The floor re-applies lazily (one clean realloc+copy, no "
            "growth-during-generation) the next time the session is used. "
            "Default: off (no behavior change). Env fallback: "
            "MLX_VLM_SESSION_SHRINK_ON_RETIRE."
        ),
    )
    parser.add_argument(
        "--chat-compaction",
        type=str,
        # Fork: v0.7.6 sync. Accepts the env forms chat_compaction_enabled() accepts.
        default="on" if chat_compaction_enabled() else "off",
        choices=["on", "off"],
        help=(
            "Let /v1/chat/completions honour `context_management` (upstream's "
            "server-side conversation compaction). Default: off -- the field is "
            "ignored and over-long prompts take the soft clamp. Env fallback: "
            "MLX_VLM_CHAT_COMPACTION (1/on/true)."
        ),
    )
    parser.add_argument(
        "--cache-session-retain-prompt-end",
        type=str,
        default=_env_choice("MLX_VLM_SESSION_RETAIN_PROMPT_END", "on", ["on", "off"]),
        choices=["on", "off"],
        help=(
            "M48: on asymmetric-rendering (thinking) sessions retire the cache at "
            "PROMPT END plus the canonical assistant turn instead of before the "
            "latest user message, so the next request does not re-prefill its "
            "last user turn (pasted files, tool results). Default: on. Env "
            "fallback: MLX_VLM_SESSION_RETAIN_PROMPT_END."
        ),
    )
    parser.add_argument(
        "--cache-session-evict-headroom-frac",
        type=float,
        default=_env_float("MLX_VLM_SESSION_EVICT_HEADROOM_FRAC", 0.0),
        help=(
            "D6: in addition to --cache-session-max, evict the oldest idle "
            "session(s) whenever active MLX memory reaches this fraction of "
            "the recommended Metal working set (falls back to physical RAM "
            "if that isn't reported). Never evicts the session the current "
            "request is using. 0 disables this check (default). Env "
            "fallback: MLX_VLM_SESSION_EVICT_HEADROOM_FRAC."
        ),
    )
    parser.add_argument(
        "--deltanet-rewind",
        type=str,
        default=_env_choice("MLX_VLM_DELTANET_REWIND", "auto", ["on", "off", "auto"]),
        choices=["on", "off", "auto"],
        help=(
            "Hybrid-cache rewind master switch for models with non-trimmable "
            "layers (Qwen 3.5/3.6 GatedDeltaNet, Mamba-style, etc.). 'auto' and "
            "'on' enable the snapshot-restore path; 'off' forces full re-prefill "
            "on every hybrid-model rewind. Env fallback: MLX_VLM_DELTANET_REWIND. "
            "Default: auto."
        ),
    )
    parser.add_argument(
        "--deltanet-ring-size",
        type=int,
        default=_env_int("MLX_VLM_DELTANET_RING_SIZE", DEFAULT_RING_SIZE),
        help=(
            "Number of DeltaNet state snapshots retained per session (FIFO). "
            "Set to 0 to disable snapshots (forces full re-prefill on hybrid "
            "rewind). Env fallback: MLX_VLM_DELTANET_RING_SIZE. Default: 3."
        ),
    )
    parser.add_argument(  # Fork (M57)
        "--attention-policy",
        choices=["auto", "fused_v1"],
        default="auto",
        help="Fused-attention dispatch policy for native-KV full attention "
        "(qwen3_5 only). auto = unchanged behaviour. Env: MLX_VLM_ATTENTION_POLICY.",
    )
    parser.add_argument(  # Fork (M58)
        "--mtp-verify-scan",
        choices=["per_query", "joint_v1"],
        default="per_query",
        help="MTP verification scan for qwen3_5 native-KV blocks (requires "
        "--draft-kind mtp). per_query = unchanged. Env: MLX_VLM_MTP_VERIFY_SCAN.",
    )
    parser.add_argument(  # Fork (M58)
        "--mtp-verify-ab",
        action="store_true",
        help="Gate-1 instrument (requires --mtp-verify-scan joint_v1): compute both "
        "paths per block, serve the joint one, count bitwise mismatches.",
    )
    parser.add_argument(  # Fork (M72, M77)
        "--tq4-attention",
        choices=["off", "m72_v1", "m72_exact"],
        default="off",
        help="TQ4 production attention mode for qwen3_5 TurboQuant 4 caches (requires "
        "--kv-bits 4 --kv-quant-scheme turboquant --attention-policy fused_v1; "
        "with --draft-kind mtp also --mtp-verify-scan joint_v1; with no drafter "
        "the verify scan must be absent (per_query)). off = unchanged. "
        "Env: MLX_VLM_TQ4_ATTENTION.",
    )
    parser.add_argument(  # Fork (M86 W4)
        "--tq4-exact-verify-below",
        type=str,
        default="off",
        metavar="T",
        help="Verify gate for --tq4-attention m72_v1 with --draft-kind mtp: verify blocks whose "
        "first query length is below T route as m72_exact, the rest as m72_v1. A positive "
        "integer below --max-kv-size; validated at model load. off = unchanged. "
        "Env: MLX_VLM_TQ4_EXACT_VERIFY_BELOW (always written).",
    )
    parser.add_argument(  # Fork (M57)
        "--lazy-prompt-embeddings",
        action="store_true",
        help="Embed text-only prefill chunks from token ids instead of "
        "materialising the whole prompt's embeddings (qwen3_5 only). Default off.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level. Env: MLX_VLM_LOG_LEVEL (default: INFO).",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Log output destination. Use '<stdout>' for stdout, or a file path. "
        "Env: MLX_VLM_LOG_FILE (default: <stdout>).",
    )
    args = parser.parse_args()
    if args.distributed_config or args.distributed_worker:
        if args.reload:
            parser.error("Distributed serving does not support --reload")
        if not (args.api_key or os.environ.get("MLX_VLM_SERVER_API_KEY")):
            parser.error(
                "Distributed serving requires --api-key or MLX_VLM_SERVER_API_KEY"
            )
    if args.distributed_worker:
        if not args.distributed_model_dir or not os.path.isabs(
            args.distributed_model_dir
        ):
            parser.error(
                "--distributed-worker requires an absolute --distributed-model-dir"
            )
        if any(
            (
                args.model,
                args.adapter_path,
                args.draft_model,
                args.image_model,
                args.mesh_model,
                args.tts_model,
                args.stt_model,
                args.embedding_model,
                args.decision_model,
                args.reranker_model,
            )
        ):
            parser.error(
                "Distributed workers load coordinator-staged models on demand; configure drafts through /v1/cluster/start instead of worker CLI flags"
            )
        if any(
            name.startswith("MLX_VLM_PRELOAD_") for name in os.environ
        ) or os.environ.get("MLX_VLM_DRAFT_MODEL"):
            parser.error(
                "Remove model preload/draft environment settings from distributed workers"
            )
        try:
            worker_limit = int(
                args.max_num_seqs
                if args.max_num_seqs is not None
                else os.environ.get("MLX_VLM_MAX_NUM_SEQS", "4")
            )
            if worker_limit < 1:
                raise ValueError
        except ValueError:
            parser.error(
                "Distributed workers require a positive --max-num-seqs / MLX_VLM_MAX_NUM_SEQS"
            )
    if args.mtp_verify_ab and args.mtp_verify_scan != "joint_v1":  # Fork (M58)
        parser.error("--mtp-verify-ab requires --mtp-verify-scan joint_v1")

    # Configure logging — CLI args override env vars, env vars override defaults
    log_level_str = args.log_level or os.environ.get("MLX_VLM_LOG_LEVEL", "INFO")
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    log_file = args.log_file or os.environ.get("MLX_VLM_LOG_FILE", "<stdout>")

    log_kwargs = {
        "level": log_level,
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    }
    if log_file == "<stdout>":
        log_kwargs["stream"] = sys.stdout
    else:
        log_kwargs["filename"] = log_file

    logging.basicConfig(**log_kwargs)
    # Set level on the base logger so all mlx_vlm.* loggers inherit it
    logging.getLogger(_LOG_NAME).setLevel(log_level)
    logger.setLevel(log_level)

    _apply_mlx_memory_limits(
        args.cache_limit_gb,
        args.memory_limit_frac,
        model_path=args.model,
        max_kv_size=args.max_kv_size,
        prefill_step=args.prefill_step_size or DEFAULT_PREFILL_STEP_SIZE,
        policy=_resolve_attention_policy(args.attention_policy),  # Fork (M57)
    )

    try:
        GenerationArguments(min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    except ValueError as exc:
        parser.error(str(exc))
    # Fork (M87 s1): when the serial APC path is requested, malformed serial APC
    # knobs refuse at load, naming the flag; other serving modes ignore them.
    from ..apc_serial import (
        MAX_HOT_ENV,
        MEMORY_LIMIT_ENV,
        APCSerialConfigError,
        parse_max_hot,
        parse_memory_limit_gb,
        serial_policy_requested,
    )

    # A distributed worker runs with APC off (set below).
    validate_serial = serial_policy_requested() and not getattr(
        args, "distributed_worker", False
    )
    try:
        if args.apc_max_hot is not None:
            if validate_serial:
                parse_max_hot(args.apc_max_hot, "--apc-max-hot")
            os.environ[MAX_HOT_ENV] = str(args.apc_max_hot).strip()
        if args.apc_memory_limit_gb is not None:
            if validate_serial:
                parse_memory_limit_gb(args.apc_memory_limit_gb, "--apc-memory-limit-gb")
            os.environ[MEMORY_LIMIT_ENV] = str(args.apc_memory_limit_gb).strip()
    except APCSerialConfigError as exc:
        parser.error(str(exc))
    if args.min_pixels is not None:
        os.environ["MLX_VLM_MIN_PIXELS"] = str(args.min_pixels)
    if args.max_pixels is not None:
        os.environ["MLX_VLM_MAX_PIXELS"] = str(args.max_pixels)
    if args.trust_remote_code:
        os.environ["MLX_TRUST_REMOTE_CODE"] = "true"
    if args.model:
        os.environ["MLX_VLM_PRELOAD_MODEL"] = args.model
        if args.adapter_path:
            os.environ["MLX_VLM_PRELOAD_ADAPTER"] = args.adapter_path
    if args.image_model:
        os.environ["MLX_VLM_PRELOAD_IMAGE_MODEL"] = args.image_model
    if args.mesh_model:
        os.environ["MLX_VLM_PRELOAD_MESH_MODEL"] = args.mesh_model
    if args.tts_model:
        os.environ["MLX_VLM_PRELOAD_TTS_MODEL"] = args.tts_model
    if args.stt_model:
        os.environ["MLX_VLM_PRELOAD_STT_MODEL"] = args.stt_model
    if args.embedding_model:
        os.environ["MLX_VLM_PRELOAD_EMBEDDING_MODEL"] = args.embedding_model
    os.environ["MLX_VLM_EMBEDDING_IMAGE_BATCH_SIZE"] = str(
        args.embedding_image_batch_size
    )
    if args.decision_model:
        os.environ["MLX_VLM_PRELOAD_DECISION_MODEL"] = args.decision_model
    if args.reranker_model:
        os.environ["MLX_VLM_PRELOAD_RERANKER_MODEL"] = args.reranker_model
    if args.model_dir is not None:
        os.environ[MODEL_PATHS_ENV] = os.pathsep.join(
            os.path.abspath(os.path.expanduser(path)) for path in args.model_dir
        )
    os.environ["MLX_VLM_VISION_CACHE_SIZE"] = str(args.vision_cache_size)
    if args.draft_model:
        os.environ["MLX_VLM_DRAFT_MODEL"] = args.draft_model
    # draft_kind/draft_block_size are set unconditionally (not gated on
    # draft_model) so drafter-free suffix decoding (no model path, just the
    # n-gram knobs) can also configure itself here.
    if args.draft_kind is not None:
        os.environ["MLX_VLM_DRAFT_KIND"] = args.draft_kind
    if args.draft_block_size is not None:
        os.environ["MLX_VLM_DRAFT_BLOCK_SIZE"] = str(args.draft_block_size)
    if args.suffix_min_match is not None:
        os.environ["MLX_VLM_SUFFIX_MIN_MATCH"] = str(args.suffix_min_match)
    if args.draft_cooldown is not None:
        os.environ["MLX_VLM_DRAFT_COOLDOWN"] = str(args.draft_cooldown)
    if args.max_num_seqs is not None:
        os.environ["MLX_VLM_MAX_NUM_SEQS"] = str(args.max_num_seqs)
    if args.prefill_step_size:
        os.environ["PREFILL_STEP_SIZE"] = str(args.prefill_step_size)
    _configure_moe_expand(args.moe_expand)
    # Fork (M57): always written (like moe_expand) so a stale export cannot leak.
    os.environ["MLX_VLM_ATTENTION_POLICY"] = args.attention_policy
    os.environ["MLX_VLM_MTP_VERIFY_SCAN"] = args.mtp_verify_scan  # Fork (M58)
    os.environ["MLX_VLM_MTP_VERIFY_AB"] = "1" if args.mtp_verify_ab else "0"
    os.environ["MLX_VLM_TQ4_ATTENTION"] = args.tq4_attention  # Fork (M72)
    # Fork (M86 W4): always written ("off" when absent) so a stale export cannot gate a worker.
    os.environ["MLX_VLM_TQ4_EXACT_VERIFY_BELOW"] = args.tq4_exact_verify_below
    os.environ["MLX_VLM_LAZY_PROMPT_EMBEDDINGS"] = (
        "1" if args.lazy_prompt_embeddings else "0"
    )
    os.environ["MLX_VLM_LOG_PROGRESS_INTERVAL"] = str(args.log_progress_interval)
    os.environ["MLX_VLM_MAX_TOKENS"] = str(args.max_tokens)
    os.environ["MLX_VLM_ENABLE_THINKING"] = "1" if args.enable_thinking else "0"
    if args.thinking_budget is not None:
        os.environ["MLX_VLM_THINKING_BUDGET"] = str(args.thinking_budget)
    if args.thinking_start_token is not None:
        os.environ["MLX_VLM_THINKING_START_TOKEN"] = args.thinking_start_token
    if args.thinking_end_token is not None:
        os.environ["MLX_VLM_THINKING_END_TOKEN"] = args.thinking_end_token
    if args.generation_defaults is not None:
        os.environ["MLX_VLM_GENERATION_DEFAULTS"] = args.generation_defaults
        # Fail loud and fast at startup (not per-request) on invalid JSON / unknown keys.
        get_server_generation_defaults()
    # Fork: typical_p != 1 changes sampling and only --generation-defaults can set a
    # server-wide value; log the effective one so a stray default is visible.
    _defaults = get_server_generation_defaults()
    logger.info(
        "Effective sampling default: typical_p=%s (%s)",
        _defaults.get("typical_p", 1.0),
        "--generation-defaults" if "typical_p" in _defaults else "default",
    )
    os.environ[CHAT_COMPACTION_ENV] = (
        args.chat_compaction
    )  # Fork: chat compaction switch
    if args.kv_bits is not None:
        os.environ["KV_BITS"] = str(args.kv_bits)
    if args.kv_key_bits is not None:
        os.environ["KV_KEY_BITS"] = str(args.kv_key_bits)
    if args.kv_value_bits is not None:
        os.environ["KV_VALUE_BITS"] = str(args.kv_value_bits)
    if args.kv_key_scheme is not None:
        os.environ["KV_KEY_SCHEME"] = args.kv_key_scheme
    if args.kv_value_scheme is not None:
        os.environ["KV_VALUE_SCHEME"] = args.kv_value_scheme
    os.environ["KV_GROUP_SIZE"] = str(args.kv_group_size)
    os.environ["KV_QUANT_SCHEME"] = args.kv_quant_scheme
    os.environ["TQ_KV_QUANT_MODE"] = args.kv_quant_mode
    if args.max_kv_size is not None:
        os.environ["MAX_KV_SIZE"] = str(args.max_kv_size)
    validate_kv_prealloc_tokens(args.kv_prealloc_tokens, args.max_kv_size)
    if args.kv_prealloc_tokens is not None:
        os.environ["KV_PREALLOC_TOKENS"] = str(args.kv_prealloc_tokens)
    os.environ["QUANTIZED_KV_START"] = str(args.quantized_kv_start)
    if args.expert_cache_gb is not None:
        os.environ["EXPERT_CACHE_GB"] = str(args.expert_cache_gb)
    if args.top_logprobs_k is not None:
        os.environ["TOP_LOGPROBS_K"] = str(args.top_logprobs_k)
    if args.api_key:
        os.environ["MLX_VLM_SERVER_API_KEY"] = args.api_key

    if args.distributed_config:
        from .distributed import ClusterConfig, Coordinator

        try:
            runtime.distributed_coordinator = Coordinator(
                ClusterConfig.read(args.distributed_config)
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Invalid distributed configuration: {exc}")
    elif args.distributed_worker:
        from huggingface_hub import constants as hub_constants

        from .distributed import DistributedWorker

        # Admission is synchronized across ranks by the native generation thread.
        os.environ.setdefault("MLX_VLM_MAX_NUM_SEQS", "4")
        os.environ["APC_ENABLED"] = "0"
        os.environ["APC_DISK_ENABLED"] = "0"
        os.environ["MLX_VLM_VISION_CACHE_SIZE"] = "0"
        os.environ["HF_HUB_OFFLINE"] = "1"
        # Hub has already been imported by the server; update its cached flag too.
        hub_constants.HF_HUB_OFFLINE = True
        runtime.distributed_worker = DistributedWorker(
            args.distributed_backend, args.distributed_model_dir
        )

    # Publish per-chat / DeltaNet config to the session manager. argparse has
    # already resolved the CLI-arg > env-var > default precedence chain.
    _configure_session_manager(
        deltanet_ring_size=max(0, int(args.deltanet_ring_size)),
        deltanet_rewind_enabled=args.deltanet_rewind.lower() != "off",
        session_cache_max=max(0, int(args.cache_session_max)),
        chat_id_header=args.cache_chat_id_header,
        cache_anon_sessions=args.cache_anon_sessions.lower() != "off",
        session_shrink_on_retire=args.cache_session_shrink.lower() != "off",
        session_retain_prompt_end=args.cache_session_retain_prompt_end.lower() != "off",
        session_evict_headroom_frac=max(
            0.0, float(args.cache_session_evict_headroom_frac)
        ),
    )
    logger.info(
        "Per-chat cache: explicit-chat-id %s, anonymous hash-chain matching %s, "
        "shrink-on-retire %s, headroom-eviction %s",
        "enabled" if args.cache_session_max > 0 else "disabled",
        (
            "enabled"
            if args.cache_anon_sessions.lower() != "off" and args.cache_session_max > 0
            else "disabled"
        ),
        "enabled" if args.cache_session_shrink.lower() != "off" else "disabled",
        (
            f"enabled ({args.cache_session_evict_headroom_frac:.2f})"
            if args.cache_session_evict_headroom_frac > 0
            else "disabled"
        ),
    )

    logger.debug("Command-line arguments: %s", args)
    logger.info("Starting MLX VLM Server")
    logger.info("Host: %s, Port: %s", args.host, args.port)
    logger.info("Model: %s, Adapter: %s", args.model, args.adapter_path)

    # The runtime was imported before CLI flags populated the environment.
    # Capture the final startup values for live settings and replace/reset.
    runtime.config = RuntimeConfig.from_env()
    uvicorn.run(
        "mlx_vlm.server:app",
        host=args.host,
        port=args.port,
        workers=1,
        reload=args.reload,
        server_header=False,
    )
