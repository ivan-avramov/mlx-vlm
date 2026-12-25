import argparse
import codecs
import inspect
import json
import logging
import os  # Fork: MLX_VLM_LOG_NAME override on the logger below (5e9b9503)
import sys
import time
from collections.abc import Sequence
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from transformers import PreTrainedTokenizer

from .. import apc as _apc
from .. import apc_admission as _apc_admission  # Fork (M87 s2): towers' charge
from .. import apc_serial as _apc_serial  # Fork (M87 s2): media identity
from .._generation_stream import on_generation_stream
from ..apc_adapters import (
    cache_memory_components,  # Fork: measure cold-prefix storage before allocation.
)
from ..apc_serial import (
    process_peak_memory_gb as _process_peak_memory_gb,  # Fork (M87 s1): the process high-water accumulator
)
from ..kv_quant import from_legacy as kv_quant_from_legacy
from ..kv_quant import kv_bits_for_model
from ..models import cache
from ..prompt_utils import (  # Fork: all but apply_chat_template are fork-only (1c3f1e50, 7e3477b0) — the THINKING_FORMATS registry
    USER_TURN_OPEN_MARKERS,
    apply_chat_template,
    cached_special_token_encode,
    detect_thinking_format,
    prompt_is_inside_thinking,
)
from ..speculative.utils import format_speculative_stats
from ..tokenizer_utils import make_streaming_detokenizer
from ..utils import (
    StoppingCriteria,
    ThinkingBudgetCriteria,
    load,
    prepare_inputs,
    should_add_special_tokens,
)
from ..vision_cache import processed_image_key
from .audio import generate_audio
from .common import (  # Fork: the snapshot-ring helpers (_capture/_restore_*, _rotating_rewind_safe, _has_non_trimmable) and _get_generation_stream are fork-only; they replace upstream's _prefix_cache_trim_amount/_cache_fully_retained
    DEFAULT_DIFFUSION_MAX_DENOISING_STEPS,
    DEFAULT_DIFFUSION_MIN_CANVAS_LENGTH,
    DEFAULT_KV_GROUP_SIZE,
    DEFAULT_KV_QUANT_SCHEME,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_P,
    DEFAULT_PREFILL_STEP_SIZE,
    DEFAULT_QUANTIZED_KV_START,
    DEFAULT_REPETITION_CONTEXT_SIZE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    GenerationResult,
    _capture_rotating_layers_for_snapshot,
    _compute_anchor_before_latest_user_offset,
    _get_generation_stream,
    _has_non_trimmable,
    _is_rotating_kv_layer,
    _restore_arrays_layers_from_snapshots,
    _restore_deltanet_state,
    _restore_rotating_layers_from_snapshots,
    _retire_asymmetric_session,
    _rotating_rewind_safe,
    _trim_cache,
    resolve_sampling_defaults,
    session_retain_prompt_end,
    text_offset_in_positions,
    wired_limit,
)
from .image import DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_TASK, run_image_generation_cli
from .three_d import run_3d_generation_cli
from .video_generation import DEFAULT_VIDEO_STEPS, run_video_generation_cli

# Fork: MLX_VLM_LOG_NAME (5e9b9503) so an embedding host can re-root the logger
# tree; upstream hardcodes "mlx_vlm.generate". Same name when the var is unset.
logger = logging.getLogger(f"{os.environ.get('MLX_VLM_LOG_NAME', 'mlx_vlm')}.generate")


def _video_sampling(args):
    """The frame-sampling overrides the user actually set."""
    from ..utils import VideoSampling

    return VideoSampling(
        fps=args.fps,
        nframes=getattr(args, "video_num_frames", None),
        min_frames=getattr(args, "video_min_frames", None),
        max_frames=getattr(args, "video_max_frames", None),
    )


def _video_sampling_kwargs(args) -> dict:
    """``_video_sampling`` flattened for generate()'s keyword interface."""
    from dataclasses import asdict

    return {k: v for k, v in asdict(_video_sampling(args)).items() if v is not None}


def _enable_verbose_logging() -> None:
    """Surface mlx_vlm's INFO records, such as how a video got sampled."""
    package_logger = logging.getLogger("mlx_vlm")
    if not any(
        getattr(handler, "_mlx_vlm_verbose", False)
        for handler in package_logger.handlers
    ):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._mlx_vlm_verbose = True
        package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)


DEFAULT_MODEL_PATH = "mlx-community/nanoLLaVA-1.5-8bit"
DEFAULT_IMAGE = None
DEFAULT_AUDIO = None
DEFAULT_VIDEO = None
DEFAULT_PROMPT = "What are these?"
DEFAULT_SEED = 0
DEFAULT_THINKING_START_TOKEN = "<think>"
DEFAULT_THINKING_END_TOKEN = "</think>"


def parse_arguments():
    # Fork: PURE ADDITIONS to upstream's parser — 23 added lines, 0 removed. The
    # "suffix" choice on --draft-kind plus --suffix-min-match and --draft-cooldown
    # (863441c9, drafter-free n-gram speculation, which upstream does not have), and
    # the --draft-block-size help text extended to describe its meaning for that
    # kind. Every other flag here is upstream's, byte-identical.
    parser = argparse.ArgumentParser(
        description="Generate text, images, video, audio, or 3D with a supported model."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="The path to the local model directory or Hugging Face repo.",
    )
    parser.add_argument(
        "--output-modality",
        type=str,
        choices=("text", "image", "video", "audio", "3d"),
        default="text",
        help=(
            "Generate text with a VLM, an image with a supported image model, "
            "a video, speech with an omni model, or 3D Gaussian splats from an image."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for image, video, audio (.wav), or 3D (.ply) generation.",
    )
    parser.add_argument(
        "--ref-audio",
        type=str,
        default=None,
        help="Reference voice audio for --output-modality audio.",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=("generate", "edit"),
        default=DEFAULT_IMAGE_TASK,
        help="Image task to run when --output-modality image is selected.",
    )
    parser.add_argument(
        "--size",
        type=str,
        default=None,
        help=(
            "Output size as WIDTHxHEIGHT. Image generation defaults to "
            f"{DEFAULT_IMAGE_SIZE}; image editing defaults to the first reference "
            "image size, and video uses the model default when omitted."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=(
            "Number of inference steps. Uses the model default for images and 3D "
            f"and {DEFAULT_VIDEO_STEPS} for videos when omitted."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "PRNG seed for reproducible sampling and diffusion canvas init. "
            "Image and video generation default to a random 32-bit seed."
        ),
    )
    parser.add_argument(
        "--workflow",
        choices=("t2va", "fl2va", "ref2va"),
        default=None,
        help=(
            "Video-generation workflow. Inferred from --image/--last-image or "
            "--reference when omitted."
        ),
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=None,
        help="Requested number of generated video frames.",
    )
    parser.add_argument(
        "--last-image",
        type=str,
        default=None,
        help="Last-frame conditioning image for FL2VA video generation.",
    )
    parser.add_argument(
        "--reference",
        action="append",
        default=None,
        metavar="KIND=PATH",
        help=(
            "Ordered Ref2VA reference; KIND is image, video, or audio. Repeat "
            "the argument to preserve semantic reference order."
        ),
    )
    parser.add_argument(
        "--guidance",
        type=float,
        default=None,
        help="Classifier-free guidance for image generation/editing or 3D generation.",
    )
    parser.add_argument(
        "--prompt-expansion-model",
        type=str,
        default=None,
        help=(
            "Prompt expansion model path or Hugging Face repo. Overrides the "
            "Flux3 or MiniMax-H3-Image upsampler, or enables Ideogram 4 JSON caption expansion."
        ),
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="The path to the adapter weights.",
    )
    parser.add_argument(
        "--image",
        type=str,
        nargs="+",
        default=DEFAULT_IMAGE,
        help="URL or path of the image to process.",
    )
    parser.add_argument(
        "--audio",
        type=str,
        nargs="+",
        default=DEFAULT_AUDIO,
        help="URL or path of the audio to process.",
    )
    parser.add_argument(
        "--video",
        type=str,
        nargs="+",
        default=DEFAULT_VIDEO,
        help="URL or path of the video to process.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=2.0,
        help="Frames-per-second to sample from --video.",
    )
    parser.add_argument(
        "--video-num-frames",
        type=int,
        default=None,
        help="Exact number of frames to sample from --video, overriding --fps.",
    )
    parser.add_argument(
        "--video-min-frames",
        type=int,
        default=None,
        help="Lower bound on the frames sampled from --video.",
    )
    parser.add_argument(
        "--video-max-frames",
        type=int,
        default=None,
        help="Upper bound on the frames taken from --video. Falls back to 16 "
        "for processors without native video support, which are sent evenly "
        "re-sampled stills instead.",
    )
    parser.add_argument(
        "--resize-shape",
        type=int,
        nargs="+",
        default=None,
        help="Resize shape for the image.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        nargs="+",
        default=DEFAULT_PROMPT,
        help="Message to be processed by the model.",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="System message for the model.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--max-denoising-steps",
        type=int,
        default=None,
        help=(
            "Maximum denoising steps for diffusion generation. "
            "Default: the checkpoint's generation config (typically "
            f"{DEFAULT_DIFFUSION_MAX_DENOISING_STEPS}). Adaptive stopping "
            "usually converges canvases earlier; set lower to hard-cap "
            "throughput."
        ),
    )
    parser.add_argument(
        "--block-length",
        type=int,
        default=None,
        help="Block length for diffusion text generation.",
    )
    parser.add_argument(
        "--num-to-transfer",
        type=int,
        default=None,
        help="Target number of masked tokens to transfer per diffusion denoising step.",
    )
    parser.add_argument(
        "--max-transfer-per-step",
        type=int,
        default=None,
        help="Maximum confident masked tokens to transfer per denoising step.",
    )
    parser.add_argument(
        "--editing-threshold",
        type=float,
        default=None,
        help="Confidence threshold for diffusion post-fill token edits.",
    )
    parser.add_argument(
        "--max-post-steps",
        type=int,
        default=None,
        help="Maximum diffusion post-fill editing steps per block.",
    )
    parser.add_argument(
        "--stability-steps",
        type=int,
        default=None,
        help="Stop post-fill refinement after this many stable no-edit steps.",
    )
    parser.add_argument(
        "--diffusion-full-canvas",
        action="store_true",
        help=(
            "Use the checkpoint canvas length for diffusion generation even when "
            "--max-tokens requests a partial block."
        ),
    )
    parser.add_argument(
        "--diffusion-min-canvas-length",
        type=int,
        default=None,
        help=(
            "Minimum active canvas length for diffusion partial blocks. "
            f"Default: {DEFAULT_DIFFUSION_MIN_CANVAS_LENGTH}."
        ),
    )
    parser.add_argument(
        "--diffusion-max-canvas-length",
        type=int,
        default=None,
        help=(
            "Maximum active canvas length for diffusion generation. Default: the "
            "checkpoint canvas length; set lower to trade quality for "
            "throughput."
        ),
    )
    parser.add_argument(
        "--diffusion-sampler",
        choices=["entropy-bound", "confidence-threshold"],
        default="confidence-threshold",
        help=(
            "Canvas update sampler for diffusion generation. Use entropy-bound "
            "for reference-style denoising; confidence-threshold is faster for "
            "quantized block-diffusion checkpoints."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Token probability threshold for diffusion confidence transfer. "
            f"Default: {DEFAULT_DIFFUSION_CONFIDENCE_THRESHOLD:g} for "
            "confidence-threshold sampling; "
            "masked-diffusion models use their checkpoint reference defaults."
        ),
    )
    parser.add_argument(
        "--min-threshold",
        type=float,
        default=None,
        help="Lowest token probability threshold for masked diffusion transfer.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Temperature for sampling. Defaults to the checkpoint setting, "
        f"or {DEFAULT_TEMPERATURE} if unset. Zero is greedy; positive values below "
        "0.01 are clamped to 0.01.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling: keep the smallest set of tokens whose "
        "probabilities sum to this. 1.0 disables it. Defaults to the checkpoint "
        f"setting, or {DEFAULT_TOP_P} if unset.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Keep only the k most probable tokens. 0 disables it. Defaults "
        f"to the checkpoint setting, or {DEFAULT_TOP_K} if unset.",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=DEFAULT_MIN_P,
        help="Drop tokens whose probability is below this fraction of the "
        "most probable token's. 0 disables it.",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Penalty factor for previously generated tokens.",
    )
    parser.add_argument(
        "--repetition-context-size",
        type=int,
        default=DEFAULT_REPETITION_CONTEXT_SIZE,
        help="Number of recent generated tokens used for repetition penalty.",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=None,
        help="Additive penalty for tokens that already appeared.",
    )
    parser.add_argument(
        "--presence-context-size",
        type=int,
        default=DEFAULT_REPETITION_CONTEXT_SIZE,
        help="Number of recent generated tokens used for presence penalty.",
    )
    parser.add_argument(
        "--frequency-penalty",
        type=float,
        default=None,
        help="Additive penalty scaled by token frequency.",
    )
    parser.add_argument(
        "--frequency-context-size",
        type=int,
        default=DEFAULT_REPETITION_CONTEXT_SIZE,
        help="Number of recent generated tokens used for frequency penalty.",
    )
    parser.add_argument("--chat", action="store_true", help="Chat in multi-turn style.")
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable detailed output and progress bars. By default only the final "
            "result is printed."
        ),
    )
    parser.add_argument(
        "--eos-tokens",
        type=str,
        nargs="+",
        default=None,
        help="EOS tokens to add to the tokenizer.",
    )
    parser.add_argument(
        "--max-kv-size",
        type=int,
        default=None,
        help="Maximum KV size for the prompt cache.",
    )
    parser.add_argument(
        "--kv-bits",
        type=float,
        default=None,
        help="Number of bits to quantize the KV cache to.",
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
        help="KV cache quantization backend. Fractional --kv-bits values use "
        "TurboQuant automatically.",
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        default=DEFAULT_KV_GROUP_SIZE,
        help="Group size for uniform KV cache quantization.",
    )
    parser.add_argument(
        "--quantized-kv-start",
        type=int,
        default=DEFAULT_QUANTIZED_KV_START,
        help="Start index for the quantized KV cache.",
    )
    parser.add_argument(
        "--skip-special-tokens",
        action="store_true",
        help="Skip special tokens in the detokenizer.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force download the model from Hugging Face.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="The specific model version to use (branch, tag, commit).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code when loading the model.",
    )
    parser.add_argument(
        "--quantize-activations",
        "-qa",
        action="store_true",
        help="Enable activation quantization for QQLinear layers. "
        "Only supported for models quantized with 'nvfp4' or 'mxfp8' modes.",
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
        "--processor-kwargs",
        type=json.loads,
        default={},
        help="Extra processor kwargs as JSON. "
        'Example: --processor-kwargs \'{"cropping": false, "max_patches": 3}\'',
    )
    parser.add_argument(
        "--gen-kwargs",
        type=json.loads,
        default={},
        help="Extra generation kwargs as JSON. "
        "Example: --gen-kwargs '{\"custom_arg\": true}'",
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=DEFAULT_PREFILL_STEP_SIZE,
        help="Number of tokens to process per prefill step. "
        "Lower values reduce peak memory usage but may be slower. "
        "Try 512 or 256 if you hit GPU memory errors during prefill.",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default=None,
        help="Speculative drafter path or HF id. Qwen3.5/3.6/3.8 and Nemotron checkpoints "
        "with bundled MTP weights can use the same path as --model.",
    )
    parser.add_argument(
        "--draft-kind",
        type=str,
        default=None,
        choices=["dflash", "eagle3", "mtp", "suffix"],
        help="Drafter family. Supported: 'dflash' (Qwen3.5 DFlash), "
        "'eagle3' (Speculators/SGLang EAGLE-3), "
        "'mtp' (native Multi-Token Prediction / Assistant model), "
        "'suffix' (drafter-free n-gram / prompt-lookup; no --draft-model). "
        "Default: auto-detected from the drafter's HF model_type.",
    )
    parser.add_argument(
        "--draft-block-size",
        type=int,
        default=None,
        help="Override the drafter's configured block size. For "
        "--draft-kind suffix, this is the maximum draft (proposal) length.",
    )
    parser.add_argument(
        "--suffix-min-match",
        type=int,
        default=2,
        help="Minimum n-gram match length for drafter-free suffix decoding "
        "(--draft-kind suffix). Default: 2.",
    )
    parser.add_argument(
        "--draft-cooldown",
        type=int,
        default=None,
        help="For --draft-kind suffix: after N consecutive 0-accept verify "
        "rounds, pause proposing for a growing window (then probe). Avoids "
        "wasted verifies on novel text. Default: off (always propose).",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable thinking in the chat template. When omitted, "
            "use the model's template default. Templates that use thinking_mode "
            "receive 'enabled' or 'disabled'."
        ),
    )
    parser.add_argument(
        "--thinking-mode",
        choices=("enabled", "disabled", "adaptive"),
        default=None,
        help=(
            "Set the chat-template thinking mode when supported. "
            "Choices: enabled, disabled, adaptive."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str.lower,
        default=None,
        help=(
            "Reasoning effort forwarded to the chat template (for example "
            "low, medium, high). Templates that use reasoning_strength "
            "receive the same value, matching the server's reasoning_effort "
            "handling. When omitted, the template default is left untouched."
        ),
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Maximum number of thinking tokens before forcing the end-of-thinking token.",
    )
    parser.add_argument(
        "--thinking-start-token",
        type=str,
        default=DEFAULT_THINKING_START_TOKEN,
        help="Token that marks the start of a thinking block (default: %(default)s).",
    )
    parser.add_argument(
        "--thinking-end-token",
        type=str,
        default=DEFAULT_THINKING_END_TOKEN,
        help="Token that marks the end of a thinking block (default: %(default)s).",
    )

    return parser.parse_args()


def normalize_resize_shape(
    values: Optional[Sequence[int]],
) -> Optional[Tuple[int, int]]:
    if values is None:
        return None
    if not (
        isinstance(values, Sequence)
        and not isinstance(values, (str, bytes))
        and len(values) in (1, 2)
        and all(type(value) is int for value in values)
    ):
        raise ValueError("resize_shape must contain 1 or 2 integers")
    return (values[0], values[0]) if len(values) == 1 else tuple(values)


from .diffusion import (
    DEFAULT_DIFFUSION_CONFIDENCE_THRESHOLD,
    DiffusionOutputHandler,
    diffusion_kwargs_from_args,
    is_diffusion_model,
    stream_diffusion_generate_from_kwargs,
)
from .types import GenerateKwargs, ProcessorLike, Unpack


def _prepare_generation_inputs(model, processor, prompt, image, audio, video, kwargs):
    """Prepare multimodal inputs once, or consume caller-prepared tensors."""
    resize_shape = normalize_resize_shape(kwargs.pop("resize_shape", None))
    if kwargs.get("input_ids") is not None:
        input_ids = kwargs.pop("input_ids")
        pixel_values = kwargs.pop("pixel_values", None)
        mask = kwargs.pop("mask", None)
        return input_ids, pixel_values, mask, dict(kwargs)

    inputs = prepare_inputs(
        processor,
        images=image or None,
        audio=audio or None,
        videos=video or None,
        prompts=prompt,
        image_token_index=getattr(model.config, "image_token_index", None),
        resize_shape=resize_shape,
        add_special_tokens=should_add_special_tokens(
            model.config.model_type, processor
        ),
        **kwargs,
    )
    data_kwargs = {
        key: value
        for key, value in inputs.items()
        if key not in ("input_ids", "pixel_values", "attention_mask")
    }
    kwargs.update(data_kwargs)
    return (
        inputs.get("input_ids"),
        inputs.get("pixel_values"),
        inputs.get("attention_mask"),
        data_kwargs,
    )


# Fork: M87 s2, scope 5: the pool routes before it encodes, so the encoding is one
# function both picture paths call.
def _cache_picture_features(model, vision_cache, pixel_values, kwargs) -> None:
    """The vision cache's encoding of a request's
    pictures, as ``stream_generate`` does before routing elsewhere."""
    image_key = processed_image_key(pixel_values, **kwargs)
    features = vision_cache.get(image_key)
    if features is None and hasattr(model, "encode_images"):
        features = model.encode_images(pixel_values, **kwargs)
        mx.eval(*features)
        vision_cache.put(image_key, features)
    elif features is None and hasattr(model, "encode_image"):
        features = model.encode_image(pixel_values)
        mx.eval(features)
        vision_cache.put(image_key, features)
    if features is not None:
        kwargs["cached_image_features"] = features


def _charge_towers(serial_pool, model, pixel_values, kwargs, extra=0) -> None:
    """Fork (M87 s2, scope 7): under the pool, the towers that will read the
    request's media are charged before they run, room made in scope 4's order;
    stage 1's capacity error when none can be made.  Pictures the vision cache
    already encoded are not charged."""
    if serial_pool is None:
        return
    media = dict(kwargs)
    if kwargs.get("cached_image_features") is None:
        media["pixel_values"] = pixel_values
    towers = _apc_admission.media_bytes(model, media)
    if towers and not serial_pool.make_room(towers + extra):
        raise _apc.APCColdCapacityUnavailable()


def _prime_cached_prefix_rope_state(
    model: nn.Module,
    full_input_ids: mx.array,
    mask: Optional[mx.array],
    kwargs: Dict[str, Any],
) -> bool:
    """Prime Qwen-style mRoPE metadata before a cached-prefix trim.

    Qwen VL language models keep ``_rope_deltas`` on the model object and use
    it when continuing from a non-empty KV cache. If APC trims the prompt to
    only the uncached suffix, the suffix alone is not enough to recompute the
    original prompt's RoPE delta, so derive it from the full prompt first.

    Models that scale video temporal positions by real time (Qwen2.5-VL) take
    ``second_per_grid_ts``; forward it when the signature accepts it so the
    primed positions match the prefill that would have run on the full prompt.
    Other mRoPE models keep their existing positional signature.
    """
    lm = getattr(model, "language_model", None)
    get_rope_index = getattr(lm, "get_rope_index", None)
    if not callable(get_rope_index):
        return True
    if not (hasattr(lm, "_rope_deltas") or hasattr(lm, "_position_ids")):
        return True
    try:
        rope_kwargs: Dict[str, Any] = {}
        seconds = kwargs.get("second_per_grid_ts")
        if (
            seconds is not None
            and "second_per_grid_ts" in inspect.signature(get_rope_index).parameters
        ):
            rope_kwargs["second_per_grid_ts"] = seconds
        position_ids, rope_deltas = get_rope_index(
            full_input_ids,
            kwargs.get("image_grid_thw", None),
            kwargs.get("video_grid_thw", None),
            mask,
            **rope_kwargs,
        )
    except Exception as e:
        logger.warning(
            "Could not prime cached-prefix RoPE state; falling back to cold prefill: %s",
            e,
        )
        return False
    if hasattr(lm, "_position_ids"):
        lm._position_ids = position_ids
    if hasattr(lm, "_rope_deltas"):
        lm._rope_deltas = rope_deltas
    # ``generate_step`` prepares embeddings after APC has trimmed the input to
    # the uncached suffix. Preserve the full-prompt positions explicitly so a
    # Qwen-style embedding helper cannot replace them with suffix-local 0..N
    # positions. The language model slices these arrays at its cache offset.
    kwargs["position_ids"] = position_ids
    kwargs["rope_deltas"] = rope_deltas
    return True


def _sound_and_video_inputs(inputs) -> Tuple[List[str], List[str]]:
    """The names of a request's prepared sound and video inputs."""
    # Fork: (C495) the models give these inputs many names.
    sounds = "audio sound speech input_features input_values feature_attention_mask"
    arrays = [name for name, value in inputs.items() if _apc.is_array_payload(value)]
    return (
        [name for name in arrays if any(kind in name for kind in sounds.split())],
        [n for n in arrays if "video" in n and ("pixel" in n or "features" in n)],
    )


def _has_unmarked_media(config, inputs, audio, video) -> bool:
    """Whether the request has sound or video that its token ids do not show."""
    # Fork: (C495) some configs name no placeholder. Nothing then tells where the
    # media is, so no part of the prompt can be taken for text.
    sounds, videos = _sound_and_video_inputs(inputs)

    def named(*attributes):
        return any(getattr(config, name, None) is not None for name in attributes)

    return bool(
        (audio or sounds)
        and not named("audio_token_id", "audio_token_index", "sound_context_token_id")
    ) or bool(
        (video or videos)
        and (
            not named("video_token_id", "video_token_index", "video_context_token_id")
            # A pruned clip takes fewer cache rows than it has token ids.
            or getattr(config, "video_pruning_rate", None)
        )
    )


def _session_media_key(pixel_values, inputs, references) -> Optional[int]:
    """The content of a request's images, audio and video, or None without any."""
    # Fork: (C493) placeholder ids do not tell two images of one size apart. With
    # media in the request every array counts, whatever its name: an unknown one
    # can then only cost reuse. Other values can print an address, which changes.
    # These arrays describe the text; most of them grow with every turn.
    text = """input_ids attention_mask attention_mask_4d cross_attention_mask
        images_seq_mask inputs_embeds mm_token_type_ids position_ids rope_deltas
        second_per_grid_ts token_type_ids""".split()
    arrays = {
        name: value
        for name, value in inputs.items()
        if name not in text and _apc.is_array_payload(value)
    }
    if pixel_values is not None:
        arrays["pixel_values"] = pixel_values
    references = {
        name: value
        for name, value in references.items()
        if value is not None and not (isinstance(value, (list, tuple)) and not value)
    }
    # Sizes, positions and masks alone describe a cached prefix; no new media.
    kinds = ("image", "audio", "video", "pixel", "feature", "input_values", "sound")
    metadata = """_thw _hw _hws _sizes _position_ids _idx _mask _masks""".split()
    if not references and not any(
        any(kind in name for kind in kinds) and not name.endswith(tuple(metadata))
        for name in arrays
    ):
        return None
    return _apc.semantic_extra_hash(media=arrays or references)


def _probe_live_prefix(state, tokens, *, video_timing, maximum, suffix_is_text_only):
    # Fork: Inspect the available rewind before restoring or trimming any layer.
    if state is None or state.cache is None:
        return 0, None, 0
    shared = state.find_prefix_length(tokens, video_timing=video_timing)
    if maximum is not None:
        shared = min(shared, maximum)
    elif shared >= len(tokens):
        return 0, None, 0
    if shared <= 0:
        return 0, None, 0
    snapshot = None
    if shared < len(state.token_ids) and _has_non_trimmable(state.cache):
        ring = state.snapshot_ring
        if ring is None or not ring.enabled or not state.rewind_enabled:
            return 0, None, shared
        snapshot = ring.find_nearest(shared)
        if snapshot is None:
            return 0, None, shared
        if maximum is not None and (
            len(snapshot.states) != len(state.cache)
            or any(
                _has_non_trimmable([layer])
                and (not isinstance(layer, cache.ArraysCache) or saved is None)
                for layer, saved in zip(state.cache, snapshot.states)
            )
        ):
            return 0, None, shared
    boundary = snapshot.offset if snapshot is not None else shared
    if (
        boundary <= 0
        or not suffix_is_text_only(boundary)
        or (
            boundary < len(state.token_ids)
            and not _rotating_rewind_safe(state.cache, boundary)
        )
    ):
        return 0, None, shared
    return boundary, snapshot, shared


def _restore_live_prefix(state, boundary, snapshot):
    if snapshot is not None:
        _restore_deltanet_state(state.cache, snapshot.states)
        logger.info("DeltaNet snapshot rewind: restored from offset %d", boundary)
    for layer in state.cache:
        _trim_cache(layer, boundary)
    return state.cache


def _serial_whole_prefill_bytes(model, shape, cache_layers):
    """Allow for a dense, unfused one-shot prefill before cache shapes exist."""
    batch, tokens, hidden = shape
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None) or config
    heads = getattr(text_config, "num_attention_heads", None) or max(32, hidden // 64)
    vocab = getattr(text_config, "vocab_size", None) or (1 << 18)
    intermediate = getattr(text_config, "intermediate_size", None) or 8 * hidden
    expert_width = getattr(text_config, "moe_intermediate_size", None) or 0
    routed_experts = getattr(text_config, "num_experts_per_tok", None) or 0
    shared_width = getattr(text_config, "shared_expert_intermediate_size", None) or 0
    intermediate = max(intermediate, expert_width * routed_experts + shared_width)
    kv_heads = max(
        getattr(text_config, "num_key_value_heads", None) or heads,
        getattr(text_config, "num_global_key_value_heads", None) or 0,
    )
    head_dim = max(
        getattr(text_config, "head_dim", None) or ((hidden + heads - 1) // heads),
        getattr(text_config, "global_head_dim", None) or 0,
    )
    # Budget FP32 scores and probabilities, a causal mask, full logits (some
    # models ignore logits_to_keep), and projection/activation staging.
    workspace = (
        batch
        * 4
        * (
            (2 * heads + 1) * tokens * tokens
            + tokens * (vocab + (8 + cache_layers) * hidden + 3 * intermediate)
        )
    )
    # Allow a native K/V pair and a second copy for staging. Use prompt-sized
    # slabs here. Explicit floors are checked using the measured layout later.
    rows = ((tokens + 255) // 256) * 256
    native_stage = (
        batch * 4 * 4 * rows * max(hidden, kv_heads * head_dim) * cache_layers
    )
    return workspace, native_stage


# Fork: a retry checks the same full charge without reclaiming unrelated APC state.
def _check_serial_cold_replay(manager, required, request_id, stage):
    admitted = manager.serial_headroom(required)
    print(
        f"SABLE_APC request={request_id} recovery=replay "
        f"stage={stage} required_bytes={required} admitted={int(admitted)}",
        file=sys.stderr,
        flush=True,
    )
    return admitted


def _serial_route_reporter(request_id, total_tokens):
    # Fork (M87 s1): the same route line ``_select_serial_prefix`` prints.
    def report(route, boundary, layers=0, reason="none", replay=0):
        print(
            f"SABLE_APC request={request_id} route={route} restored_tokens={boundary} "
            f"prefill_tokens={total_tokens - boundary} layers={layers} "
            f"replayed_tokens={replay} reason={reason}",
            file=sys.stderr,
            flush=True,
        )

    return report


def _has_native_serial_preallocation(prompt_cache, capacity):
    # Fork: permit only native 16-bit preallocating KV and known recurrent state.
    native_dtypes = (mx.float16, mx.bfloat16)
    pending = list(prompt_cache or ())
    has_native_kv = False
    while pending:
        entry = pending.pop()
        if type(entry) is cache.PreallocKVCache:
            if entry.prealloc_tokens != capacity:
                return False
            for buffer in (entry.keys, entry.values):
                if buffer is None or getattr(buffer, "size", 0) <= 0:
                    return False
                dtype = getattr(buffer, "dtype", None)
                if dtype is None or dtype not in native_dtypes:
                    return False
            has_native_kv = True
        elif type(entry) is cache.CacheList:
            pending.extend(entry.caches)
        elif isinstance(entry, (list, tuple)):
            pending.extend(entry)
        elif type(entry) is not cache.ArraysCache:
            return False
    return has_native_kv


def _report_serial_media_bypass(request_id, prefill_tokens):
    # Fork (P10, C461 scope 4): the serial media guard's fallback route line.
    print(
        f"SABLE_APC request={request_id} route=bypass restored_tokens=0 "
        f"prefill_tokens={prefill_tokens} reason=media",
        file=sys.stderr,
        flush=True,
    )


def _has_single_user_marker_family(prompt) -> bool:
    # Fork (C461): exactly one USER_TURN_OPEN_MARKERS family in the TEMPLATE's
    # output (payload masked), for the before-user checkpoint hint.
    from ..prompt_provenance import trusted_view

    scan = trusted_view(prompt)
    return sum(marker in scan for marker in USER_TURN_OPEN_MARKERS) == 1


def _thinking_scan_text(prompt, tokenizer, token_ids) -> str:
    # Fork (C461): the text the thinking-budget delimiters are detected on. The
    # decoded served ids cannot tell a quoted `<|think|>` from a real opener;
    # with provenance the render's template bytes decide (payload masked).
    from ..prompt_provenance import has_provenance, trusted_view

    if has_provenance(prompt):
        return trusted_view(prompt)
    return tokenizer.decode(token_ids)


def _select_serial_prefix(
    coordinator,
    state,
    tokens,
    *,
    extra_hash,
    maximum,
    capacity,
    chunk_size,
    suffix_is_text_only,
    prime_rope,
    request_id,
    cold_retry=None,
    allocation_first=False,
    cancelled=None,
):
    # Fork: full native serial cache switches can try the longest exact match.
    manager = coordinator.manager
    memory = manager.memory_plan

    def report(route, boundary, layers=0, reason="none", replay=0):
        print(
            f"SABLE_APC request={request_id} route={route} restored_tokens={boundary} "
            f"prefill_tokens={len(tokens) - boundary} layers={layers} "
            f"replayed_tokens={replay} reason={reason}",
            file=sys.stderr,
            flush=True,
        )

    if cancelled is not None and cancelled():
        return None, 0
    if cold_retry is not None:
        stage, required = cold_retry
        if stage == "known_layout":
            required = max(
                required,
                memory.serial_bytes(None, 0, capacity, min(chunk_size, len(tokens))),
            )
            if not _check_serial_cold_replay(manager, required, request_id, stage):
                report("rejected", 0, reason="pressure")
                raise _apc.APCColdCapacityError(
                    "Insufficient memory for serial prefill",
                    stage=stage,
                    required_bytes=required,
                )
        elif not manager.serial_headroom(0):
            report("rejected", 0, reason="pressure")
            raise _apc.APCColdCapacityError(
                "Insufficient memory for serial prefill",
                stage="reserve",
                required_bytes=0,
            )
        report("cold", 0, reason="capacity_retry")
        return None, 0

    live, snapshot, shared = _probe_live_prefix(
        (
            state
            if (
                state is not None
                and state.serial_apc_hash == extra_hash
                and _apc.serial_cache_boundary(state.cache or ())
                == len(state.token_ids or ())
            )
            else None
        ),
        tokens,
        video_timing=(),
        maximum=maximum,
        suffix_is_text_only=suffix_is_text_only,
    )
    # Decide before the affordability check can discard a usable live boundary.
    allocation_first = allocation_first and not live
    admission_options = (
        {"cancelled": cancelled} if allocation_first and cancelled is not None else {}
    )
    old_cache = state.cache if state is not None else None
    has_live_cache = bool(old_cache)
    old_count = len(state.token_ids or ()) if state is not None else 0
    # A useful live fallback must survive an unsuccessful APC restore.
    release_bytes = (
        sum(c.source_bytes for c in cache_memory_components(old_cache, old_count))
        if old_cache is not None
        else 0
    )
    del old_cache
    live_required = (
        memory.serial_bytes(
            state.cache, live, capacity, min(chunk_size, len(tokens) - live), live=True
        )
        if live
        else 0
    )
    if live and not manager.serial_headroom(live_required):
        live, snapshot = 0, None
    matches = coordinator.probe_serial_exact(
        tokens,
        extra_hash=extra_hash,
        max_prefix_tokens=maximum,
        capacity=capacity,
        chunk_size=chunk_size,
    )
    branch_point = None
    if (
        0 < shared < min(old_count, len(tokens))
        and state.token_ids[shared] != tokens[shared]
    ):
        branch_point = next(
            (candidate for candidate in matches if candidate.prefix_len == shared),
            None,
        )
    text_matches = (
        candidate for candidate in matches if suffix_is_text_only(candidate.prefix_len)
    )
    first_candidate = next(text_matches, None) if allocation_first else None
    candidates = (
        candidate
        for candidate in text_matches
        if manager.serial_headroom(
            candidate.required_bytes, release_bytes=0 if live else release_bytes
        )
    )

    live_released = False

    def release_live():
        nonlocal live, snapshot, release_bytes, live_released
        if state is not None and not live_released:
            state.clear()
            live_released = True
        live, snapshot, release_bytes = 0, None, 0

    candidate = (
        first_candidate if first_candidate is not None else next(candidates, None)
    )
    reason = "pressure" if (matches or shared) else "no_match"
    if live or candidate is not None:
        if prime_rope():
            while candidate is not None and candidate.prefix_len > live:
                if cancelled is not None and cancelled():
                    return None, 0
                options = admission_options
                if candidate is first_candidate:
                    release_live()
                    options = {**admission_options, "allocation_first": True}
                elif not live and not manager.serial_headroom(candidate.required_bytes):
                    # We have no affordable live fallback. Try the real
                    # headroom after release before allocating any APC state.
                    release_live()
                restored = coordinator.restore_serial_exact(
                    candidate,
                    tokens,
                    extra_hash=extra_hash,
                    capacity=capacity,
                    **options,
                )
                if cancelled is not None and cancelled():
                    return None, 0
                if restored is not None:
                    if branch_point is not None:
                        manager.promote_serial_root(branch_point)
                    release_live()
                    report("apc", candidate.prefix_len, len(restored))
                    return restored, candidate.prefix_len
                reason = "restore_invalidated"
                candidate = next(candidates, None)
            if (
                live
                and manager.serial_headroom(live_required)
                and (cancelled is None or not cancelled())
            ):
                if branch_point is not None:
                    manager.promote_serial_root(branch_point)
                restored = _restore_live_prefix(state, live, snapshot)
                report("live", live, len(restored), replay=shared - live)
                return restored, live
        else:
            reason = "rope"

    if cancelled is not None and cancelled():
        return None, 0
    release_live()
    # Until a real prefill measures the layout, this is admission for a
    # bounded initial chunk only. The decoder checks the full allocation later.
    required = (
        memory.serial_bytes(None, 0, capacity, min(chunk_size, len(tokens)))
        if memory.has_serial_layout()
        else 0
    )
    if allocation_first and first_candidate is None and has_live_cache and required > 0:
        admission_options = {**admission_options, "allocation_first": True}
    admitted = manager.prepare_serial_cold(required, **admission_options)
    if cancelled is not None and cancelled():
        return None, 0
    if not admitted:
        report("rejected", 0, reason="pressure")
        if required > 0:
            raise _apc.APCColdCapacityError(
                "Insufficient memory for serial prefill",
                stage="known_layout",
                required_bytes=required,
            )
        raise _apc.APCAdmissionError("Insufficient memory for serial prefill")
    report("cold", 0, reason=reason)
    return None, 0


from .ar import _serial_verify_rows  # Fork (M87 s1): a verify block's tokens
from .ar import generate_step


# Fork (M87 s1): fork-only helper.
def _serial_decode_admitter(pool, capacity, draft_model, draft_kind, block_size):
    """``generate_step``'s decode admission for a serial request.

    ``rows`` > 1 only when the request speculates; then the verify block's
    own token count (what each gated-delta layer retains states for) and, for
    MTP, the drafter's own cache (to the reach of ``budget``, the request's
    resolved generation budget) are charged with the staged rows (C462).
    """

    def admit_decode(prompt_cache, offset, rows, budget=None):
        speculating = rows > 1 and draft_model is not None
        pool.admit_decode(
            prompt_cache,
            offset,
            capacity,
            rows,
            verify_rows=(
                _serial_verify_rows(draft_model, draft_kind, block_size)
                if speculating
                else 1
            ),
            drafter=speculating and draft_kind == "mtp",
            budget=budget,
        )

    return admit_decode


@on_generation_stream
def stream_generate(
    model: nn.Module,
    processor: ProcessorLike | PreTrainedTokenizer,
    prompt: str,
    image: Union[str, List[str], None] = None,
    audio: Union[str, List[str], None] = None,
    video: Union[str, List[str], None] = None,
    **kwargs: Unpack[GenerateKwargs],
) -> Generator[GenerationResult, None, None]:
    """
    A generator producing text based on the given prompt from the model.

    Args:
        model (nn.Module): The model to use for generation.
        processor (PreTrainedTokenizer): The tokenizer/processor.
        prompt (str): The input prompt text.
        image (Union[str, List[str]], optional): Image path(s) or URL(s).
        audio (Union[str, List[str]], optional): Audio file path(s).
        prefill_step_size (int, optional): Number of tokens to process per prefill
          step. When set, enables chunked prefill which processes long prompts in
          smaller chunks to reduce peak memory usage.
        kwargs: Additional options passed to :func:`generate_step`.
          See :func:`generate_step` for more details.

    Yields:
        Generator[GenerationResult]: A generator producing GenerationResult objects
          containing the generated text, tokens, and statistics.
    """
    # Fork: reuse session caches through snapshot-aware rewind and asymmetric
    # template anchors. Detect model-specific thinking delimiters and preserve
    # lazy thread streams. APC harvesting precedes session-anchor restoration.
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    verbose = kwargs.pop("verbose", False)
    # Preserve only explicitly supplied sequence tensors as semantic APC
    # inputs. Tensors produced by prepare_inputs span the complete prompt and
    # therefore change whenever text is appended, even when the old token
    # prefix is identical.
    custom_inputs_embeds = kwargs.get("inputs_embeds")
    custom_mask = kwargs.get("mask")

    # Ensure stopping criteria reflects the model's EOS token IDs.
    # generate() does this before calling us, but direct callers (e.g. the
    # server) skip generate() and would otherwise use stale criteria. Guarded
    # on the criteria object's API so minimal/callable-only criteria keep
    # working unchanged.
    _stopping_criteria = getattr(tokenizer, "stopping_criteria", None)
    eos_tokens = kwargs.pop("eos_tokens", None)
    # Respect a caller-provided custom stopping_criteria (set by generate())
    # — don't clobber it with a reset.
    _custom_stopping_criteria = kwargs.get("stopping_criteria", None) is not None
    if _stopping_criteria is not None and not _custom_stopping_criteria:
        if eos_tokens is not None and hasattr(_stopping_criteria, "add_eos_token_ids"):
            _stopping_criteria.add_eos_token_ids(eos_tokens)
        elif eos_tokens is None and hasattr(_stopping_criteria, "reset"):
            _stopping_criteria.reset(model.config.eos_token_id)

            # Some model configs only list <eos> but omit chat-template stop
            # tokens like <end_of_turn>.  Resolve them from the tokenizer's
            # vocab and merge so generation stops at the right place.
            _chat_stop_tokens = ["<end_of_turn>", "<|endoftext|>", "<|im_end|>"]
            if hasattr(tokenizer, "convert_tokens_to_ids") and hasattr(
                _stopping_criteria, "eos_token_ids"
            ):
                for tok in _chat_stop_tokens:
                    tid = tokenizer.convert_tokens_to_ids(tok)
                    # convert_tokens_to_ids returns unk_token_id for unknowns
                    unk = getattr(tokenizer, "unk_token_id", None)
                    if (
                        tid is not None
                        and tid != unk
                        and tid not in _stopping_criteria.eos_token_ids
                    ):
                        _stopping_criteria.eos_token_ids.append(tid)

    # Set up thinking budget criteria if requested
    thinking_budget = kwargs.pop("thinking_budget", None)
    thinking_end_token = kwargs.pop("thinking_end_token", DEFAULT_THINKING_END_TOKEN)
    thinking_start_token = kwargs.pop(
        "thinking_start_token", DEFAULT_THINKING_START_TOKEN
    )
    # With no override, track thinking only when a delimiter actually opens it.
    enable_thinking = kwargs.pop("enable_thinking", None) is not False

    # Skip special tokens
    skip_special_tokens = kwargs.pop("skip_special_tokens", False)
    skip_special_token_ids = (
        set(tokenizer.all_special_ids)
        if skip_special_tokens and hasattr(tokenizer, "all_special_ids")
        else []
    )

    vision_cache = kwargs.pop("vision_cache", None)
    prompt_cache_state = kwargs.pop("prompt_cache_state", None)
    # Fork (M48): per-REQUEST hook (never session state — a concurrent request
    # on the same chat id must not replace it; review P7). Popped here so it
    # never reaches generate_step / the model.
    session_retention = kwargs.pop("session_retention", None)
    serial_apc = kwargs.pop("_serial_apc", False)
    cold_retry = kwargs.pop("_serial_cold_retry", None)
    serial_context_limit = kwargs.pop("_serial_context_limit", None)
    # Fork: carry the served context cap only into optional history retirement.
    retention_context_limit = kwargs.pop("_session_retention_context_limit", None)
    serial_request_id = kwargs.pop("_serial_request_id", None)
    serial_before_user = kwargs.pop("_serial_before_user", False)
    serial_cancelled = kwargs.pop("_serial_cancelled", None)
    serial_prefix_limit = kwargs.pop("_serial_prefix_limit", None)
    # Fork (M87 s1): the hot / warm / cold slot pool, when the server runs it.
    serial_pool = kwargs.pop("_serial_pool", None)
    serial_windows = serial_pool.windows if serial_pool is not None else None
    # Fork (M87 s2): the resolved chat id says whose record a match is.
    serial_chat_id = kwargs.pop("_serial_chat_id", None)
    # Fork (M87 s2, scope 5): the inputs the serial admission prepared and
    # counted; media are read once, so they are generated from, not re-read.
    serial_inputs = kwargs.pop("_serial_inputs", None)
    if serial_cancelled is not None and serial_cancelled():
        return
    apc_manager: Optional[_apc.APCManager] = kwargs.pop("apc_manager", None)
    apc_tenant: Optional[str] = kwargs.pop("apc_tenant", None)
    image = image or None
    audio = audio or None
    video = video or None

    # Asymmetric-template detection result (from the server's
    # _is_template_thinking_asymmetric on the (processor, template_kwargs)
    # pair). When True the chat template strips thinking content from prior
    # assistant messages → cache must anchor BEFORE the latest user message.
    # The server forwards it per request (P369 round-6 F23). Fork (round-7 F23):
    # an explicit kwarg (True OR False) is authoritative; the PromptCacheState's
    # legacy attribute is read only when the request carries no flag.
    is_asymmetric_rendering = kwargs.pop("is_asymmetric_rendering", None)
    if is_asymmetric_rendering is None:
        is_asymmetric_rendering = prompt_cache_state is not None and bool(
            getattr(prompt_cache_state, "is_asymmetric_rendering", False)
        )
    is_asymmetric_rendering = bool(is_asymmetric_rendering)

    if serial_inputs is not None:
        # The caller-prepared branch below takes them as prepare_inputs gave them.
        kwargs.update(
            {k: v for k, v in serial_inputs.items() if k != "attention_mask"},
            mask=serial_inputs.get("attention_mask"),
        )
    input_ids, pixel_values, mask, _ = _prepare_generation_inputs(
        model, processor, prompt, image, audio, video, kwargs
    )

    if is_diffusion_model(model, kwargs):
        kwargs["temperature"], kwargs["top_p"], kwargs["top_k"] = (
            resolve_sampling_defaults(
                model.config,
                temperature=kwargs.get("temperature"),
                top_p=kwargs.get("top_p"),
                top_k=kwargs.get("top_k"),
            )
        )
        yield from stream_diffusion_generate_from_kwargs(
            model,
            processor,
            tokenizer,
            input_ids,
            pixel_values,
            mask,
            skip_special_token_ids,
            kwargs,
            skip_special_tokens=skip_special_tokens,
            verbose=verbose,
        )
        return

    vision_time = 0.0
    supplied_features = kwargs.get("cached_image_features")
    # Fork (M87 s2, scope 5): under the pool a picture is encoded only once
    # routing has left it to be read (a model that sizes its prompt to the
    # encoded pictures is encoded first, as before).
    defer_pictures = serial_pool is not None and not callable(
        getattr(model, "resolve_generation_inputs", None)
    )
    if pixel_values is not None:
        vision_start = time.perf_counter()
        if not defer_pictures:  # Fork (M87 s2): a model that encodes first
            _charge_towers(serial_pool, model, pixel_values, kwargs)
        # Vision feature caching: reuse cached image features across turns
        if vision_cache is not None and image is not None and not defer_pictures:
            image_key = processed_image_key(pixel_values, **kwargs)
            cached = vision_cache.get(image_key)
            if cached is not None:
                kwargs["cached_image_features"] = cached
            elif hasattr(model, "encode_images"):
                features = model.encode_images(pixel_values, **kwargs)
                mx.eval(*features)
                vision_cache.put(image_key, features)
                kwargs["cached_image_features"] = features
            elif hasattr(model, "encode_image"):
                features = model.encode_image(pixel_values)
                mx.eval(features)
                vision_cache.put(image_key, features)
                kwargs["cached_image_features"] = features

        # A model may fit the prompt to its encoded images: the density router of
        # Granite Docling chooses how many image tokens a page gets.
        resolve_inputs = getattr(model, "resolve_generation_inputs", None)
        if callable(resolve_inputs):
            input_ids, mask = resolve_inputs(input_ids, pixel_values, mask, kwargs)
        vision_time = time.perf_counter() - vision_start

    # Fork: use the effective cache policy for serial APC identity and admission.
    if (
        kwargs.get("kv_bits") is not None
        and kv_bits_for_model(model, kwargs["kv_bits"]) is None
    ):
        for key in (
            "kv_bits",
            "kv_key_bits",
            "kv_value_bits",
            "kv_key_scheme",
            "kv_value_scheme",
        ):
            kwargs.pop(key, None)

    # Prompt cache reuse: skip common prefix from previous turn
    reused_prefix_len = 0
    original_prompt_length = input_ids.size
    full_input_ids_list = input_ids.flatten().tolist()
    apc_blocks_in_use: List[_apc.APCBlock] = []
    apc_extra_hash = 0
    apc_coordinator: Optional[_apc.APCCoordinator] = None

    multimodal_token_ids = _apc.multimodal_token_ids_from_config(model.config)
    apc_safe_prefix_min = _apc.media_safe_prefix_min(
        full_input_ids_list,
        multimodal_token_ids,
    )
    apc_safe_prefix_lookup_min = max(0, apc_safe_prefix_min - 1)

    # Fork: (C495) what a reused prefix needs to know about sound and video.
    sounds, videos = _sound_and_video_inputs(kwargs)
    if (prompt_cache_state is not None or apc_manager is not None) and hasattr(
        model, "set_modality"
    ):
        # This model picks its adapter by the media and keeps it for the next chat.
        # A suffix has no media, so pick here; without sound it is the loaded one.
        model.set_modality(
            has_image=pixel_values is not None or not sounds, has_audio=bool(sounds)
        )
    unmarked_media = _has_unmarked_media(model.config, kwargs, audio, video)

    def _apc_suffix_is_text_only(prefix_len: int) -> bool:
        return not unmarked_media and _apc.prefix_leaves_text_only_suffix(
            full_input_ids_list,
            prefix_len,
            multimodal_token_ids,
        )

    def _apc_prefix_has_media_tokens(prefix_len: int) -> bool:
        return _apc.prefix_contains_media_tokens(
            full_input_ids_list,
            prefix_len,
            multimodal_token_ids,
        )

    if apc_manager is not None:
        apc_coordinator = _apc.APCCoordinator(apc_manager, model.language_model)
        if not apc_coordinator.enabled or (
            serial_apc and not apc_coordinator.is_checkpoint
        ):
            apc_coordinator = None
            apc_manager = None
        elif not serial_apc:
            apc_coordinator.prepare_prefill(len(full_input_ids_list))

    video_timing = ()
    if apc_manager is not None or prompt_cache_state is not None:
        video_timing = _apc.video_timing_key(kwargs)

    if apc_manager is not None:
        image_hash = _apc.hash_image_payload(pixel_values=pixel_values, image_ref=image)
        audio_features = kwargs.get("input_features")
        if set(sounds) - {"input_features"}:  # Fork: (C495) most have other names.
            audio_features = [kwargs[name] for name in sounds]
        video_features = kwargs.get("pixel_values_videos")
        # Fork (M87 s2, scope 5): under the pool media are asked per boundary
        # (``media_items``), so the request's salt holds none of them.
        whole = serial_pool is None
        apc_extra_hash = _apc.semantic_extra_hash(
            tenant=apc_tenant,
            image_hash=image_hash if whole else 0,
            media={
                "audio": (
                    (audio_features if audio_features is not None else audio)
                    if whole
                    else None
                ),
                "video": (
                    (video_features if video_features is not None else video)
                    if whole
                    else None
                ),
                "second_per_grid_ts": video_timing if whole else (),
                "embeddings": custom_inputs_embeds,
                "masks": custom_mask,
                "position_ids": (
                    kwargs.get("position_ids") if serial_apc and whole else None
                ),
                "rope_deltas": (
                    kwargs.get("rope_deltas") if serial_apc and whole else None
                ),
                "serial_cache_layout": (
                    tuple(
                        kwargs.get(key)
                        for key in (
                            "kv_bits",
                            "kv_quant_scheme",
                            "kv_group_size",
                            "kv_key_bits",
                            "kv_key_scheme",
                            "kv_value_bits",
                            "kv_value_scheme",
                            "quantized_kv_start",
                            "max_kv_size",
                            "kv_prealloc_tokens",
                        )
                    )
                    if serial_apc
                    else None
                ),
            },
            model=model,
            processor=processor,
        )

    def apply_prefix(prefix_len, kv_cache):
        nonlocal input_ids, pixel_values, reused_prefix_len
        reused_prefix_len = prefix_len
        input_ids = input_ids[:, prefix_len:]
        pixel_values = None
        kwargs.pop("cached_image_features", None)
        kwargs.pop("pixel_values_videos", None)
        # Fork: (C495) the prefix holds the sound; a model can refuse it again.
        for name in sounds + videos:
            kwargs.pop(name, None)
        kwargs["prompt_cache"] = kv_cache

    # Fork (M87 s2, scope 5): under the pool, the request's media in positions
    # (or why it is served uncached), and its retention plan in positions.
    serial_media, serial_uncached = (), None
    if serial_pool is not None:
        # What the processor returned, whatever its type, and every array.
        identity_inputs = {
            k: v
            for k, v in kwargs.items()
            if k in (serial_inputs or ()) or _apc.is_array_payload(v)
        }
        identity_inputs |= {"pixel_values": pixel_values, "mask": mask}
        if kwargs.get("cached_image_features") is not supplied_features:
            identity_inputs.pop("cached_image_features", None)  # made from these pixels
        serial_media, serial_uncached = (
            ((), "unmarked_media")
            if unmarked_media
            else _apc_serial.media_items(
                model.config, full_input_ids_list, identity_inputs
            )
        )
        if session_retention is not None:
            session_retention = session_retention.in_positions(
                full_input_ids_list, multimodal_token_ids
            )
    elif getattr(session_retention, "text_ids", None) is not None:
        session_retention = None  # a media plan is the pool's only (C500)

    maximum = (
        int(session_retention.boundary)
        if is_asymmetric_rendering and session_retention is not None
        else None
    )
    if serial_apc and apc_coordinator is not None:
        # The server screens out explicit masks, media and other payloads.
        # A direct caller or an accidental media placeholder must also stay cold.
        # Fork (M87 s2, scope 5): under the pool media are served by identity.
        media_guard = serial_pool is None and bool(
            apc_safe_prefix_min
            or image is not None
            or pixel_values is not None
            or audio is not None
            or video is not None
            or video_timing
        )
        if (
            apc_tenant is None
            or apc_manager.disk is not None
            or media_guard
            or custom_inputs_embeds is not None
            or custom_mask is not None
        ):
            if media_guard:
                # Fork (P10, C461 scope 4): the media guard's fallback reports
                # its route instead of serving the chat uncached silently.
                _report_serial_media_bypass(serial_request_id, original_prompt_length)
            apc_coordinator = None
            if prompt_cache_state is not None:
                prompt_cache_state.clear()
            prompt_cache_state = None
        else:
            guard = min(
                bound
                for bound in (original_prompt_length - 1, maximum, serial_prefix_limit)
                if bound is not None
            )
            capacity = max(
                original_prompt_length
                + max(1, kwargs.get("max_tokens", DEFAULT_MAX_TOKENS) or 1),
                kwargs.get("kv_prealloc_tokens") or _apc._kv_prealloc_floor(),
                kwargs.get("max_kv_size") or 0,
                apc_manager.memory_plan.serial_capacity_floor,
            )
            # Fork: allocation-first admission requires full served-capacity preallocation.
            allocation_first = (
                sys.platform == "darwin"
                and (apc_manager._working_set_bytes or 0) > 0
                and type(capacity) is int
                and capacity > 0
                and serial_context_limit == capacity
                and kwargs.get("kv_prealloc_tokens") == capacity
                and all(
                    kwargs.get(key) is None
                    for key in ("kv_bits", "kv_key_bits", "kv_value_bits")
                )
                and apc_manager.memory_plan.has_serial_layout()
                and prompt_cache_state is not None
                and _has_native_serial_preallocation(prompt_cache_state.cache, capacity)
            )
            chunk_size = kwargs.get("prefill_step_size", DEFAULT_PREFILL_STEP_SIZE)
            chunk_size = chunk_size or original_prompt_length
            if serial_pool is not None:
                # Fork (M87 s1, s2): one routing order over the chat records;
                # the lease names the record this request writes.
                restored, prefix_len = serial_pool.select(
                    full_input_ids_list,
                    extra_hash=apc_extra_hash,
                    maximum=guard,
                    capacity=capacity,
                    chunk_size=chunk_size,
                    suffix_is_text_only=_apc_suffix_is_text_only,
                    prime_rope=lambda: _prime_cached_prefix_rope_state(
                        model, input_ids, mask, kwargs
                    ),
                    report=_serial_route_reporter(
                        serial_request_id, len(full_input_ids_list)
                    ),
                    cancelled=serial_cancelled,
                    cold_retry=cold_retry,
                    request_id=serial_request_id,
                    chat_id=serial_chat_id,
                    media=serial_media,
                    uncached=serial_uncached,
                )
                lease = serial_pool.lease
                if lease is not None and lease.slot is not None:
                    prompt_cache_state = lease.slot.state
            else:
                restored, prefix_len = _select_serial_prefix(
                    apc_coordinator,
                    prompt_cache_state,
                    full_input_ids_list,
                    extra_hash=apc_extra_hash,
                    maximum=guard,
                    capacity=capacity,
                    chunk_size=chunk_size,
                    suffix_is_text_only=_apc_suffix_is_text_only,
                    prime_rope=lambda: _prime_cached_prefix_rope_state(
                        model, input_ids, mask, kwargs
                    ),
                    request_id=serial_request_id,
                    cold_retry=cold_retry,
                    allocation_first=allocation_first,
                    cancelled=serial_cancelled,
                )
            if serial_cancelled is not None and serial_cancelled():
                return
            if restored is not None:
                apply_prefix(prefix_len, restored)
            elif (
                cold_retry is not None and cold_retry[0] == "measured"
            ) or not apc_manager.memory_plan.has_serial_layout():

                def require_cold_guard(required, message, stage):
                    if cold_retry is not None:
                        if not apc_manager.serial_headroom(required):
                            raise _apc.APCColdCapacityError(
                                message, stage=stage, required_bytes=required
                            )
                    elif not apc_manager.prepare_serial_cold(required):
                        raise _apc.APCAdmissionError(message)

                def admit_cold_cache(prompt_cache, offset, floor):
                    memory = apc_manager.memory_plan
                    if cold_retry is None:
                        memory.observe_cache(prompt_cache, offset)
                        memory.serial_capacity_floor = max(
                            memory.serial_capacity_floor, floor
                        )
                        measured = memory.has_serial_layout()
                    else:
                        components = cache_memory_components(prompt_cache, offset)
                        measured = bool(components) and all(
                            c.source_bytes for c in components
                        )
                    if not measured:
                        raise _apc.APCAdmissionError(
                            "Could not measure the serial prompt cache layout"
                        )
                    required = memory.serial_bytes(
                        prompt_cache,
                        offset,
                        max(capacity, floor),
                        min(
                            chunk_size,
                            DEFAULT_PREFILL_STEP_SIZE,
                            original_prompt_length,
                        ),
                        live=True,
                    )
                    if serial_pool is not None:
                        # Fork (M87 s1, C462): the prefill chunk's workspace.
                        required += serial_pool.prefill_workspace(
                            original_prompt_length,
                            original_prompt_length,
                            chunk_size,
                        )
                    if cold_retry is not None:
                        required = max(required, cold_retry[1])
                        admitted = _check_serial_cold_replay(
                            apc_manager, required, serial_request_id, "measured"
                        )
                    else:
                        admitted = apc_manager.prepare_serial_cold(required)
                    if not admitted:
                        raise _apc.APCColdCapacityError(
                            "Insufficient memory for the measured serial prompt cache",
                            stage="measured",
                            required_bytes=required,
                        )

                def check_whole_prefill(shape, prompt_cache, *, measured=False):
                    workspace, native_stage = _serial_whole_prefill_bytes(
                        model, shape, len(prompt_cache)
                    )
                    if measured:
                        components = cache_memory_components(prompt_cache, shape[1])
                        if not components or not all(
                            c.source_bytes for c in components
                        ):
                            raise _apc.APCAdmissionError(
                                "Could not measure the serial prompt cache layout"
                            )
                        native_stage = max(
                            native_stage, 2 * sum(c.source_bytes for c in components)
                        )
                    require_cold_guard(
                        workspace + native_stage,
                        "Insufficient memory for whole-input serial prefill",
                        "whole_input",
                    )

                kwargs["_serial_prefill_admission"] = admit_cold_cache
                kwargs["_serial_whole_prefill_check"] = check_whole_prefill
            if prompt_cache_state is not None:
                prompt_cache_state.serial_apc_hash = apc_extra_hash
    elif serial_apc:
        if prompt_cache_state is not None:
            prompt_cache_state.clear()
        prompt_cache_state = None
    else:
        # Fork: (C493) a request without media can continue a chat that has some.
        media_key = None
        if prompt_cache_state is not None:
            media_inputs = dict(kwargs)
            if kwargs.get("cached_image_features") is not supplied_features:
                # Made from these pixels, and added to some turns only.
                media_inputs.pop("cached_image_features", None)
            media_key = _session_media_key(
                pixel_values,
                media_inputs,
                {"image": image, "audio": audio, "video": video},
            )
            if media_key is not None and media_key != prompt_cache_state.media_key:
                prompt_cache_state.clear()
        prefix_len, snapshot, _ = _probe_live_prefix(
            prompt_cache_state,
            full_input_ids_list,
            video_timing=video_timing,
            maximum=None,
            suffix_is_text_only=_apc_suffix_is_text_only,
        )
        if prefix_len and _prime_cached_prefix_rope_state(
            model, input_ids, mask, kwargs
        ):
            apply_prefix(
                prefix_len,
                _restore_live_prefix(prompt_cache_state, prefix_len, snapshot),
            )
        del snapshot
        if prompt_cache_state is not None and not reused_prefix_len:
            prompt_cache_state.clear()
        if media_key is not None:
            prompt_cache_state.media_key = media_key

        if apc_coordinator is not None and not reused_prefix_len:
            plan = apc_coordinator.lookup(
                full_input_ids_list,
                extra_hash=apc_extra_hash,
                safe_lookup_min=apc_safe_prefix_lookup_min,
                suffix_is_text_only=_apc_suffix_is_text_only,
                prefix_has_media=_apc_prefix_has_media_tokens,
                max_prefix_tokens=maximum,
            )
            if plan is not None:
                try:
                    if _prime_cached_prefix_rope_state(model, input_ids, mask, kwargs):
                        quant_policy = kv_quant_from_legacy(
                            kwargs.get("kv_bits"),
                            kwargs.get("kv_quant_scheme"),
                            kwargs.get("kv_group_size", 64),
                            kwargs.get("kv_key_bits"),
                            kwargs.get("kv_value_bits"),
                            kwargs.get("kv_key_scheme"),
                            kwargs.get("kv_value_scheme"),
                        )
                        restored = apc_coordinator.materialize_single(
                            plan,
                            min_capacity_tokens=original_prompt_length + 1,
                            kv_quant_config=(
                                quant_policy.to_config() if quant_policy else None
                            ),
                        )
                        if restored is not None:
                            apply_prefix(plan["prefix_len"], restored)
                            apc_blocks_in_use = plan.get("matched_blocks") or []
                finally:
                    if not apc_blocks_in_use:
                        apc_coordinator.release_hit(plan)

    encode_now = (
        defer_pictures
        and pixel_values is not None
        and vision_cache is not None
        and image is not None
    )
    if serial_pool is not None:
        # Fork (M87 s2, scope 7): media read from here are charged first; a
        # tower that runs inside the first prefill chunk is charged with it.
        first_chunk = (
            0
            if encode_now
            else serial_pool.prefill_workspace(
                int(input_ids.shape[-1]), int(input_ids.shape[-1])
            )
        )
        _charge_towers(serial_pool, model, pixel_values, kwargs, first_chunk)
    if encode_now:
        # Fork (M87 s2, scope 5): the picture is read from here, so encoded now.
        vision_start = time.perf_counter()
        _cache_picture_features(model, vision_cache, pixel_values, kwargs)
        vision_time += time.perf_counter() - vision_start

    if prompt_cache_state is not None:
        logger.info(
            "Prefix Cache Telemetry | Total Prompt: %d | Skipped Context: %d "
            "| Prompt Delta: %d",
            original_prompt_length,
            reused_prefix_len,
            input_ids.size,
        )

    if thinking_budget is not None:
        # Fork: detect an open thinking block across ALL registered formats, and
        # feed the criteria the model's REAL delimiters — not the hardcoded
        # <think>/</think>. For families like Gemma 4 (opener <|think|>,
        # per-turn closer <channel|>) the defaults are not real tokens — they
        # tokenize to subword pieces both ending in ">", so upstream's
        # `<think>`-id-in-prompt check reads False and the forced closer would
        # have been a bare ">". See prompt_utils.THINKING_FORMATS.
        decoded_prompt = _thinking_scan_text(prompt, tokenizer, full_input_ids_list)
        eff_start_token = thinking_start_token or DEFAULT_THINKING_START_TOKEN
        eff_end_token = thinking_end_token or DEFAULT_THINKING_END_TOKEN
        customized = (eff_start_token, eff_end_token) != (
            DEFAULT_THINKING_START_TOKEN,
            DEFAULT_THINKING_END_TOKEN,
        )
        fmt = None if customized else detect_thinking_format(decoded_prompt)
        if fmt is not None:
            prompt_preopens_thinking = prompt_is_inside_thinking(decoded_prompt)
            eff_start_token = fmt.openers[0]
            # Prefer a single-token closer so the forced close is exact.
            eff_end_token = next(
                (
                    closer
                    for closer in fmt.closers
                    if len(cached_special_token_encode(tokenizer, closer)) == 1
                ),
                fmt.closers[0],
            )
        elif customized:
            prompt_preopens_thinking = decoded_prompt.rfind(
                eff_start_token
            ) > decoded_prompt.rfind(eff_end_token)
        else:
            # For tokenizers without a literal rendering, retain the upstream ID scan.
            start = cached_special_token_encode(tokenizer, eff_start_token)[-1]
            end = cached_special_token_encode(tokenizer, eff_end_token)[-1]
            prompt_preopens_thinking = start != end and next(
                (
                    token == start
                    for token in reversed(full_input_ids_list)
                    if token in (start, end)
                ),
                False,
            )
        tokenizer.thinking_budget_criteria = ThinkingBudgetCriteria(
            tokenizer=tokenizer,
            thinking_budget=thinking_budget,
            thinking_end_token=eff_end_token,
            thinking_start_token=eff_start_token,
            enable_thinking=enable_thinking,
            prompt_preopens_thinking=prompt_preopens_thinking,
        )
        kwargs["thinking_budget_criteria"] = tokenizer.thinking_budget_criteria
    else:
        tokenizer.thinking_budget_criteria = None

    # Fork (P369/M4): inline MTP decides a block's emitted prefix BEFORE it commits,
    # so it needs the stop decision made below (``tokenizer.stopping_criteria``) as a
    # pure predicate. A custom criteria may be stateful and cannot be evaluated
    # twice per token: such a request decodes plainly instead.
    if kwargs.get("draft_model") is not None and kwargs.get("draft_kind") == "mtp":
        _stop = tokenizer.stopping_criteria
        if type(_stop).__call__ is StoppingCriteria.__call__:
            kwargs["speculative_stop_check"] = lambda token_id: bool(_stop(token_id))
        else:
            kwargs.pop("draft_model")
            kwargs.pop("draft_kind")

    # Ensure we have a prompt_cache we can track for reuse.
    if "prompt_cache" not in kwargs:
        kwargs["prompt_cache"] = cache.make_prompt_cache(
            model.language_model,
            max_kv_size=kwargs.get("max_kv_size", None),
        )
    tracked_cache = kwargs["prompt_cache"]
    if "_serial_prefill_admission" in kwargs:
        # Every reserved row of ordinary KV consumes at least one byte.
        # Reject an impossible declared floor before the measured first chunk.
        configured_floor = kwargs.get("kv_prealloc_tokens") or 0
        minimum_bytes = max(
            (
                configured_floor or (getattr(entry, "prealloc_tokens", 0) or 0)
                for entry in tracked_cache
                if isinstance(entry, cache.KVCache)
            ),
            default=0,
        )
        if minimum_bytes:
            require_cold_guard(
                minimum_bytes,
                "Insufficient memory for the serial cache capacity floor",
                "floor",
            )

    total_prompt_tokens = reused_prefix_len + input_ids.size

    # Asymmetric-rendering anchor: compute the token offset of the LAST
    # user-turn-open marker in the rendered prompt and ask generate_step to
    # capture cache state at that boundary during chunked prefill. Persisting
    # the cache anchored at this offset (instead of end-of-user) means the next
    # request's re-rendering of the latest user message (e.g. OpenWebUI RAG
    # `<context>` wrapping once a search tool returns) won't trigger a backward
    # trim. Three parallel side-channels:
    #   * rotating — RotatingKVCache (Gemma 4 SWA layers)
    #   * arrays   — ArraysCache (Qwen 3.5/3.6 DeltaNet layers, Mamba)
    #   * offset   — single-entry list holding the actual offset reached
    # The offset marker is what the post-gen branch keys on — it fires the
    # anchor path even on pure plain-attention models (just trim KV layers).
    snapshot_at_offset: Optional[int] = None
    mid_prefill_rotating_capture: List[Any] = []
    mid_prefill_arrays_capture: List[Optional[List[mx.array]]] = []
    mid_prefill_anchor_offset: List[int] = []
    prompt_end_rotating_capture: List[Any] = []
    prompt_end_arrays_capture: List[Optional[List[mx.array]]] = []
    prompt_end_offset: List[int] = []
    if is_asymmetric_rendering and prompt_cache_state is not None:
        snapshot_at_offset = _compute_anchor_before_latest_user_offset(
            prompt, tokenizer
        )
        if snapshot_at_offset is not None:
            kwargs["snapshot_at_offset"] = snapshot_at_offset
            kwargs["rotating_snapshot_capture"] = mid_prefill_rotating_capture
            kwargs["arrays_snapshot_capture"] = mid_prefill_arrays_capture
            kwargs["anchor_capture_offset"] = mid_prefill_anchor_offset
        # Fork (M48): prompt-end capture for prompt-end retention (see
        # common._retire_asymmetric_session). Independent of the anchor lookup
        # so a prompt without a recognised user marker still retires at its end.
        if session_retain_prompt_end():
            kwargs["prompt_end_rotating_capture"] = prompt_end_rotating_capture
            kwargs["prompt_end_arrays_capture"] = prompt_end_arrays_capture
            kwargs["prompt_end_offset"] = prompt_end_offset
            if session_retention is not None:
                kwargs["retain_at_offset"] = int(session_retention.boundary)

    with wired_limit(model, [_get_generation_stream()]):
        detokenizer = make_streaming_detokenizer(processor)
        thinking_criteria = getattr(tokenizer, "thinking_budget_criteria", None)
        exact_checkpoint_len = None
        exact_checkpoint_lengths = []
        exact_checkpoint = None
        if apc_coordinator is not None and apc_coordinator.is_checkpoint:
            checkpoint_options = {}
            pool_anchor = None
            if serial_pool is not None:
                # Fork (M87 s2, scope 1): under the pool the before-user anchor
                # is a point on every turn, warm and cold, whatever the
                # template's rendering; MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER
                # means nothing here.  The legacy route's own anchor lookup.
                pool_anchor = snapshot_at_offset
                if pool_anchor is None and isinstance(prompt, str):
                    try:
                        pool_anchor = _compute_anchor_before_latest_user_offset(
                            prompt, tokenizer
                        )
                    except (TypeError, ValueError, RuntimeError, OverflowError):
                        pool_anchor = None
                if pool_anchor is not None and serial_media:
                    # Scope 5: the anchor is counted in the render's text; the
                    # admitted ids hold the media expanded.
                    from ..prompt_provenance import encode_prompt_ids

                    pool_anchor = text_offset_in_positions(
                        encode_prompt_ids(tokenizer, prompt),
                        full_input_ids_list,
                        pool_anchor,
                        multimodal_token_ids,
                    )
            elif (
                serial_apc
                and serial_before_user
                and isinstance(prompt, str)
                and _has_single_user_marker_family(prompt)
            ):
                # Reuse the session anchor lookup, including a missing marker.
                anchor = snapshot_at_offset
                if not (is_asymmetric_rendering and prompt_cache_state is not None):
                    try:
                        anchor = _compute_anchor_before_latest_user_offset(
                            prompt, tokenizer
                        )
                    except (TypeError, ValueError, RuntimeError, OverflowError):
                        # The prepared input remains valid without a checkpoint hint.
                        anchor = None
                if anchor is not None:
                    checkpoint_options["stable_prefix_len"] = anchor
            checkpoints = apc_coordinator.checkpoint_lengths(
                full_input_ids_list,
                multimodal_token_ids,
                extra_hash=apc_extra_hash,
                **checkpoint_options,
            )
            if serial_apc:
                if serial_prefix_limit is not None:
                    checkpoints = sorted(
                        {min(n, serial_prefix_limit) for n in checkpoints}
                    )
                if apc_manager.has_serial_root(
                    full_input_ids_list, extra_hash=apc_extra_hash
                ):
                    checkpoints = checkpoints[-1:]
                checkpoints = [
                    n for n in checkpoints if n >= apc_manager.exact_cache_min_tokens
                ]
            # Fork (M87 s2): under the pool a capture is a rewind point on the
            # leased record, of every kind its boundary was scheduled as.
            point_kinds: Dict[int, set] = {}
            if serial_pool is not None and checkpoints:
                final = max(checkpoints)
                if (
                    pool_anchor is not None
                    and apc_manager.exact_cache_min_tokens <= pool_anchor < final
                ):
                    checkpoints = sorted(set(checkpoints) | {pool_anchor})
                    point_kinds.setdefault(pool_anchor, set()).add("anchor")
                point_kinds.setdefault(
                    serial_pool.divergence(full_input_ids_list, apc_extra_hash), set()
                ).add("divergence")
                point_kinds.setdefault(final, set()).add("prompt_end")
                # Scope 1: a capture adds no cut to the prefill.  Only the
                # prompt end (the guarded final position, where the chunk loop
                # ends anyway) is a cut; every other point is taken at the
                # last stop the prefill makes at or before its place -- the
                # anchor lands exactly where the legacy route cuts for it.
                exact_checkpoint_lengths = (
                    [final - reused_prefix_len] if final > reused_prefix_len else []
                )
                kwargs["_serial_optional_checkpoints"] = [
                    n - reused_prefix_len
                    for n in checkpoints
                    if reused_prefix_len < n < final
                ]
            else:
                exact_checkpoint_lengths = [
                    n - reused_prefix_len for n in checkpoints if n > reused_prefix_len
                ]
            if exact_checkpoint_lengths:
                exact_checkpoint_len = exact_checkpoint_lengths[-1]

            def exact_checkpoint(
                prefix_len: int, prompt_cache: List[Any], targets=None
            ) -> None:
                boundary = reused_prefix_len + prefix_len
                if serial_apc and (
                    (serial_cancelled is not None and serial_cancelled())
                    or _apc.serial_cache_boundary(prompt_cache) != boundary
                ):
                    return
                if serial_pool is not None:
                    # ``targets``: the scheduled places this stop stands for.
                    kinds = set()
                    for target in {prefix_len, *(targets or ())}:
                        kinds |= point_kinds.get(reused_prefix_len + target, set())
                    stored = serial_pool.capture(
                        boundary, prompt_cache, kinds or {"interval"}
                    )
                else:
                    options = (
                        {"serial_root": boundary == checkpoints[0]}
                        if serial_apc
                        else {}
                    )
                    stored = apc_coordinator.store_checkpoint(
                        full_input_ids_list[:boundary],
                        prompt_cache,
                        extra_hash=apc_extra_hash,
                        **options,
                    )
                if serial_apc:
                    print(
                        f"SABLE_APC request={serial_request_id} store={int(stored)} "
                        f"boundary={boundary} layers={len(prompt_cache)} phase=prefill",
                        file=sys.stderr,
                        flush=True,
                    )

        if serial_cancelled is not None:
            kwargs["_serial_decode_cancelled"] = serial_cancelled
        if serial_apc and reused_prefix_len:
            # Fork: identify the warm serial phase without inferring it from policy.
            kwargs["_serial_apc_warm_start"] = True
            # Fork (M87 s2, scope 10): penalties and processors see the whole
            # prompt, the reused tokens too (read only when one is active).
            kwargs["_penalty_history"] = full_input_ids_list
        if serial_pool is not None and serial_pool.lease is not None:
            # Fork (M87 s1): generate_step marks the lease written just before
            # its first cache-writing forward; a cancel or a no-token exit up to
            # then parks the leased slot intact.
            if serial_cancelled is not None and serial_cancelled():
                return
            kwargs["_serial_first_write"] = serial_pool.mark_written
            # Fork (M87 s2): the retention boundary's state is a rewind point.
            kwargs["_serial_point_capture"] = serial_pool.capture
            # Scope 5: the decode / verify working set (MTP verify included) is
            # charged against the threshold before generate_step's first step.
            kwargs["_serial_decode_admission"] = _serial_decode_admitter(
                serial_pool,
                capacity,
                kwargs.get("draft_model"),
                kwargs.get("draft_kind"),
                kwargs.get("draft_block_size"),
            )
            if serial_windows is not None:
                serial_windows.begin("prefill")
                # Scope 7: decode opens at the first decode / verify operation.
                decode_windows = serial_windows
                kwargs["_serial_decode_begin"] = lambda: decode_windows.begin("decode")
        gen = generate_step(
            input_ids,
            model,
            pixel_values,
            mask,
            prompt_cache_checkpoint=exact_checkpoint,
            prompt_cache_checkpoint_len=exact_checkpoint_len,
            prompt_cache_checkpoint_lengths=exact_checkpoint_lengths,
            verbose=verbose,
            **kwargs,
        )

        tic = time.perf_counter() - vision_time
        generated_tokens = []
        finish_reason: Optional[str] = None
        # Rotating-layer snapshots captured at end-of-prefill, used at
        # post-generation to restore the SWA layers' state to the end-of-user
        # boundary (fallback when the mid-prefill anchor wasn't reached).
        rotating_snapshots: List[Any] = []
        for n, (token, logprobs) in enumerate(gen):
            if serial_cancelled is not None and serial_cancelled():
                if serial_pool is not None:
                    # Fork (M87 s2): the record ends at its latest prompt end.
                    serial_pool.mark_unfinished()
                elif prompt_cache_state is not None:
                    prompt_cache_state.clear()
                return
            if n == 0:
                prompt_time = time.perf_counter() - tic
                prompt_tps = total_prompt_tokens / prompt_time
                if (
                    serial_windows is not None
                    and serial_windows.current_kind != "decode"
                ):
                    serial_windows.begin("decode")  # Fork (M87 s1)
                tic = time.perf_counter()

                # End-of-prefill cache state has just been produced (the first
                # yielded token is sampled from post-prefill logits but not yet
                # written into the cache). Capture rotating-layer state now if
                # the chat template renders prior asst turns asymmetrically; we
                # restore after generation so the cache anchors at end-of-user.
                if (
                    is_asymmetric_rendering
                    and prompt_cache_state is not None
                    and not prompt_end_offset  # M48: superseded by the prompt-end capture
                ):
                    from ..snapshot import capture_rotating

                    rotating_snapshots = _capture_rotating_layers_for_snapshot(
                        tracked_cache, capture_rotating
                    )
                    if rotating_snapshots:
                        logger.debug(
                            "Captured %d rotating-layer snapshot(s) at "
                            "end-of-prefill for asymmetric-rendering session.",
                            len(rotating_snapshots),
                        )

            generated_tokens.append(token)

            # Fork: MTP and suffix still advance their real criteria here.
            # Only DFlash/Eagle3 own advancement inside their round loops.
            if thinking_criteria is not None and not (
                kwargs.get("draft_model") is not None
                and kwargs.get("draft_kind", "dflash") in ("dflash", "eagle3")
            ):
                thinking_criteria(token)

            # Stop generation if the token is in the eos_token_ids
            if tokenizer.stopping_criteria(token):
                finish_reason = "stop"
                break

            detokenizer.add_token(token, skip_special_token_ids=skip_special_token_ids)

            # Yield the last segment if streaming
            yield GenerationResult(
                text=detokenizer.last_segment,
                token=token,
                logprobs=logprobs,
                prompt_tokens=total_prompt_tokens,
                generation_tokens=n + 1,
                total_tokens=total_prompt_tokens + n + 1,
                prompt_tps=prompt_tps,
                generation_tps=(n + 1) / (time.perf_counter() - tic),
                # Fork (M87 s1): the process high-water, not the window's raw peak.
                peak_memory=_process_peak_memory_gb(),
                cached_tokens=reused_prefix_len,
            )
        else:
            # generate_step exhausted its budget without stopping_criteria firing.
            finish_reason = "length"

        if not generated_tokens:
            # Fork (P369 round-4 F10): the warm session's cache was extended by
            # this request's prefill but nothing is published for it; retire it so
            # the next turn re-prefills (identical for every draft kind).
            # Fork (M87 s1, s2): a pooled record ends at its latest prompt end.
            if serial_pool is not None:
                serial_pool.mark_unfinished()
            elif prompt_cache_state is not None:
                prompt_cache_state.clear()
            prompt_time = time.perf_counter() - tic
            prompt_tps = total_prompt_tokens / prompt_time if prompt_time > 0 else 0.0
            yield GenerationResult(
                text="",
                token=None,
                logprobs=None,
                prompt_tokens=total_prompt_tokens,
                generation_tokens=0,
                total_tokens=total_prompt_tokens,
                prompt_tps=prompt_tps,
                generation_tps=0.0,
                peak_memory=_process_peak_memory_gb(),
                cached_tokens=reused_prefix_len,
                finish_reason="length",
                token_ids=[],
            )
            return

        if serial_cancelled is not None and serial_cancelled():
            if serial_pool is not None:
                serial_pool.mark_unfinished()  # Fork (M87 s2)
            elif prompt_cache_state is not None:
                prompt_cache_state.clear()
            return
        detokenizer.finalize()
        yield GenerationResult(
            text=detokenizer.last_segment,
            token=token,
            logprobs=logprobs,
            prompt_tokens=total_prompt_tokens,
            generation_tokens=n + 1,
            total_tokens=total_prompt_tokens + n + 1,
            prompt_tps=prompt_tps,
            generation_tps=(n + 1) / (time.perf_counter() - tic),
            peak_memory=_process_peak_memory_gb(),
            cached_tokens=reused_prefix_len,
            finish_reason=finish_reason,
            token_ids=[
                int(t.item()) if hasattr(t, "item") else int(t)
                for t in generated_tokens
            ],
        )

        if serial_windows is not None:
            serial_windows.begin("retire")  # Fork (M87 s1)
        all_ids: Optional[List[int]] = full_input_ids_list + [
            t.item() if hasattr(t, "item") else t for t in generated_tokens
        ]

        # APC: harvest new blocks from the post-generation KV state. Runs
        # BEFORE the PromptCacheState asymmetric anchoring below, because that
        # path restores/trims ``tracked_cache`` in-place and would desync the
        # layer offsets from ``all_ids``.
        if apc_coordinator is not None and not apc_coordinator.is_checkpoint:
            try:
                if all_ids is None:
                    all_ids = full_input_ids_list + [
                        t.item() if hasattr(t, "item") else t for t in generated_tokens
                    ]
                apc_coordinator.commit(
                    tracked_cache,
                    all_ids,
                    extra_hash=apc_extra_hash,
                    skip_first_n_tokens=reused_prefix_len,
                    blocks_in_use=apc_blocks_in_use,
                )
            except Exception as e:
                logger.warning("APC store failed: %s", e)
                apc_coordinator.manager.release(apc_blocks_in_use)

        # Save cache state for potential reuse on next turn. Two paths,
        # selected by ``is_asymmetric_rendering`` (computed in the server via
        # ``_is_template_thinking_asymmetric`` and passed in via kwargs /
        # PromptCacheState).
        #
        # ASYMMETRIC (e.g. Gemma 4 — chat template strips thinking content
        # from prior assistant messages on every render): anchor the cache
        # BEFORE the latest user message. Prefer the mid-prefill snapshot at
        # ``snapshot_at_offset``; fall back to end-of-user (= end-of-prefill)
        # when that boundary wasn't located or chunked prefill didn't run.
        #
        # SYMMETRIC (e.g. Qwen 3.x official, Gemma 3, Llama): persist the FULL
        # end-of-asst state; the next request's prefix-match extends naturally.
        serial_consumed = _apc.serial_cache_boundary(tracked_cache) if serial_apc else 0
        if serial_apc and apc_coordinator is not None and serial_consumed:
            apc_manager.memory_plan.observe_cache(tracked_cache, serial_consumed)
        if prompt_cache_state is not None and (
            (serial_cancelled is not None and serial_cancelled())
            or serial_prefix_limit is not None
        ):
            # No writable state derived from request-local evidence survives.
            prompt_cache_state.clear()
            prompt_cache_state = None
        if prompt_cache_state is not None:
            prefill_len = len(full_input_ids_list)
            retain_boundary = (
                int(session_retention.boundary)
                if session_retention is not None
                else prefill_len
            )
            if (
                is_asymmetric_rendering
                and prompt_end_offset
                and prompt_end_offset[0] != retain_boundary
            ):
                # P4: the capture must sit exactly at the planned boundary
                # (media token expansion can break that). Nothing consistent
                # can be published: drop the session.
                logger.warning(
                    "Prompt-end retention: captured offset %d != boundary %d "
                    "(prompt length %d); session dropped.",
                    prompt_end_offset[0],
                    retain_boundary,
                    prefill_len,
                )
                if serial_pool is not None:
                    serial_pool.mark_unfinished()  # Fork (M87 s2): best point below
                else:
                    prompt_cache_state.clear()
                mx.clear_cache()
                return
            if is_asymmetric_rendering and prompt_end_offset:
                # Fork (M48): retain the latest user turn + the canonical
                # assistant turn. The request's plan predicts the history form
                # the client will echo; None => retire at the boundary only.
                canonical_ids = None
                canonical_fn = (
                    session_retention.canonical_suffix_fn
                    if session_retention is not None
                    else None
                )
                if canonical_fn is not None and any(
                    _is_rotating_kv_layer(c) for c in tracked_cache
                ):
                    # P3: a mismatched echo would make buffered-window rewinds
                    # routine on SWA models; keep them on retention only.
                    canonical_fn = None
                if canonical_fn is not None:
                    try:
                        canonical_ids = canonical_fn(
                            detokenizer.text, full_input_ids_list
                        )
                    except Exception as e:
                        logger.warning(
                            "Prompt-end retention: canonical rendering failed "
                            "(%s: %s); retiring at prompt end only.",
                            type(e).__name__,
                            e,
                        )
                # Fork: guard optional canonical replay before mutating the live cache.
                if canonical_ids:
                    replay_end = prompt_end_offset[0] + len(canonical_ids)
                    write_limit = _canonical_replay_write_limit(
                        tracked_cache,
                        context_limit=retention_context_limit,
                        serial_admission=serial_apc and apc_coordinator is not None,
                    )
                    if serial_pool is not None and not serial_pool.admit_replay(
                        # Fork (M87 s2, scope 8): a refused replay leaves the
                        # turn at its prompt end (scope 1).
                        replay_end,
                        write_limit,
                        lambda: apc_manager.memory_plan.serial_bytes(
                            tracked_cache,
                            prompt_end_offset[0],
                            replay_end,
                            len(canonical_ids),
                            live=True,
                        )
                        + serial_pool.prefill_workspace(
                            len(canonical_ids),
                            replay_end,
                            kwargs.get("prefill_step_size"),
                        ),
                    ):
                        logger.info(
                            "Prompt-end retention: no canonical replay to %d "
                            "(write limit %s); retiring at prompt end.",
                            replay_end,
                            write_limit,
                        )
                        canonical_ids = None
                    elif write_limit is not None and replay_end > write_limit:
                        # A prompt-only live slot could resume the next turn
                        # from different recurrent state than a fresh worker.
                        # Independently stored exact checkpoints remain valid.
                        logger.info(
                            "Prompt-end retention: dropping session at replay "
                            "end %d beyond admitted limit %d.",
                            replay_end,
                            write_limit,
                        )
                        prompt_cache_state.clear()
                        mx.clear_cache()
                        return

                def canonical_prefill(ids):
                    _prefill_canonical_suffix(
                        model,
                        tracked_cache,
                        full_input_ids_list[:retain_boundary],
                        ids,
                        kwargs,
                    )

                if serial_pool is not None:
                    # Fork (M87 s2): the record is cut to its prompt end leaf
                    # by leaf (nested recurrent state included) by its point.
                    retired = serial_pool.retire_turn(
                        tracked_cache,
                        full_input_ids_list,
                        retain_boundary,
                        canonical_ids=canonical_ids,
                        canonical_prefill=canonical_prefill,
                        video_timing=video_timing,
                    )
                else:
                    retired = _retire_asymmetric_session(
                        prompt_cache_state,
                        tracked_cache,
                        full_input_ids_list,
                        anchor_rotating=mid_prefill_rotating_capture,
                        anchor_arrays=mid_prefill_arrays_capture,
                        anchor_offset=mid_prefill_anchor_offset,
                        prompt_end_rotating=prompt_end_rotating_capture,
                        prompt_end_arrays=prompt_end_arrays_capture,
                        prompt_end_offset=prompt_end_offset,
                        canonical_ids=canonical_ids,
                        canonical_prefill=canonical_prefill,
                        boundary=retain_boundary,
                        anchor_target=snapshot_at_offset,
                        video_timing=video_timing,
                    )
                if retired is None:
                    logger.warning("Prompt-end retention: session dropped (see above).")
                else:
                    logger.info(
                        "Prompt-end retention: retired at %d (boundary %d, prompt_end %d, "
                        "canonical %d, anchor %s).",
                        retired,
                        retain_boundary,
                        prefill_len,
                        retired - retain_boundary,
                        (
                            mid_prefill_anchor_offset[0]
                            if mid_prefill_anchor_offset
                            else None
                        ),
                    )
            elif is_asymmetric_rendering:
                if mid_prefill_anchor_offset and snapshot_at_offset is not None:
                    # Anchor at the captured offset (authoritative; may differ
                    # from ``snapshot_at_offset`` by a few tokens when chunked
                    # prefill couldn't land exactly). Three independent restore
                    # steps, each a no-op when its snapshot list is empty.
                    anchor_offset = mid_prefill_anchor_offset[0]
                    try:
                        _restore_rotating_layers_from_snapshots(
                            tracked_cache, mid_prefill_rotating_capture
                        )
                    except TypeError as e:  # P2: layout changed after capture
                        logger.warning(
                            "Asymmetric path: cannot restore rotating "
                            "snapshot (%s); session dropped.",
                            e,
                        )
                        prompt_cache_state.clear()
                        mx.clear_cache()
                        return
                    _restore_arrays_layers_from_snapshots(
                        tracked_cache, mid_prefill_arrays_capture
                    )
                    for c in tracked_cache:
                        if not _is_rotating_kv_layer(c):
                            _trim_cache(c, anchor_offset)
                    anchor_token_ids = full_input_ids_list[:anchor_offset]
                    prompt_cache_state.update(
                        anchor_token_ids, tracked_cache, video_timing=video_timing
                    )
                    logger.debug(
                        "Asymmetric path: persisted cache BEFORE latest user "
                        "message (anchor=%d [%s of target %d] / prefill_len %d).",
                        anchor_offset,
                        "exact" if anchor_offset == snapshot_at_offset else "fallback",
                        snapshot_at_offset,
                        prefill_len,
                    )
                elif _has_non_trimmable(tracked_cache):
                    # No captured state at any usable boundary and the cache has
                    # recurrent (non-trimmable) layers: trimming KV alone would
                    # publish end-of-user ids over post-generation recurrent
                    # state (review P4, missing-capture route). Drop the session.
                    logger.warning(
                        "Asymmetric path: no anchor/boundary capture for a hybrid "
                        "cache; session dropped (prefill_len %d).",
                        prefill_len,
                    )
                    prompt_cache_state.clear()
                else:
                    # Fallback (pure attention): anchor at end-of-user (= end-of-prefill).
                    if rotating_snapshots:
                        _restore_rotating_layers_from_snapshots(
                            tracked_cache, rotating_snapshots
                        )
                    for c in tracked_cache:
                        if not _is_rotating_kv_layer(c):
                            _trim_cache(c, prefill_len)
                    prompt_cache_state.update(
                        full_input_ids_list, tracked_cache, video_timing=video_timing
                    )
                    logger.debug(
                        "Asymmetric path (fallback): persisted cache at "
                        "end-of-user (offset %d); restored %d rotating layer(s).",
                        prefill_len,
                        len(rotating_snapshots),
                    )
            else:
                # The serial slot's label must describe consumed target state,
                # even if the sampler yielded more tokens than it ingested.
                consumed = serial_consumed if serial_apc else len(all_ids)
                if original_prompt_length <= consumed <= len(all_ids):
                    prompt_cache_state.update(
                        all_ids[:consumed], tracked_cache, video_timing=video_timing
                    )
                elif serial_pool is not None:
                    serial_pool.mark_unfinished()  # Fork (M87 s2)
                else:
                    prompt_cache_state.clear()

        if (
            serial_apc
            and apc_coordinator is not None
            and prompt_cache_state is not None
        ):
            retained = prompt_cache_state.token_ids or []
            consumed = _apc.serial_cache_boundary(prompt_cache_state.cache or [])
            if len(retained) != consumed:
                if serial_pool is not None:
                    # Fork (M87 s2): the record ends at its latest prompt end.
                    serial_pool.mark_unfinished()
                else:
                    prompt_cache_state.clear()
                retained, consumed = [], 0
            # An advancing canonical history can make a reusable anchor even
            # when the warm suffix was too short for an intermediate capture.
            guarded = apc_coordinator.checkpoint_len(
                full_input_ids_list, multimodal_token_ids
            )
            if (
                # Fork (M87 s1): a pooled slot parks its own retained state.
                serial_pool is None
                and reused_prefix_len > 0
                and len(retained) == consumed
                and consumed > original_prompt_length
                and (is_asymmetric_rendering or not exact_checkpoint_lengths)
                and not (
                    guarded > 0
                    and apc_manager.has_serial_exact(
                        full_input_ids_list[:guarded], extra_hash=apc_extra_hash
                    )
                )
            ):
                stored = apc_coordinator.store_checkpoint(
                    retained,
                    prompt_cache_state.cache,
                    extra_hash=apc_extra_hash,
                    serial_root=False,
                )
                print(
                    f"SABLE_APC request={serial_request_id} store={int(stored)} "
                    f"boundary={consumed} layers={len(prompt_cache_state.cache)} phase=retire",
                    file=sys.stderr,
                    flush=True,
                )
            print(
                f"SABLE_APC request={serial_request_id} sampled_tokens={len(generated_tokens)} "
                f"consumed_tokens={serial_consumed} retained_tokens={consumed} "
                f"prompt_tokens={original_prompt_length}",
                file=sys.stderr,
                flush=True,
            )

        # Cleanup after generation
        mx.clear_cache()


# Fork: fork-only helper (P369 round-2 F5).
def _retire_session_on_abnormal_exit(fn):
    # Fork: fork-only helper (P369 round-2 F5, round-3 F8, round-5 F18, round-6 F22,
    # round-7 F27 / F28).
    """Clear the request's ``PromptCacheState`` unless the stream ran to completion.

    The session cache is mutated in place while the label (``token_ids``) is only
    published after the last chunk. A consumer that stops early (cancel, disconnect,
    ``close()``), or an exception, would leave the old label over a cache holding the
    prompt and decoded tokens; MTP additionally commits whole verified blocks before
    yielding. Retiring the session on every such exit, for every draft kind, makes the
    next turn re-prefill from scratch (identical for MTP-ON and OFF). On a
    session-backed stream the terminal chunk is held until the session has been
    published, so a publication failure reaches the caller as an exception and a
    close right after the terminal chunk finds nothing left to do; the stream stops
    counting as in flight before that chunk is delivered, so a consumer that breaks
    there without closing keeps the session. A stateless stream passes every chunk
    through as upstream does (its cleanup runs on the next pull).

    A per-session epoch makes an older, abandoned stream a no-op once a newer one
    started on the same session. THREADING: sessions are single-threaded. The epoch
    checks are plain attribute reads and writes, not atomic; the server serializes all
    GPU work (and therefore every session's streams) on one worker thread, and a
    direct multi-threaded caller sharing one ``PromptCacheState`` must serialize
    itself. There is deliberately no lock.
    """

    def wrapper(*args, **kwargs):
        state = kwargs.get("prompt_cache_state")
        pool = kwargs.get("_serial_pool")
        inner = fn(*args, **kwargs)
        epoch = None
        if state is not None:
            # Round 5 F18: a per-session epoch. An older stream still in flight
            # (abandoned, never closed) left the shared cache mutated under the old
            # label: retire it before this stream reads the session, and make the
            # older stream a no-op (it can neither publish nor clear) from now on.
            if getattr(state, "_inflight_epoch", None) is not None:
                state.clear()
            epoch = getattr(state, "_epoch", 0) + 1
            state._epoch = epoch
            state._inflight_epoch = epoch

        def stale():
            return state is not None and state._epoch != epoch

        completed = False
        pool_ended = False
        try:
            for chunk in inner:
                # Round 7 F28: only a session-backed stream holds its terminal chunk.
                if (
                    state is not None
                    and getattr(chunk, "finish_reason", None) is not None
                ):
                    # Round 6 F22 (supersedes round 3's drain-on-close): hold the
                    # terminal chunk until the session has been PUBLISHED. Nothing
                    # but publication runs after it, so the caller either gets a
                    # finished stream with a valid session or the publication's
                    # exception (and a cleared session) — never a silent success.
                    # A close right after the terminal chunk then finds nothing left.
                    if stale():
                        return
                    for _ in inner:
                        pass
                    completed = True
                    # Round 7 F27: published; a consumer that breaks on the terminal
                    # chunk without closing must not leave the session in flight.
                    state._inflight_epoch = None
                    yield chunk
                    return
                if pool is not None and getattr(chunk, "finish_reason", None):
                    # Fork (M87 s1): a pooled stream holds its terminal chunk
                    # the same way, and parks its slot before delivering it.
                    for _ in inner:
                        pass
                    completed = pool_ended = True
                    pool.end_request(True)
                    yield chunk
                    return
                yield chunk
                if stale():
                    return
            completed = True
        finally:
            if state is not None and not stale():
                if not completed:
                    state.clear()
                state._inflight_epoch = None
            inner.close()
            if pool is not None and not pool_ended:
                # Fork (M87 s1): park, keep or retire the leased hot slot.
                pool.end_request(completed)

    wrapper.__name__ = fn.__name__
    wrapper.__qualname__ = fn.__qualname__
    wrapper.__doc__ = fn.__doc__
    wrapper.__module__ = fn.__module__
    wrapper.__annotations__ = dict(getattr(fn, "__annotations__", {}))
    wrapper.__wrapped__ = fn
    return wrapper


# Fork (P369 round-2 F5): rebinding, not a decorator line, keeps the upstream def intact.
stream_generate = _retire_session_on_abnormal_exit(stream_generate)


_CANONICAL_PREFILL_KWARGS = (  # Fork (M48): kwargs threaded into the canonical-suffix prefill
    "max_kv_size",
    "kv_bits",
    "kv_key_bits",
    "kv_value_bits",
    "kv_key_scheme",
    "kv_value_scheme",
    "kv_group_size",
    "kv_quant_scheme",
    "quantized_kv_start",
    "kv_prealloc_tokens",
    "prefill_step_size",
    "serialize_kv_quantization",
)


# Fork: optional canonical replay must fit the admitted contiguous KV rows.
def _canonical_replay_write_limit(entries, *, context_limit, serial_admission):
    if context_limit is None and not serial_admission:
        return None

    from ..turboquant import TurboQuantKVCache

    rows = []
    for layer in entries:
        if type(layer) in (cache.KVCache, cache.PreallocKVCache):
            if layer.keys is None or layer.values is None:
                return None
            rows.append(min(layer.keys.shape[2], layer.values.shape[2]))
        elif type(layer) is TurboQuantKVCache:
            rows.append(layer.packed_capacity())
        elif type(layer) is not cache.ArraysCache:
            # Custom/windowed layouts have separate retention contracts.
            return None
    if not rows:
        return None
    # The serial byte estimate rounds up to allocation steps. Replay can use
    # the rows already present in every layer up to the served context limit.
    if context_limit is not None:
        rows.append(context_limit)
    return min(rows)


def _prefill_canonical_suffix(
    model, tracked_cache, prefix_ids, canonical_ids, gen_kwargs
) -> None:
    """Fork (M48): extend the retired session cache by the canonical assistant
    tokens — a prompt-only ``generate_step`` (``max_tokens=0``, no drafter, no
    sampling) on the live cache, with the request's cache-shaping kwargs only.

    Positions are ABSOLUTE (review P1): the embedding helpers of RoPE-index
    models derive positions from the tokens they see, which here is the suffix
    alone, so the metadata is primed from the FULL sequence exactly as the
    cached-prefix reuse path does (``_prime_cached_prefix_rope_state``); the
    language model then slices it at the cache offset."""
    ck = {k: gen_kwargs[k] for k in _CANONICAL_PREFILL_KWARGS if k in gen_kwargs}
    full_ids = mx.array(
        [[int(t) for t in prefix_ids] + [int(t) for t in canonical_ids]]
    )
    # M87 s2 (scope 5): the positions of a prefix with media come from its
    # grids and timing, as in the cold run; the media themselves are not read.
    rope = {
        k: gen_kwargs[k]
        for k in ("image_grid_thw", "video_grid_thw", "second_per_grid_ts")
        if gen_kwargs.get(k) is not None
    }
    if not _prime_cached_prefix_rope_state(model, full_ids, None, rope):
        raise RuntimeError(
            "could not prime absolute RoPE positions for the canonical prefill"
        )
    ck.update({k: rope[k] for k in ("position_ids", "rope_deltas") if k in rope})
    for _ in generate_step(
        mx.array([list(canonical_ids)]),
        model,
        None,
        None,
        prompt_cache=tracked_cache,
        max_tokens=0,
        temperature=0.0,
        **ck,
    ):
        pass
    mx.eval([c.state for c in tracked_cache])


def generate(
    model: nn.Module,
    processor: ProcessorLike | PreTrainedTokenizer,
    prompt: str,
    image: Union[str, List[str], None] = None,
    audio: Union[str, List[str], None] = None,
    video: Union[str, List[str], None] = None,
    verbose: bool = False,
    **kwargs: Unpack[GenerateKwargs],
) -> GenerationResult:
    """
    Generate text from the model.

    Args:
       model (nn.Module): The language model.
       tokenizer (PreTrainedTokenizer): The tokenizer.
       prompt (str): The string prompt.
       temperature (float, optional): Sampling temperature. Unset temperature,
           top_p, and top_k use the checkpoint defaults, then 0.0, 1.0, and 0.
           An explicit temperature overrides the checkpoint's do_sample flag.
       max_tokens (int): The maximum number of tokens (default 100).
       verbose (bool): If ``True``, print tokens and timing information
           (default ``False``).
       formatter (Optional[Callable]): A function which takes a token and a
           probability and displays it.
       repetition_penalty (float, optional): The penalty factor for repeating tokens.
       repetition_context_size (int, optional): The number of tokens to consider for repetition penalty.
    """

    if verbose:
        print("=" * 10)
        files = []
        if image is not None:
            files.extend(image)
        if audio is not None:
            files.extend(audio)
        if video is not None:
            files.extend(video if isinstance(video, list) else [video])

        print(f"Files: {files}", "\n")

        print("Prompt:", prompt)

    text = ""
    last_response = None

    eos_tokens = kwargs.get("eos_tokens", None)
    stopping_criteria = kwargs.get("stopping_criteria", None)

    # Get the tokenizer
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    diffusion_output = DiffusionOutputHandler(model, kwargs, verbose)

    # Add custom EOS tokens to the stopping criteria
    if eos_tokens is not None:
        tokenizer.stopping_criteria.add_eos_token_ids(eos_tokens)

    # Use custom stopping criteria
    elif stopping_criteria is not None:
        if isinstance(stopping_criteria, StoppingCriteria) or callable(
            stopping_criteria
        ):
            tokenizer.stopping_criteria = stopping_criteria
        else:
            raise ValueError(
                "stopping_criteria must be an instance of StoppingCriteria or a callable"
            )
    else:
        tokenizer.stopping_criteria.reset(model.config.eos_token_id)

    for response in stream_generate(
        model, processor, prompt, image, audio, video, verbose=verbose, **kwargs
    ):
        if response.is_draft:
            diffusion_output.handle_draft(response)
            last_response = response
            continue

        if (
            verbose
            and not response.text_already_printed
            and not diffusion_output.handle_text(response.text)
        ):
            print(response.text, end="", flush=True)
        text += response.text
        last_response = response

    clean_output = getattr(processor, "clean_output", None)
    if callable(clean_output):
        text = clean_output(text)

    if last_response is None:
        # Fork (M87 s1): the process high-water accumulator.
        return GenerationResult(text=text, peak_memory=_process_peak_memory_gb())

    if verbose:
        diffusion_output.finish(text)
        print("\n" + "=" * 10)
        if len(text) == 0:
            print("No text generated for this prompt")
        print(
            f"Prompt: {last_response.prompt_tokens} tokens, "
            f"{last_response.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"Generation: {last_response.generation_tokens} tokens, "
            f"{last_response.generation_tps:.3f} tokens-per-sec"
        )
        print(f"Peak memory: {last_response.peak_memory:.3f} GB")

    return GenerationResult(
        text=text,
        token=last_response.token,
        token_ids=last_response.token_ids,
        logprobs=last_response.logprobs,
        prompt_tokens=last_response.prompt_tokens,
        generation_tokens=last_response.generation_tokens,
        total_tokens=last_response.total_tokens,
        prompt_tps=last_response.prompt_tps,
        generation_tps=last_response.generation_tps,
        peak_memory=last_response.peak_memory,
        cached_tokens=last_response.cached_tokens,
        finish_reason=last_response.finish_reason,
        diffusion_canvas_tokens=last_response.diffusion_canvas_tokens,
        diffusion_denoising_steps=last_response.diffusion_denoising_steps,
        diffusion_work_tokens=last_response.diffusion_work_tokens,
        diffusion_canvas_tps=last_response.diffusion_canvas_tps,
        diffusion_work_tps=last_response.diffusion_work_tps,
    )


def main():
    # Fork: PURE ADDITIONS — 17 added lines, 0 removed: the `elif args.draft_kind
    # == "suffix"` arm that builds a SuffixDecodingProposer and passes it as
    # `draft_model`, so upstream's existing dispatch fires with no weights and no
    # extra memory (863441c9). Everything else in this function is upstream's.
    args = parse_arguments()
    output_modality = getattr(args, "output_modality", "text")

    if output_modality == "image":
        run_image_generation_cli(args)
        return
    if output_modality == "video":
        run_video_generation_cli(args)
        return
    if output_modality == "3d":
        run_3d_generation_cli(args)
        return
    if output_modality == "audio":
        if getattr(args, "output", None) is None:
            raise ValueError(
                "--output is required when --output-modality audio is selected"
            )
        if args.chat:
            raise ValueError("--output-modality audio does not support --chat")

    if getattr(args, "seed", None) is not None:
        mx.random.seed(args.seed)

    diffusion_arg_defaults = {
        "max_denoising_steps": None,
        "diffusion_full_canvas": False,
        "diffusion_min_canvas_length": None,
        "diffusion_max_canvas_length": None,
        "diffusion_sampler": "confidence-threshold",
        "threshold": None,
        "min_threshold": None,
        "block_length": None,
        "num_to_transfer": None,
        "max_transfer_per_step": None,
        "editing_threshold": None,
        "max_post_steps": None,
        "stability_steps": None,
        "gen_kwargs": {},
    }
    for name, default in diffusion_arg_defaults.items():
        if not hasattr(args, name):
            setattr(args, name, default)

    if isinstance(args.image, str):
        args.image = [args.image]
    if isinstance(args.audio, str):
        args.audio = [args.audio]
    if isinstance(args.video, str):
        args.video = [args.video]

    model, processor = load(
        args.model,
        args.adapter_path,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        quantize_activations=args.quantize_activations,
        expert_cache_gb=args.expert_cache_gb,
        max_kv_size=args.max_kv_size,
    )
    config = model.config
    args.temperature, args.top_p, args.top_k = resolve_sampling_defaults(
        config,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )

    draft_model = None
    if args.draft_model is not None:
        from ..speculative.drafters import load_drafter, validate_drafter_compatibility

        print(f"Loading drafter ({args.draft_kind or 'auto'}): {args.draft_model}")
        draft_model, resolved_kind = load_drafter(
            args.draft_model,
            kind=args.draft_kind,
            trust_remote_code=args.trust_remote_code,
        )
        if args.draft_kind is None:
            print(f"  → auto-detected --draft-kind={resolved_kind!r}.")
        elif resolved_kind != args.draft_kind:
            print(
                f"  → drafter requires --draft-kind={resolved_kind!r}; "
                f"using {resolved_kind!r} instead of {args.draft_kind!r}."
            )
        args.draft_kind = resolved_kind
        try:
            validate_drafter_compatibility(model, draft_model, args.draft_kind)
        except ValueError as e:
            print(
                "Speculative drafter is incompatible with the target model; "
                f"falling back to autoregressive generation. {e}"
            )
            draft_model = None
            args.draft_kind = None
    elif args.draft_kind == "suffix":
        # Drafter-free speculative decoding: construct the n-gram proposer
        # internally and pass it as ``draft_model`` so the existing dispatch
        # fires. No weights, no extra memory.
        from ..speculative.suffix_decoding import SuffixDecodingProposer

        draft_model = SuffixDecodingProposer(
            min_match=args.suffix_min_match,
            max_draft=args.draft_block_size,
            cooldown=args.draft_cooldown,
        )
        print(
            "Using drafter-free suffix decoding "
            f"(min_match={args.suffix_min_match}, "
            f"max_draft={args.draft_block_size or 'default'}, "
            f"cooldown={args.draft_cooldown or 'off'})."
        )

    prompt = args.prompt

    if args.system:
        prompt = [{"role": "system", "content": args.system}] + (
            prompt if isinstance(prompt, list) else [prompt]
        )

    # Processors without native video support used to drop --video silently:
    # the frames were loaded, the processor ignored the kwarg, and the model
    # hallucinated an answer with no visual input at all. Fall back to sending
    # sampled frames as ordered images (see generate/video.py).
    gen_kwargs_extra = {}
    video_prompt = None
    if args.video:
        from .video import (
            pair_adjacent_frames,
            processor_handles_video,
            resolve_video_inputs,
            sample_video_frames,
            timestamped_frame_messages,
        )

        if not processor_handles_video(processor):
            max_frames = max(2, getattr(args, "video_max_frames", 16) or 16)
            pair_hook = getattr(model, "prepare_video_frame_pairs", None)
            if pair_hook is not None:
                frames, frame_fps = sample_video_frames(
                    args.video, args.fps or 2.0, _video_sampling(args)
                )
                anchors, first_frames, second_frames = pair_adjacent_frames(
                    frames, max_frames
                )
                gen_kwargs_extra.update(pair_hook(processor, second_frames))
                still_count = len(args.image or [])
                args.image = (args.image or []) + first_frames
                user_text = (
                    " ".join(args.prompt)
                    if isinstance(args.prompt, list)
                    else str(args.prompt)
                )
                msgs = timestamped_frame_messages(
                    user_text,
                    args.system,
                    still_count,
                    [a / max(frame_fps, 1e-6) for a in anchors],
                )
                _tok = (
                    processor.tokenizer
                    if hasattr(processor, "tokenizer")
                    else processor
                )
                video_prompt = _tok.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=False
                )
                args.video = None
            else:
                resolution = resolve_video_inputs(
                    processor,
                    args.video,
                    images=args.image,
                    fps=args.fps or 2.0,
                    max_frames=max_frames,
                    sampling=_video_sampling(args),
                )
                print(
                    f"{processor.__class__.__name__} has no native video "
                    f"support; sending {resolution.selected_count} of "
                    f"{resolution.sampled_count} sampled "
                    f"frames as ordered images."
                )
                args.image = resolution.images
                args.video = resolution.videos or None

    num_images = len(args.image) if args.image is not None else 0
    num_audios = len(args.audio) if args.audio is not None else 0

    chat_template_kwargs = {}
    if args.enable_thinking is not None:
        chat_template_kwargs["enable_thinking"] = args.enable_thinking
    if output_modality == "audio":
        chat_template_kwargs["use_tts_template"] = True
    if args.thinking_mode is not None:
        chat_template_kwargs["thinking_mode"] = args.thinking_mode
    if args.reasoning_effort is not None:
        chat_template_kwargs["reasoning_effort"] = args.reasoning_effort
        # Muse Glimmer's chat template reads the reasoning_strength alias.
        chat_template_kwargs["reasoning_strength"] = args.reasoning_effort
    if args.video:
        chat_template_kwargs["video"] = args.video
        chat_template_kwargs["fps"] = args.fps

    if video_prompt is not None:
        prompt = video_prompt
    else:
        prompt = apply_chat_template(
            processor,
            config,
            prompt,
            num_images=num_images,
            num_audios=num_audios,
            **chat_template_kwargs,
        )

    kwargs = {}

    if args.eos_tokens is not None:
        eos_tokens = []
        for token in args.eos_tokens:
            try:
                decoded_token = codecs.decode(token, "unicode_escape")
                eos_tokens.append(decoded_token)
            except (UnicodeDecodeError, UnicodeError):
                eos_tokens.append(token)
        kwargs["eos_tokens"] = eos_tokens

    if args.skip_special_tokens:
        kwargs["skip_special_tokens"] = args.skip_special_tokens

    # Add processor kwargs from JSON
    if args.processor_kwargs:
        kwargs.update(args.processor_kwargs)

    # Add generation kwargs from JSON
    if args.gen_kwargs:
        kwargs.update(args.gen_kwargs)

    # Add thinking kwargs
    if args.enable_thinking is not None:
        kwargs["enable_thinking"] = args.enable_thinking
    if args.thinking_budget is not None:
        kwargs["thinking_budget"] = args.thinking_budget
        kwargs["thinking_end_token"] = args.thinking_end_token
        if args.thinking_start_token is not None:
            kwargs["thinking_start_token"] = args.thinking_start_token

    if args.chat:
        if args.verbose:
            _enable_verbose_logging()

        from ..vision_cache import VisionFeatureCache

        vision_cache = VisionFeatureCache()
        chat = []
        if args.system:
            chat.append({"role": "system", "content": args.system})
        while user := input("User:"):
            chat.append({"role": "user", "content": user})
            prompt = apply_chat_template(
                processor,
                config,
                chat,
                num_images=num_images,
                num_audios=num_audios,
                **chat_template_kwargs,
            )
            response = ""
            print("Assistant:", end="")
            stream_kwargs = {
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "min_p": args.min_p,
                "repetition_penalty": args.repetition_penalty,
                "repetition_context_size": args.repetition_context_size,
                "presence_penalty": args.presence_penalty,
                "presence_context_size": args.presence_context_size,
                "frequency_penalty": args.frequency_penalty,
                "frequency_context_size": args.frequency_context_size,
                "vision_cache": vision_cache,
                **_video_sampling_kwargs(args),
                **kwargs,
            }
            if args.resize_shape is not None:
                stream_kwargs["resize_shape"] = args.resize_shape
            if args.prefill_step_size is not None:
                stream_kwargs["prefill_step_size"] = args.prefill_step_size
            stream_kwargs.update(diffusion_kwargs_from_args(args, config))

            diffusion_output = DiffusionOutputHandler(model, stream_kwargs, True)
            for chunk in stream_generate(
                model,
                processor,
                prompt,
                args.image,
                args.audio,
                args.video,
                **stream_kwargs,
            ):
                if chunk.is_draft:
                    diffusion_output.handle_draft(chunk)
                    continue
                response += chunk.text
                if not diffusion_output.handle_text(chunk.text):
                    print(chunk.text, end="")

            chat.append({"role": "assistant", "content": response})
            diffusion_output.finish(response)
            print()

    else:
        gen_kwargs = {
            **gen_kwargs_extra,
            "image": args.image,
            "audio": args.audio,
            "video": args.video,
            **_video_sampling_kwargs(args),
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "max_tokens": args.max_tokens,
            "repetition_penalty": args.repetition_penalty,
            "repetition_context_size": args.repetition_context_size,
            "presence_penalty": args.presence_penalty,
            "presence_context_size": args.presence_context_size,
            "frequency_penalty": args.frequency_penalty,
            "frequency_context_size": args.frequency_context_size,
            "verbose": args.verbose,
            "max_kv_size": args.max_kv_size,
            "kv_bits": args.kv_bits,
            "kv_key_bits": getattr(args, "kv_key_bits", None),
            "kv_value_bits": getattr(args, "kv_value_bits", None),
            "kv_key_scheme": getattr(args, "kv_key_scheme", None),
            "kv_value_scheme": getattr(args, "kv_value_scheme", None),
            "kv_group_size": args.kv_group_size,
            "kv_quant_scheme": getattr(
                args, "kv_quant_scheme", DEFAULT_KV_QUANT_SCHEME
            ),
            "quantized_kv_start": args.quantized_kv_start,
            **kwargs,
        }
        if args.resize_shape is not None:
            gen_kwargs["resize_shape"] = args.resize_shape
        if args.prefill_step_size is not None:
            gen_kwargs["prefill_step_size"] = args.prefill_step_size
        gen_kwargs.update(diffusion_kwargs_from_args(args, config))
        if draft_model is not None:
            gen_kwargs["draft_model"] = draft_model
            gen_kwargs["draft_kind"] = args.draft_kind
            if args.draft_block_size is not None:
                gen_kwargs["draft_block_size"] = args.draft_block_size

        if args.verbose:
            _enable_verbose_logging()

        generate_fn = generate
        if output_modality == "audio":
            generate_fn = generate_audio
            gen_kwargs["output_audio_path"] = args.output
            gen_kwargs["ref_audio_path"] = args.ref_audio
        result = generate_fn(
            model,
            processor,
            prompt,
            **gen_kwargs,
        )
        if not args.verbose:
            print(result.text)
        if output_modality == "audio":
            print(f"Audio written to {result.path}")

        if draft_model is not None:
            stats = format_speculative_stats(draft_model)
            if stats is not None:
                print(stats)


if __name__ == "__main__":
    print(
        "Calling `python -m mlx_vlm.generate ...` directly is deprecated."
        " Use `mlx_vlm generate` or `python -m mlx_vlm generate` instead."
    )
    main()
