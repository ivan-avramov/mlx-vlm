"""Standalone NumPy child process for the CPU-only worker contract suites.

Install only in a disposable interpreter. Production cache, APC, dispatch,
session routing and the serial worker are imported from the checkout under test.
Unexercised model, CLI and tokenizer dependencies raise if invoked.
"""

import importlib
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace


def run(group, pytest_args):
    if any(name.split(".", 1)[0] in ("mlx", "mlx_vlm") for name in sys.modules):
        raise RuntimeError("Start the NumPy runner in a fresh Python interpreter")
    import numpy as np
    import pytest

    files = {
        "owner": "owner_cases.py",
        "first-request": "first_request_cases.py",
        "packed-checkpoint": "packed_checkpoint_cases.py",
    }
    tests = Path(__file__).resolve().with_name(files[group])
    root = Path(os.environ.get("SABLE_WORKER_SOURCE", tests.parents[2])).resolve()
    assert (root / "mlx_vlm/server/generation.py").is_file()
    sys.path.insert(0, str(root))

    def module(name, directory=None, **attrs):
        result = ModuleType(name)
        if directory is not None:
            result.__path__ = [str(directory)]
        vars(result).update(attrs)
        sys.modules[name] = result
        if "." in name:
            parent, leaf = name.rsplit(".", 1)
            setattr(sys.modules[parent], leaf, result)
        return result

    class ArrayType(type):
        def __instancecheck__(cls, value):
            return isinstance(value, np.ndarray)

    class Array(metaclass=ArrayType):
        def __new__(cls, *args, **kwargs):
            return np.array(*args, **kwargs)

    def unavailable(*args, **kwargs):
        raise AssertionError("unexpected model or accelerator operation in CPU test")

    pkg = root / "mlx_vlm"
    module("mlx", [])
    module("mlx.nn", Module=object)
    module("mlx.utils", tree_reduce=unavailable, tree_map=unavailable)
    stream = SimpleNamespace(device="cpu")
    module(
        "mlx.core",
        array=Array,
        Stream=type(stream),
        eval=lambda *a: None,
        default_device=lambda: "cpu",
        default_stream=lambda _: stream,
        stream=lambda _: nullcontext(),
        clear_cache=lambda: None,
        metal=SimpleNamespace(is_available=lambda: False),
        get_peak_memory=lambda: 0,
        device_info=lambda: {},
        **{
            name: getattr(np, name)
            for name in (
                "arange",
                "zeros",
                "ones",
                "take",
                "concatenate",
                "uint32",
                "float16",
                "float32",
                "int32",
                "int64",
            )
        },
        contiguous=np.ascontiguousarray,
        compile=lambda f: f,
        async_eval=lambda *a: None,
        logsumexp=lambda x, axis, keepdims: np.logaddexp.reduce(
            x, axis=axis, keepdims=keepdims
        ),
        get_active_memory=lambda: 0,
        get_cache_memory=lambda: 0,
    )
    module("transformers", [], PreTrainedTokenizer=object)
    module("transformers.utils", [])
    module(
        "transformers.utils.chat_parsing",
        [],
        ResponseParser=unavailable,
        parse_response=unavailable,
    )
    module(
        "transformers.utils.chat_parsing.response_templates",
        load_response_template=unavailable,
    )
    for path in ("", "models", "generate", "server", "speculative"):
        module("mlx_vlm" + ("." + path if path else ""), pkg / path)
    stubs = {
        "turboquant": "BatchTurboQuantKVCache HybridQuantKVCache TurboQuantKVCache turboquant_enabled _state_length",
        "models.epicache": "EpiCacheKVCache",
        "speculative.common": "SPECULATION_FALLBACKS",
        "prompt_utils": "apply_chat_template cached_special_token_encode detect_thinking_format prompt_is_inside_thinking prewarm_special_token_encodes _encode_retrying_on_borrow_error get_cache_alignment_kwargs ThinkingFormat _normalize_tool_message extract_text_from_content normalize_image_content",
        "tokenizer_utils": "make_streaming_detokenizer _ServerTokenStreamer",
        "speculative.utils": "format_speculative_stats speculative_stats_since speculative_stats_snapshot make_speculative_batch make_speculative_prompt_cache run_speculative_rounds run_speculative_server_rounds speculative_hidden_state speculative_prefill_kwargs",
        "utils": "StoppingCriteria ThinkingBudgetCriteria load prepare_inputs should_add_special_tokens resolve_eos_token_ids sanitize_strict_json group_images_by_shape",
        "vision_cache": "processed_image_key",
        "generate.audio": "generate_audio",
        "generate.image": "DEFAULT_IMAGE_SIZE DEFAULT_IMAGE_TASK run_image_generation_cli ImageGenerationRequest generate_image parse_size",
        "generate.edit_image": "ImageEditRequest edit_image",
        "generate.video": "resolve_video_inputs",
        "generate.three_d": "run_3d_generation_cli",
        "generate.video_generation": "DEFAULT_VIDEO_STEPS run_video_generation_cli",
        "generate.diffusion": "DEFAULT_DIFFUSION_CONFIDENCE_THRESHOLD DiffusionOutputHandler diffusion_kwargs_from_args stream_diffusion_generate_from_kwargs",
        "sample_utils": "apply_min_p apply_top_p apply_p_less apply_top_n_sigma apply_typical_p greedy_argmax apply_top_k clamp_temperature make_logits_processors make_sampler top_p_sampling",
        "structured": "ThinkingAwareLogitsProcessor build_json_schema_logits_processor",
    }
    for path, names in stubs.items():
        module("mlx_vlm." + path, **{n: unavailable for n in names.split()})
    sys.modules["mlx_vlm.prompt_utils"].USER_TURN_OPEN_MARKERS = ("<|im_start|>user",)
    sys.modules["mlx_vlm.generate.diffusion"].is_diffusion_model = lambda *a: False
    module(
        "mlx_vlm.prefill_profile",
        from_env=lambda: None,
        finalizing=lambda _: nullcontext(),
    )
    for family in ("qwen3_vl", "qwen3_5"):
        module("mlx_vlm.models." + family, pkg / "models" / family)

    class NoDraftPrefill:
        def __init__(self, kind, drafter):
            assert drafter is None
            self.kwargs = {}

        def append(self, outputs):
            pass

    sys.modules["mlx_vlm.speculative.utils"].SpeculativePrefill = NoDraftPrefill
    tq = sys.modules["mlx_vlm.turboquant"]
    for kind in ("HybridQuantKVCache", "TurboQuantKVCache", "BatchTurboQuantKVCache"):
        setattr(tq, kind, type(kind, (), {"__init__": unavailable}))
    sampling = sys.modules["mlx_vlm.sample_utils"]
    sampling.clamp_temperature = lambda t: t
    sampling.make_logits_processors = lambda *a, **kw: []
    sampling.make_sampler = lambda **kw: lambda scores: np.argmax(scores, axis=-1)
    gen = sys.modules["mlx_vlm.generate"]
    common = importlib.import_module("mlx_vlm.generate.common")
    dispatch = importlib.import_module("mlx_vlm.generate.dispatch")
    for source in (common, dispatch):
        for name in vars(source):
            if name.startswith("DEFAULT_") or name in (
                "wired_limit",
                "stream_generate",
                "PromptCacheState",
            ):
                setattr(gen, name, getattr(source, name))
    gen.BatchGenerator = gen._make_cache = gen.generate = unavailable
    gen.normalize_resize_shape = dispatch.normalize_resize_shape
    sys.modules["mlx_vlm.generate.image"].DEFAULT_IMAGE_SIZE = 512
    prompt_utils = sys.modules["mlx_vlm.prompt_utils"]
    prompt_utils.THINKING_FORMATS = ()
    module(
        "mlx_vlm.tools",
        pkg / "tools",
        process_tool_calls=unavailable,
        _infer_tool_parser_from_processor=unavailable,
        load_tool_module=unavailable,
        _prepare_chat_tool_choice=unavailable,
    )
    for path in (
        "apc",
        "apc_adapters",
        "apc_coordinator",
        "models.cache",
        "generate.ar",
        "generate.dispatch",
        "server.generation",
        "server.session_manager",
    ):
        loaded = importlib.import_module("mlx_vlm." + path)
        assert Path(loaded.__file__).resolve() == pkg / (path.replace(".", "/") + ".py")
    return pytest.main(
        [
            "--noconftest",
            "--import-mode=importlib",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            str(tests),
            *pytest_args,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1], sys.argv[2:]))
