"""Serial server to real stream dispatch and upstream checkpoint selection on CPU."""

import ast
import logging
import os
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from test_serial_text_cpu import APC, PKG, bind, selected

pytest_plugins = ("test_serial_text_cpu",)


@pytest.mark.parametrize(
    "toggle,anchor,learned,eligible,expected",
    [
        (None, 52, 0, True, [48, 62]),
        ("true", 52, 0, True, [48, 62]),
        ("0", 52, 33, True, [33, 62]),
        ("1", 52, 33, True, [52, 62]),
        ("1", None, 33, True, [33, 62]),
        ("1", 66, 0, True, [48, 62]),
        ("1", 3, 0, True, [48, 62]),
        ("1", 52, 0, False, []),
        pytest.param("1", "borrowed", 33, True, [33, 62], id="prefix-encode-borrowed"),
        pytest.param("1", "mixed", 0, True, [48, 62], id="quoted-phi-in-qwen"),
        pytest.param("1", "repeat", 33, True, [40, 62], id="repeated-qwen"),
    ],
)
def test_serial_dispatch_selects_restorable_checkpoints(
    modules, route, monkeypatch, toggle, anchor, learned, eligible, expected
):
    host, req = route
    if toggle is None:
        monkeypatch.delenv("MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER", raising=False)
    else:
        monkeypatch.setenv("MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER", toggle)
    host.model = SimpleNamespace(config=SimpleNamespace(), language_model=object())
    host.processor = SimpleNamespace()
    manager = host.apc_manager
    manager.checkpoint_interval_tokens = 16
    manager.exact_cache_guard_tokens = 2
    manager.exact_cache_min_tokens = 8
    manager._exact_cache_max = 2
    manager.block_size = 4
    manager.checkpoint_prefix_length = lambda *a, **kw: learned
    manager.has_serial_root = lambda *a, **kw: False
    manager.memory_plan = SimpleNamespace(
        has_serial_layout=lambda: False, serial_capacity_floor=0
    )
    manager.prepare_serial_cold = lambda *_: True
    if not eligible:
        manager.disk = object()

    apc = modules.apc
    bind(
        apc,
        selected(
            APC,
            [
                "adjust_prefix_to_text_suffix_boundary",
                "media_safe_prefix_min",
                "media_token_spans",
                "serial_cache_boundary",
            ],
        ),
        APC,
    )
    coord_path = PKG / "apc_coordinator.py"
    bind(
        apc,
        selected(
            coord_path, ["checkpoint_len", "checkpoint_lengths"], "APCCoordinator"
        ),
        coord_path,
    )
    resident = []
    coord = SimpleNamespace(
        manager=manager,
        enabled=True,
        is_checkpoint=True,
        prepare_prefill=lambda *_: None,
        lookup=lambda *a, **kw: None,
        probe_serial_exact=lambda *a, **kw: [],
    )
    coord.checkpoint_len = lambda *a: apc.checkpoint_len(coord, *a)
    coord.checkpoint_lengths = lambda *a, **kw: apc.checkpoint_lengths(coord, *a, **kw)

    def store_checkpoint(ids, cache, **kwargs):
        resident.append(tuple(ids))
        return True

    coord.store_checkpoint = store_checkpoint
    apc.APCCoordinator = lambda *_: coord
    apc.multimodal_token_ids_from_config = lambda _: set()
    apc.video_timing_key = lambda _: ()
    apc.hash_image_payload = lambda **_: 0
    apc.semantic_extra_hash = lambda **_: 0

    dispatch = sys.modules["sable_cpu.generate"]
    path = PKG / "generate/dispatch.py"
    dispatch.on_generation_stream = lambda fn: fn
    bind(
        dispatch,
        selected(
            path, ["_probe_live_prefix", "_select_serial_prefix", "stream_generate"]
        ),
        path,
    )
    qwen = "<|im_start|>user\n"
    phi = "<|user|>\n"
    if anchor == "mixed":
        rendered = ("x" * 10 + qwen + "quote this header: " + phi).ljust(64, ".")
    elif anchor == "repeat":
        rendered = (
            ("x" * 8 + qwen + "first<|im_end|>").ljust(40, ".") + qwen + "latest"
        ).ljust(64, ".")
    elif anchor == "borrowed":
        rendered = ("x" * 20 + qwen + "question").ljust(64, ".")
    else:
        rendered = (
            "x" * 10 + qwen + "question" if anchor is not None else "no user header"
        )
    ids = list(map(ord, rendered)) if isinstance(anchor, str) else list(range(64))
    assert len(ids) == 64

    def encode_prefix(text, **kwargs):
        if anchor == "borrowed":
            raise RuntimeError("Already borrowed")
        if isinstance(anchor, str):
            return list(map(ord, text))
        return list(range(anchor))

    host.processor.encode = encode_prefix
    # Load the production marker registry, scanner and retrying encoder into
    # the synthetic package without importing MLX or loading a tokenizer.
    prompt_utils = ModuleType("sable_cpu.prompt_utils")
    monkeypatch.setitem(sys.modules, prompt_utils.__name__, prompt_utils)
    prompt_path = PKG / "prompt_utils.py"
    marker_assignment = next(
        n
        for n in ast.parse(prompt_path.read_text()).body
        if isinstance(n, ast.AnnAssign)
        and getattr(n.target, "id", None) == "USER_TURN_OPEN_MARKERS"
    )
    prompt_utils.USER_TURN_OPEN_MARKERS = ast.literal_eval(marker_assignment.value)
    prompt_utils.logger = logging.getLogger(__name__)
    prompt_utils.time = SimpleNamespace(sleep=lambda _: None)
    bind(
        prompt_utils,
        selected(prompt_path, ["_encode_retrying_on_borrow_error"]),
        prompt_path,
    )
    common_path = PKG / "generate/common.py"
    common = ModuleType("sable_cpu.generate.common")
    common.__package__ = "sable_cpu.generate"
    common._encode_retrying_on_borrow_error = (
        prompt_utils._encode_retrying_on_borrow_error
    )
    monkeypatch.setitem(sys.modules, common.__name__, common)
    bind(
        common,
        selected(common_path, ["_compute_anchor_before_latest_user_offset"]),
        common_path,
    )
    dispatch._compute_anchor_before_latest_user_offset = (
        common._compute_anchor_before_latest_user_offset
    )
    dispatch.USER_TURN_OPEN_MARKERS = prompt_utils.USER_TURN_OPEN_MARKERS
    dispatch._prepare_generation_inputs = lambda *a: (np.array([ids]), None, None, None)
    dispatch._get_generation_stream = lambda: None
    dispatch.is_diffusion_model = lambda *a: False
    dispatch.wired_limit = lambda *a: nullcontext()
    dispatch.make_streaming_detokenizer = lambda *_: None
    dispatch.DEFAULT_THINKING_START_TOKEN = dispatch.DEFAULT_THINKING_END_TOKEN = ""
    dispatch._apc, dispatch.os, dispatch.sys = apc, os, sys
    dispatch.DEFAULT_MAX_TOKENS = dispatch.DEFAULT_PREFILL_STEP_SIZE = 32
    dispatch.logger = SimpleNamespace(info=lambda *a: None)
    dispatch.cache = SimpleNamespace(
        make_prompt_cache=lambda *a, **kw: [], KVCache=modules.cache.KVCache
    )

    # Capture the callback contract immediately before tensor prefill.
    class PrefillReached(Exception):
        pass

    def prefill(*args, **kwargs):
        for length in kwargs["prompt_cache_checkpoint_lengths"]:
            kwargs["prompt_cache_checkpoint"](length, [SimpleNamespace(offset=length)])
        raise PrefillReached()

    dispatch.generate_step = prefill
    modules.gen.logger = SimpleNamespace(error=lambda *a, **kw: None)
    host.serial_before_user = host._serial_before_user_configured()
    req.prompt, req.prompt_tokens = rendered, 64
    modules.gen._process_serial_request(host, req)
    assert isinstance(req.rqueue.get_nowait(), modules.gen.KeepAlive)
    error = req.rqueue.get_nowait()
    assert isinstance(error, PrefillReached), repr(error)
    assert [len(tokens) for tokens in resident] == expected
    if anchor == 52 and eligible and learned in (0, 33):

        def restored_at(divergence):
            query = tuple(ids[:divergence] + [-1] + ids[divergence + 1 :])
            return max(
                (
                    apc._checkpoint_match_len(query, tokens, 63, 4, False)
                    for tokens in resident
                ),
                default=0,
            )

        assert restored_at(52) == expected[0]
        assert restored_at(50) == (0 if expected[0] > 50 else expected[0])
