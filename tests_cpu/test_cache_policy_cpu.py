"""CPU dispatch policy regression tests. No MLX model or accelerator is loaded."""

import ast
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def source_root():
    if value := os.environ.get("SABLE_WORKER_SOURCE"):
        return Path(value)
    return next(
        p
        for p in Path(__file__).resolve().parents
        if (p / "mlx_vlm/generate/dispatch.py").is_file()
    )


@pytest.mark.parametrize(
    "miss_only,hit,primed,expect_checkpoint,skipped",
    [
        (None, True, True, True, 3),
        (True, True, True, False, 3),
        (None, False, True, True, 0),
        (True, False, True, True, 0),
        (True, True, False, True, 0),
    ],
)
def test_effective_prefix_and_checkpoint_policy(
    miss_only, hit, primed, expect_checkpoint, skipped, caplog, monkeypatch
):
    monkeypatch.delenv("MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER", raising=False)
    path = source_root() / "mlx_vlm/generate/dispatch.py"
    stream = next(
        n
        for n in ast.parse(path.read_text()).body
        if getattr(n, "name", None) == "stream_generate"
    )
    source = ast.Module(
        [ast.ImportFrom("__future__", [ast.alias("annotations")], 0), stream], []
    )
    tokens = [10, 20, 30, 40, 50, 60]
    state = SimpleNamespace(cache=None, clear=Mock())
    coord = SimpleNamespace(
        enabled=True,
        is_checkpoint=True,
        prepare_prefill=Mock(),
        lookup=Mock(return_value={"prefix_len": 3, "warm_cache": [1]} if hit else None),
        materialize_single=Mock(return_value=[1]),
        checkpoint_lengths=Mock(return_value=[4]),
        store_checkpoint=Mock(),
    )
    coordinator = SimpleNamespace(
        multimodal_token_ids_from_config=lambda *_: [],
        media_safe_prefix_min=lambda *_: 0,
        APCCoordinator=lambda *_: coord,
        hash_image_payload=lambda **kw: 0,
        semantic_extra_hash=lambda **kw: 17,
        video_timing_key=lambda _: (),
    )

    class AtDecoder(Exception):
        pass

    def decode(ids, *args, **kwargs):
        assert ids.tolist() == [tokens[skipped:]]
        cb = kwargs["prompt_cache_checkpoint"]
        assert callable(cb) == expect_checkpoint
        assert kwargs["prompt_cache_checkpoint_lengths"] == (
            [4 - skipped] if expect_checkpoint else []
        )
        if cb:
            cb(4 - skipped, ["checkpoint"])
            coord.store_checkpoint.assert_called_once_with(
                tokens[:4], ["checkpoint"], extra_hash=17
            )
        raise AtDecoder

    env = dict(
        # The patched AST runs synchronously on the NumPy CPU stand-in.
        os=os,
        on_generation_stream=lambda function: function,
        DEFAULT_THINKING_END_TOKEN="end",
        DEFAULT_THINKING_START_TOKEN="start",
        _prepare_generation_inputs=lambda *_: (np.asarray([tokens]), None, None, None),
        _apc=coordinator,
        is_diffusion_model=lambda *_: False,
        _prime_cached_prefix_rope_state=lambda *_: primed,
        kv_quant_from_legacy=lambda *_: None,
        cache=SimpleNamespace(make_prompt_cache=lambda *a, **kw: ["fresh"]),
        wired_limit=lambda *a: nullcontext(),
        _get_generation_stream=lambda: None,
        make_streaming_detokenizer=lambda *_: object(),
        generate_step=decode,
        logger=logging.getLogger("cpu_worker_dispatch"),
    )
    exec(compile(ast.fix_missing_locations(source), str(path), "exec"), env)
    kwargs = {"prompt_cache_state": state, "apc_manager": object()}
    if miss_only is not None:
        kwargs["_apc_checkpoint_on_miss_only"] = miss_only
    model = SimpleNamespace(config=SimpleNamespace(), language_model=object())
    with (
        caplog.at_level(logging.INFO, logger="cpu_worker_dispatch"),
        pytest.raises(AtDecoder),
    ):
        next(env["stream_generate"](model, SimpleNamespace(), "synthetic", **kwargs))
    logs = [r for r in caplog.records if "Prefix Cache Telemetry" in r.getMessage()]
    assert len(logs) == 1
    assert (
        f"Total Prompt: 6 | Skipped Context: {skipped} | Prompt Delta: {6-skipped}"
        in logs[0].getMessage()
    )
    assert coord.lookup.call_count == 1
