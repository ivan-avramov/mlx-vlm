"""Optional canonical history must fit the same context as the completed chat."""

import asyncio
import importlib
import json
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy

import httpx
import mlx.core as mx
import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from mlx_vlm import apc
from mlx_vlm import turboquant as tq
from mlx_vlm.generate import common
from mlx_vlm.models.cache import PreallocKVCache
from mlx_vlm.models.qwen3_5 import Model, ModelConfig
from mlx_vlm.models.qwen3_5.config import TextConfig, VisionConfig
from mlx_vlm.server import generation, session_manager
from mlx_vlm.tokenizer_utils import NaiveStreamingDetokenizer
from mlx_vlm.utils import StoppingCriteria

app = importlib.import_module("mlx_vlm.server.app").app
openai = importlib.import_module("mlx_vlm.server.openai")
LIMIT, BUDGET = 512, 3


def tokenizer():
    special = ["<unk>", "<eos>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    vocab = special + ["user", "assistant", "Invoice.", "note", "Report.", "edit"]
    vocab += [f"word{i}" for i in range(256 - len(vocab))]
    backend = Tokenizer(
        models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<eos>",
        additional_special_tokens=special[2:],
    )
    tk.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}"
        "{% if m.role == 'assistant' %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}"
        "{% if m.content is string %}{{ m.content }}{% else %}"
        "{% for item in m.content %}{{ item.text }}{% endfor %}{% endif %}{{ '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{% endif %}"
    )
    tk.detokenizer = NaiveStreamingDetokenizer(tk)
    tk.stopping_criteria = StoppingCriteria([1], tk)
    return tk


def tiny_model():
    mx.random.seed(404)
    text = TextConfig(
        model_type="qwen3_5_text",
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=32,
        num_hidden_layers=2,
        full_attention_interval=2,
        rms_norm_eps=1e-6,
        linear_num_value_heads=1,
        linear_num_key_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        vocab_size=256,
        max_position_embeddings=2048,
        rope_parameters={
            "type": "default",
            "rope_theta": 100000,
            "mrope_section": [1, 1, 2],
            "partial_rotary_factor": 0.25,
        },
    )
    vision = VisionConfig(
        depth=0,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=32,
        num_heads=1,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    model = Model(
        ModelConfig(
            text_config=text, vision_config=vision, model_type="qwen3_5", vocab_size=256
        )
    )
    model.set_dtype(mx.float16)
    model.eval()
    return model


def _clear_turboquant_kernel_caches():
    # Fork: kernel factories cache None while Metal is patched unavailable.
    for name, value in vars(tq).items():
        if "_kernel" in name and hasattr(value, "cache_clear"):
            value.cache_clear()


@contextmanager
def worker(processor, model_factory, serial, packed, floor):
    try:
        with _worker(processor, model_factory, serial, packed, floor) as pair:
            yield pair
    finally:
        _clear_turboquant_kernel_caches()


@contextmanager
def _worker(processor, model_factory, serial, packed, floor):
    with pytest.MonkeyPatch.context() as patch:
        for key, value in {
            "APC_ENABLED": int(serial),
            "MLX_VLM_SERIAL_TEXT_APC": int(serial),
            "APC_DEFAULT_TENANT": "oracle-owner",
            "KV_PREALLOC_TOKENS": floor,
            "MAX_KV_SIZE": LIMIT,
            "MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER": 0,
            "APC_EXACT_MIN_TOKENS": 2,
            "MIN_OUTPUT_TOKENS": 1,
        }.items():
            patch.setenv(key, str(value))
        patch.setattr(session_manager, "_session_caches", OrderedDict())
        patch.setattr(session_manager, "_session_cache_max", 8)
        patch.setattr(common, "_SESSION_SHRINK_ON_RETIRE", True)
        patch.setattr(common, "_SESSION_RETAIN_PROMPT_END", True)
        patch.setattr(mx.metal, "is_available", lambda: False)
        patch.setattr(
            mx, "device_info", lambda: {"max_recommended_working_set_size": 16 << 30}
        )
        patch.setattr(mx, "get_active_memory", lambda: 1 << 30)
        patch.setattr(mx, "get_cache_memory", lambda: 0)
        patch.setattr(apc, "_free_ram_bytes", lambda: 16 << 30)
        manager = (
            apc.APCManager(
                num_blocks=8,
                block_size=2,
                overrides={
                    "memory_reserve_gb": 1,
                    "memory_max_gb": 1,
                    "checkpoint_entries": 16,
                    "checkpoint_interval_tokens": 16384,
                },
            )
            if serial
            else None
        )

        def resources(*args, **kw):
            mx.set_default_device(mx.cpu)
            model = model_factory()
            mx.eval(model.parameters())
            return model, processor, model.config

        patch.setattr(generation, "load_model_resources", resources)
        host = generation.ResponseGenerator(
            "oracle-qwen",
            apc_manager=manager,
            draft_loader=None,
            kv_bits=4 if packed else None,
            kv_quant_scheme="turboquant",
            quantized_kv_start=0,
            prefill_step_size=256,
        )
        try:
            host.wait_until_ready(timeout=30)
            assert host.serial_prefix_policy() == serial
            assert generation.get_configured_context_limit() == LIMIT
            patch.setattr(openai.runtime, "response_generator", host)
            patch.setattr(
                openai,
                "get_cached_model",
                lambda *a, **kw: (host.model, processor, host.model.config),
            )
            yield host, patch
        finally:
            host.stop_and_join()


def send(messages, chat="edge", owner="oracle-owner"):
    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/chat/completions",
                headers={"x-apc-tenant": owner, "x-mlx-vlm-chat-id": chat},
                json=dict(
                    model="oracle-qwen",
                    messages=messages,
                    temperature=0,
                    max_tokens=BUDGET,
                    enable_thinking=False,
                    stream=True,
                    stream_options={"include_usage": True},
                ),
            )

    response = asyncio.run(request())
    assert response.status_code == 200, response.text[:500]
    frames = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert frames.pop() == "[DONE]"
    data = list(map(json.loads, frames))
    assert all("error" not in item for item in data), data[-1]
    choices = [c for item in data for c in item.get("choices", [])]
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["length"]
    (usage,) = [item["usage"] for item in data if item.get("usage")]
    assert usage["completion_tokens"] == BUDGET
    return "".join(c["delta"].get("content") or "" for c in choices), usage


def active_state(host, serial, chat):
    if serial:
        return host._serial_prefix_state
    return session_manager._session_caches[chat]["state"]


def arrays(tree):
    if isinstance(tree, mx.array):
        yield np.asarray(tree).copy()
    elif isinstance(tree, (tuple, list)):
        for value in tree:
            yield from arrays(value)


def fingerprint(cache):
    return [
        (a.shape, a.dtype.str, a.tobytes())
        for entry in cache
        for a in arrays(entry.state)
    ]


def exercise(processor, model_factory, serial, packed, floor, control=False):
    tk = getattr(processor, "tokenizer", processor)
    writes, generations = [], []
    with worker(processor, model_factory, serial, packed, floor) as (host, patch):

        def render(messages):
            return openai.apply_chat_template(
                processor,
                host.model.config,
                messages,
                num_images=0,
                num_audios=0,
                tools=None,
                enable_thinking=False,
                **openai.get_cache_alignment_kwargs(),
            )

        def encode(text):
            return tk.encode(text, add_special_tokens=False)

        def padded(target):
            msgs = [{"role": "user", "content": "Invoice."}]
            msgs[0]["content"] += " note" * (target - len(encode(render(msgs))))
            assert len(encode(render(msgs))) == target
            return msgs

        # A sibling session for legacy, or an independent immutable namespace for APC.
        if serial:
            layer = PreallocKVCache(prealloc_tokens=256)
            k = mx.ones((1, 1, 19, 8), dtype=mx.float16)
            layer.update_and_fetch(k, k)
            assert host.apc_manager.store_exact_cache(
                tuple(range(19)), [layer], serial_root=True, extra_hash=937
            )

            def sibling():
                (row,) = [
                    r
                    for r in host.apc_manager._exact_cache.values()
                    if r.extra_hash == 937
                ]
                return tuple(row.token_ids), fingerprint(row.prompt_cache)

        else:
            send(padded(45), "sibling", "other-owner")

            def sibling():
                state = active_state(host, False, "sibling")
                return tuple(state.token_ids), fingerprint(state.cache)

        preserved = sibling()
        cls = tq.TurboQuantKVCache if packed else PreallocKVCache
        native_write = cls.update_and_fetch

        def trace(entry, k, v):
            assert mx.default_device() == mx.cpu
            start = entry.offset
            old = (
                tq._state_length(entry.keys)
                if packed
                else (entry.keys.shape[2] if entry.keys is not None else 0)
            )
            result = native_write(entry, k, v)
            new = tq._state_length(entry.keys) if packed else entry.keys.shape[2]
            writes.append((start, int(k.shape[2]), old, new))
            return result

        patch.setattr(cls, "update_and_fetch", trace)
        api = importlib.import_module("mlx_vlm.generate")
        stream = api.stream_generate

        def observed(*args, **kwargs):
            for chunk in stream(*args, **kwargs):
                if not chunk.finish_reason:
                    generations.append(int(chunk.token))
                yield chunk

        patch.setattr(api, "stream_generate", observed)
        messages = padded(LIMIT - BUDGET - int(control))
        answer, usage = send(messages)
        ids = encode(render(messages))
        assert answer.strip() and usage["prompt_tokens"] == len(ids)
        assert usage["total_tokens"] == len(ids) + BUDGET
        initial_writes, generated = list(writes), list(generations)
        echo = messages + [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "Report."},
        ]
        full = render(echo)
        expected = encode(full[: full.rindex("<|im_start|>user")])
        assert (len(expected) <= LIMIT) == bool(control), (
            len(ids),
            len(expected),
            answer,
        )
        if control:
            assert len(expected) == LIMIT
        state = active_state(host, serial, "edge")
        retained = list(state.token_ids or [])
        offsets_ok = (state.cache is None and not retained) or (
            state.cache is not None and state.cache[-1].offset == len(retained)
        )
        saved = fingerprint(state.cache) if state.cache else []
        assert sibling() == preserved
        # The original history fills context. A real follow-up fits after the client
        # shortens its first message. Then edit its final user turn on the same chat.
        next_messages = padded(170) + echo[1:]
        later = deepcopy(next_messages)
        later[-1]["content"] = "Report. edit note"
        comparisons = [(messages, answer, usage, generated)]
        for query in (next_messages, later):
            generations.clear()
            content, info = send(query)
            comparisons.append((query, content, info, list(generations)))
            assert sibling() == preserved
    for index, (query, content, info, tokens) in enumerate(comparisons):
        with worker(processor, model_factory, serial, packed, floor) as (
            cold,
            cold_patch,
        ):
            # Reconstruct the exact safely retained prefix on a pristine worker.
            # For this single-user shape the only pre-generation anchor is 0.
            verify_retained = index == 0 and 0 < len(retained) <= LIMIT
            if verify_retained:
                assert ids == retained[: len(ids)]
                canonical = openai._canonical_assistant_suffix

                def independent_suffix(**kwargs):
                    rendered = canonical(**kwargs) or []
                    width = len(retained) - kwargs["boundary"]
                    assert (
                        width >= 0
                        and list(rendered[:width]) == retained[kwargs["boundary"] :]
                    )
                    return rendered[:width]

                cold_patch.setattr(
                    openai, "_canonical_assistant_suffix", independent_suffix
                )
            cold_tokens = []
            with pytest.MonkeyPatch.context() as obs:

                def record(*a, **kw):
                    for chunk in stream(*a, **kw):
                        if not chunk.finish_reason:
                            cold_tokens.append(int(chunk.token))
                        yield chunk

                obs.setattr(api, "stream_generate", record)
                reference, cold_usage = send(query)
            if verify_retained:
                oracle_state = active_state(cold, serial, "edge")
                assert oracle_state.token_ids == retained
                assert fingerprint(oracle_state.cache) == saved
            assert len(tokens) == BUDGET and tokens == cold_tokens
            assert content == reference
            assert all(
                info[k] == cold_usage[k]
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
    # The receipt also permits a differential against the previous source build.
    print(
        "native_capacity_result",
        json.dumps(
            dict(
                serial=serial,
                packed=packed,
                floor=floor,
                gap=int(control),
                cases=[
                    dict(
                        content=content,
                        tokens=tokens,
                        prompt=info["prompt_tokens"],
                        completion=info["completion_tokens"],
                    )
                    for _, content, info, tokens in comparisons
                ],
                canonical_end=len(expected),
                retained=len(retained),
                max_rows=max(row[3] for row in initial_writes),
                writes=initial_writes,
            ),
            ensure_ascii=True,
        ),
    )
    assert initial_writes and max(w[3] for w in initial_writes) == floor, initial_writes
    assert all(
        start + width <= LIMIT for start, width, _, _ in initial_writes
    ), initial_writes
    assert offsets_ok
    assert retained == expected[: len(retained)] and len(retained) <= LIMIT
    if control:
        assert retained == expected


@pytest.mark.parametrize(
    "serial,packed,floor,control",
    [
        (True, False, 512, False),
        (False, False, 512, False),
        (True, False, 1024, False),
        (False, False, 1024, False),
        (True, False, 512, True),
        (False, False, 512, True),
        (True, True, 512, False),
        (False, True, 512, False),
    ],
)
def test_canonical_replay_respects_served_context(serial, packed, floor, control):
    with mx.stream(mx.cpu):
        exercise(tokenizer(), tiny_model, serial, packed, floor, control)


# Fork: the worker reports Metal unavailable while TurboQuant's lru-cached kernel
# factories run; a None cached then broke every later TQ4-kernel test in the process.
@pytest.mark.skipif(not tq._metal_available(), reason="needs Metal")
def test_packed_worker_leaves_turboquant_kernels_available():
    tq._fused_mse_decode_2pass_2_kernel.cache_clear()  # cold: the worker must reach it
    with mx.stream(mx.cpu):
        exercise(tokenizer(), tiny_model, True, True, 512, False)
    assert tq._metal_available()
    assert tq._fused_mse_decode_2pass_2_kernel() is not None
