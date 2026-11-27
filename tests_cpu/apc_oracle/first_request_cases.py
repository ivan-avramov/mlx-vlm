"""Public serial worker, real AR decoder, synthetic deterministic NumPy model.

The outer pytest entry launches this module only in a disposable interpreter.
The admission code, chunk policy, caches and token iterator come from the
checkout under test. Only the forward, tokenizer, and memory readings are fakes.
"""

import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_vlm import apc
from mlx_vlm.generate import PromptCacheState, dispatch
from mlx_vlm.models import cache
from mlx_vlm.models.base import InputEmbeddingsFeatures, LanguageModelOutput
from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig, VisionConfig
from mlx_vlm.server import generation

AMPLE = 8 << 30
RESERVE = 128 << 20
WORKING_SET = 16 << 30
PREFIX = tuple(range(1000, 3049))
CHECK = (89, 90, 91, 92)


def digest(tokens, initial=0):
    for token in tokens:
        initial = (initial * 31 + token) % 997
    return initial


class Tokenizer:
    def decode(self, ids):
        return " ".join(map(str, ids))

    def stopping_criteria(self, token):
        return False


class DisabledThinking:
    def __init__(self, *, enable_thinking, **unused):
        assert not enable_thinking

    def __call__(self, token):
        pass

    def pop_forced_token_id(self):
        return None


class Detokenizer:
    last_segment = ""

    def add_token(self, token, **kwargs):
        self.last_segment = str(token)

    def finalize(self):
        self.last_segment = ""


@dataclass
class Call:
    ids: tuple
    offset: int
    rows: int
    kv_bytes: int


class MinimalLM:
    no_chunked_prefill = True

    def __init__(self):
        self.calls = []

    def make_cache(self):
        # Neither the model config nor these empty cache entries declare a
        # floor, head count, head dimension, dtype, or bytes per token.
        return [cache.KVCache(), cache.ArraysCache(1)]

    def __call__(self, inputs, cache, **kwargs):
        ids = tuple(int(token) for token in inputs.reshape(-1))
        kv, recurrent = cache
        slab = inputs.reshape(1, 1, -1, 1).astype(np.int32)
        kv.update_and_fetch(slab, slab + 1)
        old = int(recurrent[0].item()) if recurrent[0] is not None else 0
        value = digest(ids, old)
        recurrent[0] = np.array([[value]], dtype=np.int32)
        return self.output(ids, kv, value)

    def output(self, ids, kv, value):
        self.calls.append(Call(ids, kv.offset, kv.keys.shape[2], kv.nbytes))
        logits = np.zeros((1, 1, 32), dtype=np.float32)
        logits[0, 0, 1 + value % 31] = 1
        return LanguageModelOutput(logits=logits)


class TypedHybridLM(MinimalLM):
    def __init__(self, config):
        super().__init__()
        self.args = config.text_config
        self.config = config

    def make_cache(self):
        # The real two-layer Qwen3.5 layout for full_attention_interval=2.
        return [cache.ArraysCache(2), cache.KVCache()]

    def __call__(self, inputs, cache, **kwargs):
        ids = tuple(int(token) for token in inputs.reshape(-1))
        recurrent, kv = cache
        cfg = self.args
        shape = (1, cfg.num_key_value_heads, len(ids), cfg.head_dim)
        k = np.broadcast_to((inputs % 127).reshape(1, 1, -1, 1), shape).astype(
            np.float16
        )
        kv.update_and_fetch(k, k + np.float16(1))
        conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        if recurrent[1] is None:
            recurrent[0] = np.zeros(
                (1, cfg.linear_conv_kernel_dim - 1, conv_dim), dtype=np.float16
            )
            recurrent[1] = np.zeros(
                (
                    1,
                    cfg.linear_num_value_heads,
                    cfg.linear_value_head_dim,
                    cfg.linear_key_head_dim,
                ),
                dtype=np.float32,
            )
        value = digest(ids, int(recurrent[1][0, 0, 0, 0]))
        recurrent[1] = recurrent[1].copy()
        recurrent[1][0, 0, 0, 0] = value
        return self.output(ids, kv, value)


class Model:
    def __init__(self, layout, chunkable):
        if layout == "minimal":
            self.config = SimpleNamespace(model_type="oracle")
            self.language_model = MinimalLM()
        else:
            text = TextConfig(
                model_type="qwen3_5_text",
                hidden_size=128,
                intermediate_size=256,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                num_hidden_layers=2,
                full_attention_interval=2,
                rms_norm_eps=1e-6,
                linear_num_value_heads=4,
                linear_num_key_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                vocab_size=4096,
                max_position_embeddings=65536,
            )
            self.config = ModelConfig(
                text_config=text,
                vision_config=VisionConfig(deepstack_visual_indexes=[]),
                model_type="qwen3_5",
                vocab_size=text.vocab_size,
            )
            self.language_model = TypedHybridLM(self.config)
        self.language_model.no_chunked_prefill = not chunkable

    def get_input_embeddings(self, ids, pixel_values, **kwargs):
        text = getattr(self.config, "text_config", None)
        width = text.hidden_size if text else 1
        embeddings = np.broadcast_to(ids[:, :, None], (*ids.shape, width)).astype(
            np.float16
        )
        return InputEmbeddingsFeatures(inputs_embeds=embeddings)


class ServingFixture:
    def __init__(self, patch, layout, *, floor=0, chunkable=False, serial=True):
        self.model = Model(layout, chunkable)
        self.room = AMPLE
        for name, value in {
            "APC_ENABLED": "1",
            "APC_DEFAULT_TENANT": "oracle-owner",
            "MLX_VLM_SERIAL_TEXT_APC": str(int(serial)),
            "APC_EXACT_MIN_TOKENS": "2",
            "MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER": "0",
            "PREFILL_STEP_SIZE": "512",
            "MLX_VLM_ATTENTION_POLICY": "auto",
        }.items():
            patch.setenv(name, value)
        if floor:
            patch.setenv("KV_PREALLOC_TOKENS", str(floor))
        else:
            patch.delenv("KV_PREALLOC_TOKENS", raising=False)
        # Inject the allocator and system readings. Admission, including
        # the decision about what can be reclaimed, runs without a mock.
        patch.setattr(
            mx, "device_info", lambda: {"max_recommended_working_set_size": WORKING_SET}
        )
        patch.setattr(
            mx, "get_active_memory", lambda: WORKING_SET - RESERVE - self.room
        )
        patch.setattr(mx, "get_cache_memory", lambda: 0)
        psutil = ModuleType("psutil")
        psutil.virtual_memory = lambda: SimpleNamespace(available=WORKING_SET)
        patch.setitem(sys.modules, "psutil", psutil)
        manager = apc.APCManager(
            num_blocks=8,
            block_size=2,
            overrides={
                "memory_reserve_gb": RESERVE / (1 << 30),
                "memory_max_gb": 1,
                "checkpoint_entries": 2,
                "checkpoint_interval_tokens": 0,
            },
        )

        def prepare(processor, prompts="", **kw):
            return {
                "input_ids": mx.array(
                    [[int(i) for i in prompts.split()]], dtype=mx.int32
                )
            }

        processor = Tokenizer()
        patch.setattr(
            generation,
            "load_model_resources",
            lambda *a, **kw: (self.model, processor, self.model.config),
        )
        patch.setattr(generation, "resolve_eos_token_ids", lambda *a: ())
        patch.setattr(generation, "prewarm_special_token_encodes", lambda tk: None)
        patch.setattr(generation, "prepare_inputs", prepare)
        patch.setattr(dispatch, "prepare_inputs", prepare)
        patch.setattr(dispatch, "should_add_special_tokens", lambda *a: False)
        patch.setattr(dispatch, "make_streaming_detokenizer", lambda tk: Detokenizer())
        patch.setattr(generation, "get_token_queue_timeout", lambda: 5.0)
        patch.setattr(dispatch, "ThinkingBudgetCriteria", DisabledThinking)
        self.allocations = []

        def observe(make_array):
            def allocate(*args, **kwargs):
                result = make_array(*args, **kwargs)
                self.allocations.append(result.nbytes)
                return result

            return allocate

        for name in ("zeros", "take", "concatenate", "contiguous"):
            patch.setattr(mx, name, observe(getattr(mx, name)))
        self.worker = generation.ResponseGenerator(
            "synthetic", apc_manager=manager, draft_loader=None
        )
        self.worker.wait_until_ready(timeout=5)

    def request(self, tokens):
        calls = self.model.language_model.calls
        calls.clear()
        self.allocations.clear()
        try:
            _, iterator = self.worker.generate(
                " ".join(map(str, tokens)),
                prompt_cache_state=PromptCacheState(),
                args=generation.GenerationArguments(
                    max_tokens=1,
                    temperature=0.0,
                    tenant_id="oracle-owner",
                    enable_thinking=False,
                    thinking_start_token="<t>",
                    thinking_end_token="</t>",
                ),
            )
            chunks = list(iterator)
        except apc.APCAdmissionError as error:
            return list(calls), [], str(error)
        return list(calls), chunks, None


def check_completed(result, ids, *, chunked=False, floor=0):
    calls, chunks, error = result
    assert error is None, error
    assert chunks and chunks[-1].finish_reason == "length"
    sampled = 1 + digest(ids) % 31
    assert chunks[0].token == sampled and chunks[-1].cached_tokens == 0
    assert tuple(t for c in calls for t in c.ids) == ids + (
        sampled,
    ), "dropped, duplicated, or reordered input"
    assert [c.offset for c in calls] == np.cumsum([len(c.ids) for c in calls]).tolist()
    if chunked:
        assert len(calls) > 2 and all(len(c.ids) <= 512 for c in calls)
    else:
        assert [len(c.ids) for c in calls] == [
            len(ids),
            1,
        ], "expected exactly one full prefill and one decode"
    if floor:
        assert (
            calls[-1].rows >= floor
        ), "accepted by silently dropping the configured KV floor"


@pytest.mark.parametrize("layout", ["minimal", "typed"])
@pytest.mark.parametrize(
    "case",
    [
        "first-2049",
        "no-floor-low",
        "capacity-ample",
        "capacity-low",
        "primed-capacity-low",
        "boundary-2048",
        "primed-2049",
        "apc-off-2049",
        "chunked-capacity-ample",
        "chunked-capacity-low",
    ],
)
def test_first_request_contract(layout, case, monkeypatch):
    floor = 65536 if "capacity-" in case else 0
    chunked = case.startswith("chunked-")
    host = ServingFixture(
        monkeypatch,
        layout,
        floor=floor,
        chunkable=chunked,
        serial=case != "apc-off-2049",
    )
    try:
        if case.startswith("primed-"):
            check_completed(host.request((8, 7, 6)), (8, 7, 6), floor=floor)
        ids = PREFIX[:-1] if case == "boundary-2048" else PREFIX
        if case == "chunked-capacity-low":
            ids = PREFIX[:9]
        # For the capacity control, free bytes exceed the raw unpadded KV but
        # are below the actual full-floor requirement for this layout.
        capacity_low = 128 << 10 if layout == "minimal" else 2 << 20
        budget = {
            "no-floor-low": 1024,
            "capacity-low": capacity_low,
            "primed-capacity-low": capacity_low,
            "chunked-capacity-low": 128 << 10,
        }.get(case, AMPLE)
        host.room = budget
        result = host.request(ids)
        calls, chunks, error = result
        max_array = max(host.allocations, default=0)
        # Verify recovery on the SAME worker even if the first result was wrong.
        host.room = AMPLE
        followup = host.request(CHECK)
        check_completed(followup, CHECK, chunked=chunked, floor=floor)
        print(
            f"{layout}/{case} room={budget} declared_floor={floor} "
            f"primary={error or 'complete'} forwards={[len(c.ids) for c in calls]} "
            f"kv_bytes={[c.kv_bytes for c in calls]} max_observed_array={max_array} recovery=complete"
        )
        if budget < AMPLE:
            assert (
                error is not None and not chunks
            ), "under-budget full request was accepted"
            assert max_array <= budget, "over-budget array allocation before refusal"
            if chunked:
                measured = tuple(t for c in calls for t in c.ids)
                assert measured == ids[: len(measured)] and len(measured) < len(ids)
                assert all(c.kv_bytes <= budget and c.rows < floor for c in calls)
            else:
                assert (
                    not calls
                ), "nonchunkable over-budget target forward ran before refusal"
        else:
            check_completed(result, ids, chunked=chunked, floor=floor)
    finally:
        host.worker.stop_and_join()
