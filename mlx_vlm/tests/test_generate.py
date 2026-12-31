"""Tests for batch generation functionality in mlx_vlm.generate module."""

import contextlib
import logging
import sys
import typing
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np  # Fork: ported upstream tests
import pytest

from mlx_vlm import apc as apc_module
from mlx_vlm import sample_utils as sampling  # Fork: for the ported typical-p test
from mlx_vlm.generate import (
    BatchGenerationResult,
    BatchGenerator,
    BatchResponse,
    BatchStats,
    GenerationBatch,
    GenerationResult,
    PromptCacheState,
    PromptProcessingBatch,
    SpeculativeGenerationBatch,
    _left_pad_prompts,
    _prime_cached_prefix_rope_state,
)
from mlx_vlm.generate import ar as ar_module
from mlx_vlm.generate import common as common_module  # Fork: the engine port
from mlx_vlm.generate import dispatch as dispatch_module
from mlx_vlm.generate import normalize_resize_shape
from mlx_vlm.models.base import (  # Fork: ported upstream tests
    InputEmbeddingsFeatures,
    LanguageModelOutput,
)
from mlx_vlm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchPoolingCache,
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    CacheList,
    KVCache,
    PoolingCache,
    RotatingKVCache,
)
from mlx_vlm.utils import ThinkingBudgetCriteria

generate_module = sys.modules["mlx_vlm.generate"]
image_module = __import__("mlx_vlm.generate.image", fromlist=[""])

# ============================================================================
# Fixtures and Mock Classes
# ============================================================================


class MockConfig:
    """Mock model config for testing."""

    def __init__(self):
        self.model_type = "test_model"
        self.eos_token_id = [2]
        self.image_token_index = 32000


class MockLanguageModel:
    """Mock language model for testing batch generation."""

    def __init__(self, vocab_size=32000, hidden_size=768):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.layers = [MagicMock() for _ in range(4)]

    def __call__(self, input_ids, cache=None, **kwargs):
        batch_size = input_ids.shape[0] if input_ids.ndim > 1 else 1
        seq_len = input_ids.shape[-1] if input_ids.ndim > 1 else input_ids.shape[0]
        logits = mx.random.normal((batch_size, seq_len, self.vocab_size))
        return MagicMock(logits=logits)


class MockModel:
    """Mock VLM model for testing."""

    def __init__(self):
        self.config = MockConfig()
        self.language_model = MockLanguageModel()

    def __call__(self, input_ids, pixel_values=None, cache=None, mask=None, **kwargs):
        batch_size = input_ids.shape[0] if input_ids.ndim > 1 else 1
        seq_len = input_ids.shape[-1] if input_ids.ndim > 1 else input_ids.shape[0]
        logits = mx.random.normal((batch_size, seq_len, 32000))
        return MagicMock(
            logits=logits, cross_attention_states=None, encoder_outputs=None
        )

    def get_input_embeddings(self, input_ids, pixel_values, **kwargs):
        batch_size = input_ids.shape[0] if input_ids.ndim > 1 else 1
        seq_len = input_ids.shape[-1] if input_ids.ndim > 1 else input_ids.shape[0]
        return mx.random.normal((batch_size, seq_len, 768))

    def make_cache(self):
        from mlx_vlm.models import cache

        return [cache.KVCache() for _ in range(4)]


class MockStoppingCriteria:
    """Mock stopping criteria."""

    def __init__(self, eos_token_ids=None):
        self.eos_token_ids = eos_token_ids or [2]

    def __call__(self, token):
        return token in self.eos_token_ids

    def add_eos_token_ids(self, tokens):
        if tokens:
            if isinstance(tokens, (list, set)):
                self.eos_token_ids.extend(tokens)


class MockTokenizer:
    """Mock tokenizer for testing."""

    def __init__(self):
        self.pad_token = None
        self.eos_token = "</s>"
        self.stopping_criteria = MockStoppingCriteria()

    def decode(self, tokens):
        return f"decoded_{len(tokens)}_tokens"

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]


class MockDetokenizer:
    """Mock detokenizer for streaming."""

    def __init__(self):
        self.last_segment = ""
        self._tokens = []

    def reset(self):
        self.last_segment = ""
        self._tokens = []

    def add_token(self, token, skip_special_token_ids=None):
        self._tokens.append(token)
        self.last_segment = f"token_{token}"

    def finalize(self):
        self.last_segment = ""


class MockProcessor:
    """Mock processor for testing."""

    def __init__(self):
        self.tokenizer = MockTokenizer()
        self.detokenizer = MockDetokenizer()
        self.image_processor = MagicMock()

    def __call__(
        self, text=None, images=None, audio=None, padding=None, return_tensors="mlx"
    ):
        # Return mock inputs
        batch_size = len(text) if isinstance(text, list) else 1
        return {
            "input_ids": mx.ones((batch_size, 10), dtype=mx.int32),
            "attention_mask": mx.ones((batch_size, 10), dtype=mx.int32),
            "pixel_values": mx.zeros((batch_size, 3, 224, 224)) if images else None,
        }


@pytest.fixture
def mock_model():
    return MockModel()


@pytest.fixture
def mock_processor():
    return MockProcessor()


def test_batch_generator_apc_media_token_ids_handles_text_only_model(mock_processor):
    model = SimpleNamespace(
        language_model=MockLanguageModel(),
        make_cache=lambda: [KVCache()],
    )
    generator = ar_module.BatchGenerator(
        model,
        mock_processor,
        apc_manager=apc_module.APCManager(num_blocks=1),
    )

    assert generator._apc_media_token_ids() == set()


# ============================================================================
# Tests for Dataclasses
# ============================================================================


class TestGenerationResult:
    """Tests for GenerationResult dataclass."""

    def test_default_values(self):
        result = GenerationResult()
        assert result.text == ""
        assert result.token is None
        assert result.logprobs is None
        assert result.prompt_tokens == 0
        assert result.generation_tokens == 0
        assert result.total_tokens == 0
        assert result.prompt_tps == 0.0
        assert result.generation_tps == 0.0
        assert result.peak_memory == 0.0


class TestBatchGenerationResult:
    """Tests for BatchGenerationResult dataclass."""

    def test_optional_image_sizes(self):
        result = BatchGenerationResult(
            texts=["Hello"],
            tokens=[1],
            logprobs=[[0.1]],
            prompt_tokens=[10],
            generation_tokens=[5],
            total_tokens=[15],
            prompt_tps=[100.0],
            generation_tps=[50.0],
        )
        assert result.image_sizes is None


class TestBatchStats:
    """Tests for BatchStats dataclass."""

    def test_default_values(self):
        stats = BatchStats()
        assert stats.prompt_tokens == 0
        assert stats.prompt_tps == 0
        assert stats.prompt_time == 0
        assert stats.generation_tokens == 0
        assert stats.generation_tps == 0
        assert stats.generation_time == 0
        assert stats.peak_memory == 0


class TestBatchResponse:
    """Tests for BatchResponse dataclass."""

    def test_optional_image_sizes(self):
        stats = BatchStats()
        response = BatchResponse(texts=["Hello"], stats=stats)
        assert response.image_sizes is None


def test_batch_generator_apc_key_includes_per_video_timing(mock_model, mock_processor):
    generator = BatchGenerator(
        mock_model,
        mock_processor,
        apc_manager=apc_module.APCManager(num_blocks=1),
        manage_wired_limit=False,
    )
    pixels = mx.zeros((8, 4))
    keys = [
        generator._apc_extra_hash(
            {"pixel_values_videos": pixels, "second_per_grid_ts": seconds}
        )
        for seconds in ([1.0, 0.5], mx.array([1.0, 0.5]), [0.5, 1.0])
    ]
    assert keys[0] == keys[1]
    assert keys[0] != keys[2]


class TestGenerationBatch:
    """Tests for GenerationBatch class."""

    @pytest.mark.parametrize(
        "sampling",
        [
            None,
            {},
            {"top_n_sigma": 1.5},
            {"p_less": True},
            {"typical_p": 0.8},
            {"top_n_sigma": 1.5, "p_less": True, "typical_p": 0.8},
        ],
    )
    def test_extract_preserves_pending_token_and_row_state_across_peer_work(
        self, sampling
    ):
        from mlx_vlm.server.generation import GenerationArguments, ResponseGenerator

        class Model:
            def __call__(self, inputs, cache, **kwargs):
                values = inputs[:, None, :, None].astype(mx.float32)
                keys, _ = cache[0].update_and_fetch(values, values)
                # Batch-invariant toy logits expose skipped/duplicated tokens.
                sums = keys.sum(axis=(1, 2, 3))
                logits = -mx.abs(mx.arange(32)[None, :] - (sums[:, None] % 32))
                return SimpleNamespace(logits=logits[:, None, :])

        def make_batch():
            sampler = (
                ResponseGenerator.__new__(ResponseGenerator)._make_sampler(
                    GenerationArguments(
                        temperature=0.7, top_p=0.9, top_k=8, seed=91, **sampling
                    )
                )
                if sampling is not None
                else lambda x: mx.argmax(x, axis=-1)
            )
            rows = []
            for length in (3, 5):
                c = KVCache()
                values = mx.arange(length).reshape(1, 1, length, 1).astype(mx.float32)
                c.update_and_fetch(values, values)
                rows.append(c)
            batch = GenerationBatch(
                Model(),
                [7, 8],
                mx.array([1, 2]),
                [BatchKVCache.merge(rows)],
                sampler,
                lambda token: False,
                [100, 100],
            )
            batch._num_tokens = [3, 9]
            batch._rope_deltas = mx.array([[2], [4]])
            return batch

        baseline, interrupted = make_batch(), make_batch()
        mx.random.seed(91)
        baseline.next()
        expected = [baseline.next()[0].token for _ in range(8)]
        mx.random.seed(91)
        interrupted.next()
        saved = interrupted.extract(7)
        assert interrupted.uids == [8] and saved.uids == [7]
        assert saved._num_tokens == [4]
        assert saved._rope_deltas.tolist() == [[2]]
        pending = saved._next_tokens.item()
        frozen = np.array(saved.prompt_cache[0].state[0])
        for _ in range(5):
            interrupted.next()
        np.testing.assert_array_equal(saved.prompt_cache[0].state[0], frozen)
        interrupted.extend(saved)
        assert interrupted.uids == [8, 7]
        actual = [
            next(r.token for r in interrupted.next() if r.uid == 7) for _ in range(8)
        ]
        assert actual[0] == pending
        assert interrupted._num_tokens[interrupted.uids.index(7)] == 12
        # Main's special-filter samplers share RNG with peer requests; only
        # greedy and positioned samplers promise draw isolation here.
        if sampling is None or hasattr(interrupted.sampler, "sample_target"):
            assert actual == expected

    def test_extract_keeps_per_request_processors_and_budget(self):
        processor, thinking = object(), object()
        batch = self._mrope_batch([3, 4], [[2], [5]])
        batch._next_tokens = mx.array([11, 12])
        batch.logits_processors = [[processor], None]
        batch.token_context = [[2, 7], [8, 9]]
        batch.thinking_budget_criteria = [thinking, None]
        batch.seeds = [91, 93]
        saved = batch.extract(3)
        assert saved.seeds == [91] and batch.seeds == [93]
        assert saved.logits_processors == [[processor]]
        assert saved.token_context == [[2, 7]]
        assert saved.thinking_budget_criteria == [thinking]
        assert batch.logits_processors == [None]
        assert batch.thinking_budget_criteria == [None]

    def test_extract_rejects_cache_without_row_extraction(self):
        batch = self._mrope_batch([3, 4], [[2], [5]])
        batch.prompt_cache = [SimpleNamespace(state=[], filter=lambda _: None)]
        with pytest.raises(ValueError, match="cache snapshots"):
            batch.extract(3)
        assert batch.uids == [3, 4]

    def test_empty_creation(self):
        mock_model = MagicMock()
        sampler = lambda x: mx.argmax(x, axis=-1)
        stop_criteria = lambda tok: tok == 2
        batch = GenerationBatch.empty(mock_model, sampler, stop_criteria)
        assert len(batch) == 0
        assert batch.uids == []
        assert batch.max_tokens == []

    def test_filter(self):
        mock_model = MagicMock()
        sampler = lambda x: mx.argmax(x, axis=-1)
        stop_criteria = lambda tok: tok == 2
        batch = GenerationBatch.empty(mock_model, sampler, stop_criteria)
        batch.uids = [0, 1, 2]
        batch.max_tokens = [50, 60, 70]
        batch._num_tokens = [5, 10, 15]
        batch._next_tokens = mx.array([10, 20, 30])
        batch._next_logprobs = mx.zeros((3, 100))

        # Keep only indices 0 and 2
        batch.filter([0, 2])

        assert batch.uids == [0, 2]
        assert batch.max_tokens == [50, 70]
        assert batch._num_tokens == [5, 15]
        assert len(batch) == 2

    @staticmethod
    def _mrope_batch(uids, deltas):
        sampler = lambda x: mx.argmax(x, axis=-1)
        batch = GenerationBatch.empty(MagicMock(), sampler, lambda tok: False)
        batch.uids = list(uids)
        batch.max_tokens = [10] * len(uids)
        batch._num_tokens = [0] * len(uids)
        batch._rope_deltas = mx.array(deltas, dtype=mx.int32)
        return batch

    def test_extend_concatenates_and_filters_per_row_rope_deltas(self):
        a = self._mrope_batch([0, 1], [[5], [7]])
        b = self._mrope_batch([2], [[0]])
        a.extend(b)
        assert a._rope_deltas.tolist() == [[5], [7], [0]]
        a.filter([0, 2])
        assert a.uids == [0, 2]
        assert a._rope_deltas.tolist() == [[5], [0]]

    def test_extend_rejects_mixed_mrope_state(self):
        a = self._mrope_batch([0], [[3]])
        b = self._mrope_batch([1], [[0]])
        b._rope_deltas = None
        with pytest.raises(RuntimeError, match="MRoPE"):
            a.extend(b)
        assert a.uids == [0]

    def test_extend_into_empty_accumulator_absorbs_mrope_state(self):
        empty = GenerationBatch.empty(
            MagicMock(), lambda x: mx.argmax(x, axis=-1), lambda tok: False
        )
        empty.extend(self._mrope_batch([0, 1], [[5], [7]]))
        assert empty._rope_deltas.tolist() == [[5], [7]]

    def test_extend_materializes_pending_decode_before_cache_merge(self, monkeypatch):
        calls = []

        class RecordingCache:
            @property
            def state(self):
                return ()

            def extend(self, other):
                calls.append(("extend-cache",))

        def record_eval(batch):
            calls.append(("eval", tuple(batch.uids)))

        monkeypatch.setattr(GenerationBatch, "_eval_pending_state", record_eval)

        a = self._mrope_batch([0], [[0]])
        b = self._mrope_batch([1], [[5]])
        a.prompt_cache = [RecordingCache()]
        b.prompt_cache = [RecordingCache()]

        a.extend(b)

        assert calls == [("eval", (0,)), ("eval", (1,)), ("extend-cache",)]

    def test_filter_materializes_pending_decode_before_cache_filter(self, monkeypatch):
        calls = []

        class RecordingCache:
            @property
            def state(self):
                return ()

            def filter(self, keep):
                calls.append(("filter-cache", keep.tolist()))

        def record_eval(batch):
            calls.append(("eval", tuple(batch.uids)))

        monkeypatch.setattr(GenerationBatch, "_eval_pending_state", record_eval)

        batch = self._mrope_batch([0, 1], [[0], [5]])
        batch.prompt_cache = [RecordingCache()]
        batch._next_tokens = mx.array([10, 20], dtype=mx.int32)

        batch.filter([0])

        assert calls == [("eval", (0, 1)), ("filter-cache", [0])]

    @staticmethod
    def _capture(value, B):
        from mlx_vlm.generate import PromptProcessingBatch

        return PromptProcessingBatch._capture_rope_deltas(
            SimpleNamespace(_rope_deltas=value), B
        )

    def test_capture_rope_deltas(self):
        from mlx_vlm.generate import PromptProcessingBatch

        assert PromptProcessingBatch._capture_rope_deltas(SimpleNamespace(), 3) is None
        assert self._capture(None, 3).tolist() == [[0], [0], [0]]
        assert self._capture(mx.array([[5], [7], [9]], dtype=mx.int32), 3).tolist() == [
            [5],
            [7],
            [9],
        ]
        # Falcon OCR singleton: (1, 1) broadcasts to (B, 1).
        assert self._capture(mx.array([[5]], dtype=mx.int32), 4).tolist() == [[5]] * 4
        assert self._capture(mx.array([[5], [7]], dtype=mx.int32), 3).tolist() == [
            [5],
            [7],
            [7],
        ]
        assert self._capture(mx.array([[5], [7], [9]], dtype=mx.int32), 2).tolist() == [
            [5],
            [7],
        ]

    def test_capture_rope_deltas_prefers_prompt_kwargs(self):
        from mlx_vlm.generate import PromptProcessingBatch

        captured = PromptProcessingBatch._capture_rope_deltas_from_prompt_kwargs(
            {"rope_deltas": mx.array([[5], [7]], dtype=mx.int32)},
            SimpleNamespace(_rope_deltas=mx.array([[99], [99]], dtype=mx.int32)),
            2,
        )
        assert captured.tolist() == [[5], [7]]


# ============================================================================
# Tests for Helper Functions
# ============================================================================


class TestLeftPadPrompts:
    """Tests for _left_pad_prompts function."""

    def test_basic_padding(self):
        prompts = [[1, 2, 3], [4, 5], [6]]
        padded = _left_pad_prompts(prompts)

        assert padded.shape == (3, 3)
        # Check that shorter prompts are left-padded with zeros
        assert mx.array_equal(padded[0], mx.array([1, 2, 3]))
        assert mx.array_equal(padded[1], mx.array([0, 4, 5]))
        assert mx.array_equal(padded[2], mx.array([0, 0, 6]))

    def test_with_explicit_max_length(self):
        prompts = [[1, 2], [3]]
        padded = _left_pad_prompts(prompts, max_length=5)

        assert padded.shape == (2, 5)
        assert mx.array_equal(padded[0], mx.array([0, 0, 0, 1, 2]))
        assert mx.array_equal(padded[1], mx.array([0, 0, 0, 0, 3]))

    def test_single_prompt(self):
        prompts = [[1, 2, 3, 4, 5]]
        padded = _left_pad_prompts(prompts)

        assert padded.shape == (1, 5)
        assert mx.array_equal(padded[0], mx.array([1, 2, 3, 4, 5]))

    def test_equal_length_prompts(self):
        prompts = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        padded = _left_pad_prompts(prompts)

        assert padded.shape == (3, 3)
        # No padding needed when all prompts are same length
        assert mx.array_equal(padded[0], mx.array([1, 2, 3]))
        assert mx.array_equal(padded[1], mx.array([4, 5, 6]))
        assert mx.array_equal(padded[2], mx.array([7, 8, 9]))

    def test_empty_prompt(self):
        prompts = [[1, 2], []]
        padded = _left_pad_prompts(prompts)

        assert padded.shape == (2, 2)
        assert mx.array_equal(padded[1], mx.array([0, 0]))


# ============================================================================
# Tests for BatchGenerator Class
# ============================================================================


class FixedLogitModel:
    def __call__(self, input_ids, cache=None, **kwargs):
        scores = mx.array([0.0, 10.0, 0.0, 0.0])
        return MagicMock(logits=mx.broadcast_to(scores, (*input_ids.shape, 4)))


def _generation_batch(model, inputs=(5, 6), uids=None, **options):
    options = (
        dict(
            prompt_cache=[],
            sampler=lambda logits: mx.argmax(logits, axis=-1),
            stop_criteria=lambda token: False,
            max_tokens=[2] * len(inputs),
        )
        | options
    )
    return GenerationBatch(
        model=model,
        inputs=mx.array(inputs, mx.int32),
        uids=list(range(len(inputs))) if uids is None else uids,
        **options,
    )


class TestBatchGenerator:
    # Fork: adds test_batch_generator_empty_generation_batch_does_not_seed_flat_processors;
    # the rest of the class is upstream's.
    """Tests for BatchGenerator class."""

    @pytest.mark.parametrize(
        "greedy,compute_logprobs,top_k",
        [(True, False, 0), (True, True, 0), (True, False, 2), (False, False, 0)],
    )
    def test_batch_sampling_preserves_requested_probabilities(
        self, greedy, compute_logprobs, top_k
    ):
        model = FixedLogitModel()
        model.make_cache = lambda: []
        sampler = MagicMock(side_effect=lambda lp: mx.argmax(lp, axis=-1))
        sampler.sample_target = None

        def force_token(tokens, logits):
            return mx.broadcast_to(mx.array([0.0, 0.0, 0.0, 10.0]), logits.shape)

        batch = PromptProcessingBatch(
            model=model,
            uids=[0],
            input_ids=[[4, 5]],
            max_tokens=[2],
            inputs_embeds=mx.zeros((1, 2, 4)),
            prompt_kwargs={},
            logits_processors=[[force_token]],
            greedy_sampling=greedy,
        )
        gen = batch.generate(
            sampler,
            lambda _: False,
            compute_logprobs=compute_logprobs,
            top_logprobs_k=top_k,
        )
        assert gen._next_tokens.tolist() == [3]
        if compute_logprobs:
            assert gen._next_lps.item() == pytest.approx(-0.00013624, abs=1e-6)
        if top_k:
            assert gen._next_top_idx.tolist()[0][-1] != 3
            assert gen._next_top_idx.tolist()[0][0] == 3
        assert [r.token for r in gen.next()] == [3]
        assert gen._next_tokens.tolist() == [3]

        expected_calls = 0 if greedy and not compute_logprobs and not top_k else 2
        assert sampler.call_count == expected_calls
        for call in sampler.call_args_list:
            assert mx.exp(call.args[0]).sum().item() == pytest.approx(1, abs=1e-6)

    @pytest.mark.parametrize("phased", [False, True])
    @pytest.mark.parametrize("budget", [1, 2, 7, None])
    @pytest.mark.parametrize("capacity", [1, 3])
    def test_prefill_budget_and_partial_admission(
        self, mock_processor, budget, capacity, phased
    ):
        import mlx.nn as nn

        calls = []

        class Model(nn.Module):
            def make_cache(self):
                return [KVCache()]

            def __call__(self, ids, cache=None, inputs_embeds=None, **kwargs):
                calls.append((inputs_embeds is not None, ids.shape))
                kv = mx.zeros((ids.shape[0], 1, ids.shape[1], 4))
                cache[0].update_and_fetch(kv, kv)
                return SimpleNamespace(
                    logits=mx.broadcast_to(mx.array([0.0, 10.0, 0.0]), (*ids.shape, 3))
                )

        gen = BatchGenerator(
            Model(),
            mock_processor,
            completion_batch_size=capacity,
            prefill_batch_size=8,
            prefill_step_size=budget,
            compute_logprobs=False,
        )

        def step():
            if not phased:
                return gen.next()
            responses = gen.decode_step()
            return gen.prefill_step(), responses

        def insert(prompts, max_tokens):
            return gen.insert(
                prompts,
                max_tokens=max_tokens,
                prompt_kwargs=[
                    {"inputs_embeds": mx.zeros((1, len(ids), 4))} for ids in prompts
                ],
            )

        (first,) = insert([[4, 5]], 32)
        for _ in range(3):
            step()
            if len(gen._generation_batch):
                break
        assert gen._generation_batch.uids == [first]

        # Requests arriving during decoding can use the remaining slots even
        # when fewer than prefill_batch_size are available.
        late = insert([[6] * 7, [7] * 5, [8] * 9], 2)
        calls.clear()
        _, responses = step()
        assert [r.uid for r in responses] == [first]
        assert calls[0] == (False, (1, 1))
        if capacity > 1:
            assert any(is_prompt for is_prompt, _ in calls)

        finished = {r.uid for r in responses if r.finish_reason}
        for _ in range(120):
            if not gen.has_work:
                break
            _, responses = step()
            finished.update(r.uid for r in responses if r.finish_reason)
            assert len(gen._generation_batch) + len(gen._prompt_batch or []) <= capacity

        assert not gen.has_work
        assert finished == {first, *late}
        assert gen.stats().prompt_tokens == 23
        if budget is not None:
            assert all(b * n <= budget for is_prompt, (b, n) in calls if is_prompt)
        if capacity > 1 and budget != 1:
            assert any(is_prompt and b > 1 for is_prompt, (b, _) in calls)
        gen.close()

    def test_initialization(self, mock_model, mock_processor):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=128,
            stop_tokens={2, 3},
        )

        assert gen.max_tokens == 128
        assert gen.model == mock_model.language_model
        assert len(gen._generation_batch) == 0
        assert gen.uid_count == 0

    def test_insert_prompts(self, mock_model, mock_processor):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=100,
        )

        prompts = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
        uids = gen.insert(prompts)

        assert len(uids) == 3
        assert uids == [0, 1, 2]
        assert gen.uid_count == 3
        assert len(gen.unprocessed_prompts) == 3

    def test_suspend_queued_prompt_readmits_same_request(
        self, mock_model, mock_processor
    ):
        gen = BatchGenerator(model=mock_model.language_model, processor=mock_processor)
        (uid,) = gen.insert([[1, 4, 7]], resumable=True)
        saved = gen.suspend(uid)
        assert not gen.has_work
        gen.resume(saved)
        assert gen.unprocessed_prompts[0][0:2] == (uid, [1, 4, 7])
        gen.remove(uid)
        assert not gen._resume_inputs

    def test_suspend_during_prefill_keeps_peer_and_restarts_original_prompt(
        self, mock_model, mock_processor
    ):
        with contextlib.closing(
            BatchGenerator(
                mock_model.language_model,
                mock_processor,
                prefill_batch_size=2,
                prefill_step_size=3,
                max_tokens=2,
            )
        ) as gen:
            prompts = [list(range(3, 16)), list(range(4, 12))]
            uids = gen.insert(
                prompts,
                prompt_kwargs=[
                    {"inputs_embeds": mx.zeros((1, len(ids), 4))} for ids in prompts
                ],
                resumable=True,
            )
            gen.next()
            saved = gen.suspend(uids[0])
            assert gen._prompt_batch.uids == [uids[1]]
            peer_tokens = []
            while gen.has_work:
                _, tokens = gen.next()
                peer_tokens.extend(tokens)
            assert peer_tokens and all(t.uid == uids[1] for t in peer_tokens)
            gen.resume(saved)
            assert gen.unprocessed_prompts[0][:2] == (uids[0], prompts[0])
            resumed = []
            while gen.has_work:
                progress, tokens = gen.next()
                if progress:
                    assert not gen._resume_inputs
                resumed.extend(tokens)
            assert len(resumed) == 2 and all(t.uid == uids[0] for t in resumed)

    def test_discard_speculative_checkpoint_closes_iterator(self):
        batch = SpeculativeGenerationBatch.__new__(SpeculativeGenerationBatch)
        batch.can_extend = False
        batch.uids = batch._all_uids = [7]
        batch._finished = [False]
        iterator = batch._rounds_iter = MagicMock()
        batch.prompt_cache = [object()]
        batch.hidden = batch.shared_kv_states = batch.prompt_tokens = object()
        BatchGenerator.discard(batch)
        iterator.close.assert_called_once_with()
        assert not batch.prompt_cache and not batch.uids
        assert batch.hidden is batch.shared_kv_states is batch.prompt_tokens is None

    def test_insert_with_max_tokens(self, mock_model, mock_processor):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=50,
        )

        prompts = [[1, 2, 3], [4, 5]]
        max_tokens = [100, 200]
        uids = gen.insert(prompts, max_tokens=max_tokens)

        assert len(uids) == 2
        # Prompts are sorted by length, so check the unprocessed prompts
        assert len(gen.unprocessed_prompts) == 2

    def test_insert_with_single_max_tokens(self, mock_model, mock_processor):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=50,
        )

        prompts = [[1, 2, 3], [4, 5]]
        uids = gen.insert(prompts, max_tokens=75)

        assert len(uids) == 2

    def test_insert_threads_seeds_into_unprocessed_sequences(
        self, mock_model, mock_processor
    ):
        """O30 wiring: insert(seeds=...) must attach each row's OWN seed to
        its pending sequence, not silently drop it."""
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=50,
        )

        prompts = [[1, 2, 3], [4, 5]]
        uids = gen.insert(prompts, seeds=[111, 222])

        seed_by_uid = {seq[0]: seq[6] for seq in gen.unprocessed_prompts}
        assert seed_by_uid[uids[0]] == 111
        assert seed_by_uid[uids[1]] == 222

    def test_insert_defaults_seeds_to_none_when_not_supplied(
        self, mock_model, mock_processor
    ):
        """Backward compatibility: callers that never pass seeds= (the CLI
        batch_generate path, existing tests) must be unaffected."""
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
        )

        uids = gen.insert([[1, 2, 3]])

        seed_by_uid = {seq[0]: seq[6] for seq in gen.unprocessed_prompts}
        assert seed_by_uid[uids[0]] is None

    def test_stats(self, mock_model, mock_processor):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
        )

        # Set some stats manually via counters
        gen._prompt_tokens_counter = 100
        gen._prompt_time_counter = 0.5
        gen._gen_tokens_counter = 50

        stats = gen.stats()

        assert stats.prompt_tps == 200.0  # 100 / 0.5
        assert stats.prompt_tokens == 100

    def test_extend_active_deepseek_cache_with_concurrent_request(self):
        def make_row(prompt_length):
            rotating = BatchRotatingKVCache(max_size=16, left_padding=[0])
            keys = mx.random.normal((1, 1, prompt_length, 4))
            values = mx.random.normal((1, 1, prompt_length, 4))
            rotating.update_and_fetch(keys, values)
            rotating.finalize()

            pooling = BatchPoolingCache(ratio=4, left_padding=[0])
            pooling.prepare(lengths=[prompt_length])
            kv = mx.random.normal((1, prompt_length, 3))
            gate = mx.random.normal((1, prompt_length, 2))
            ready_kv, _, _ = pooling.accumulate_windows(kv, gate, offset=0)
            pooled = mx.random.normal((1, ready_kv.shape[1] // 4, 3))
            pooling.update_and_fetch(pooled)
            pooling.finalize()
            return [CacheList(rotating, pooling)]

        active = make_row(6)
        joining = make_row(5)

        extended = ar_module._extend_cache(active, joining)

        rotating, pooling = extended[0].caches
        assert isinstance(rotating, BatchRotatingKVCache)
        assert rotating.offset.shape == (2,)
        assert rotating.keys.shape[0] == 2
        assert isinstance(pooling, BatchPoolingCache)
        assert pooling.remainder == [2, 1]
        assert pooling.pooled.shape[0] == 2

    def test_make_cache_converts_left_padded_pooling_cache(self):
        class PoolingModel:
            def make_cache(self):
                return [PoolingCache(ratio=4)]

        caches = ar_module._make_cache(PoolingModel(), [2, 0])

        assert len(caches) == 1
        assert isinstance(caches[0], BatchPoolingCache)
        assert caches[0].ratio == 4
        assert caches[0].remainder == [0, 0]
        assert caches[0].left_padding == [2, 0]

    def test_next_reports_prompt_progress_for_completed_prefill(
        self, mock_model, mock_processor, monkeypatch
    ):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            prefill_batch_size=1,
            completion_batch_size=1,
            prefill_step_size=None,
        )
        prompt = [1, 2, 3]
        inputs_embeds = mx.random.normal((1, len(prompt), 8))
        uids = gen.insert(
            [prompt],
            prompt_kwargs=[{"inputs_embeds": inputs_embeds}],
        )
        ticks = iter([10.0, 10.2])
        monkeypatch.setattr(ar_module.time, "perf_counter", lambda: next(ticks))

        prompt_responses, generation_responses = gen.next()

        assert generation_responses == []
        assert len(prompt_responses) == 1
        assert prompt_responses[0].uid == uids[0]
        assert prompt_responses[0].prompt_tokens == len(prompt)
        assert prompt_responses[0].prompt_tps == pytest.approx(15.0)
        assert prompt_responses[0].prompt_time == pytest.approx(0.2)
        assert prompt_responses[0].cached_tokens == 0

    def test_chunked_prefill_stats_count_each_prompt_token_once(
        self, mock_model, mock_processor
    ):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            prefill_batch_size=1,
            completion_batch_size=1,
            prefill_step_size=2,
        )
        prompt_tokens = 5
        gen._prompt_batch = SimpleNamespace(
            uids=[0],
            needs_processing=lambda: True,
            prompt_step=lambda: 2,
            prefill_step_size=2,
        )
        gen._prompt_tokens_counter = prompt_tokens

        gen.next()

        assert gen.stats().prompt_tokens == prompt_tokens

    def test_prompt_progress_reports_apc_cached_tokens(self):
        batch = PromptProcessingBatch(
            model=SimpleNamespace(),
            uids=[1, 2],
            input_ids=[[4, 5], [6, 7, 8]],
            max_tokens=[1, 1],
            inputs_embeds=mx.ones((2, 3, 4)),
            prompt_kwargs={},
            prefill_step_size=None,
            warm_cache=[],
            apc_meta=[
                {"full_input_ids": [1, 2, 3, 4, 5], "prefix_len": 3},
                None,
            ],
        )
        batch.record_prompt_time(0.5)

        progress = batch.prompt_progress()

        assert [p.prompt_tokens for p in progress] == [5, 3]
        assert [p.cached_tokens for p in progress] == [3, 0]

    def test_prompt_step_schedules_cache_evaluation_asynchronously(self, monkeypatch):
        cache_state = mx.array([1])
        batch = PromptProcessingBatch(
            model=MagicMock(),
            uids=[1],
            input_ids=[[1, 2, 3, 4, 5]],
            max_tokens=[1],
            inputs_embeds=mx.ones((1, 5, 4)),
            prompt_kwargs={},
            prefill_step_size=2,
            warm_cache=[SimpleNamespace(state=cache_state)],
        )
        eval_mock = MagicMock()
        async_eval_mock = MagicMock()
        monkeypatch.setattr(ar_module.mx, "eval", eval_mock)
        monkeypatch.setattr(ar_module.mx, "async_eval", async_eval_mock)
        monkeypatch.setattr(ar_module.mx, "clear_cache", MagicMock())

        assert batch.prompt_step() == 2

        async_eval_mock.assert_called_once_with([cache_state])
        eval_mock.assert_not_called()

    def test_prompt_step_keeps_exact_apc_checkpoint_async(self, monkeypatch):
        cache_state = mx.array([1])
        batch = PromptProcessingBatch(
            model=MagicMock(),
            uids=[1],
            input_ids=[[1, 2, 3, 4, 5]],
            max_tokens=[1],
            inputs_embeds=mx.ones((1, 5, 4)),
            prompt_kwargs={},
            prefill_step_size=2,
            warm_cache=[SimpleNamespace(state=cache_state)],
        )
        batch._next_apc_checkpoint_column = lambda: 2
        batch._store_apc_exact_checkpoints = MagicMock()
        eval_mock = MagicMock()
        async_eval_mock = MagicMock()
        monkeypatch.setattr(ar_module.mx, "eval", eval_mock)
        monkeypatch.setattr(ar_module.mx, "async_eval", async_eval_mock)
        monkeypatch.setattr(ar_module.mx, "clear_cache", MagicMock())

        assert batch.prompt_step() == 2

        async_eval_mock.assert_called_once_with([cache_state])
        eval_mock.assert_not_called()
        batch._store_apc_exact_checkpoints.assert_called_once_with()

    def test_generation_batch_applies_per_sequence_logits_processors(self):
        class FixedLogitModel:
            def __call__(self, input_ids, cache=None, **kwargs):
                token_scores = mx.array([0.0, 10.0, 0.0, 0.0])
                logits = mx.broadcast_to(
                    token_scores, (input_ids.shape[0], input_ids.shape[1], 4)
                )
                return MagicMock(logits=logits)

        seen_contexts = []

        def force_token_2(tokens, logits):
            seen_contexts.append(tokens.tolist())
            token_scores = mx.array([-1e9, -1e9, 0.0, -1e9])
            return mx.broadcast_to(token_scores, logits.shape)

        batch = GenerationBatch(
            model=FixedLogitModel(),
            uids=[0, 1],
            inputs=mx.array([5, 6], dtype=mx.int32),
            prompt_cache=[],
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            stop_criteria=lambda token: False,
            max_tokens=[2, 2],
            token_context=[mx.array([10]), mx.array([20])],
            logits_processors=[[force_token_2], [force_token_2]],
        )

        first = batch.next()
        assert [r.token for r in first] == [5, 6]
        assert seen_contexts == [[10, 5], [20, 6]]

        second = batch.next()
        assert [r.token for r in second] == [2, 2]

    def test_generation_batch_thinking_budget_criteria_can_force_next_token(self):
        class FixedLogitModel:
            def __call__(self, input_ids, cache=None, **kwargs):
                token_scores = mx.array([0.0, 10.0, 0.0, 0.0])
                logits = mx.broadcast_to(
                    token_scores, (input_ids.shape[0], input_ids.shape[1], 4)
                )
                return MagicMock(logits=logits)

        class ForceAfterFirst:
            def __init__(self):
                self.forced_token_id = None

            def __call__(self, token):
                self.forced_token_id = 3 if token == 5 else None

            def pop_forced_token_id(self):
                forced = self.forced_token_id
                self.forced_token_id = None
                return forced

        batch = GenerationBatch(
            model=FixedLogitModel(),
            uids=[0],
            inputs=mx.array([5], dtype=mx.int32),
            prompt_cache=[],
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            stop_criteria=lambda token: False,
            max_tokens=[2],
            thinking_budget_criteria=[ForceAfterFirst()],
        )

        first = batch.next()
        assert [r.token for r in first] == [5]

        second = batch.next()
        assert [r.token for r in second] == [3]

    def test_generation_batch_thinking_budget_does_not_sync_next_token(self):
        class FixedLogitModel:
            def __call__(self, input_ids, cache=None, **kwargs):
                token_scores = mx.array([0.0, 10.0, 0.0, 0.0])
                logits = mx.broadcast_to(
                    token_scores, (input_ids.shape[0], input_ids.shape[1], 4)
                )
                return MagicMock(logits=logits)

        class ForceAfterFirst:
            def __init__(self):
                self.forced_token_id = None

            def __call__(self, token):
                self.forced_token_id = 3 if token == 5 else None

            def pop_forced_token_id(self):
                forced_token_id = self.forced_token_id
                self.forced_token_id = None
                return forced_token_id

        batch = GenerationBatch(
            model=FixedLogitModel(),
            uids=[0],
            inputs=mx.array([5], dtype=mx.int32),
            prompt_cache=[],
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            stop_criteria=lambda token: False,
            max_tokens=[2],
            thinking_budget_criteria=[ForceAfterFirst()],
        )

        original_eval = mx.eval
        with patch.object(generate_module.mx, "eval", wraps=original_eval) as mock_eval:
            first = batch.next()

        assert [r.token for r in first] == [5]
        # GenerationBatch._step synchronizes the current token once. Budget
        # handling must not add a second synchronization for the next token.
        assert mock_eval.call_count == 1
        assert [r.token for r in batch.next()] == [3]

    def test_generation_batch_uses_fused_greedy_decode_without_logprobs(self):
        class FastArgmaxModel:
            def __init__(self):
                self.calls = []

            def fused_greedy_decode(self, input_ids, cache=None, **kwargs):
                self.calls.append(kwargs)
                assert cache == []
                return mx.full(
                    (input_ids.shape[0], input_ids.shape[1]), 7, dtype=mx.int32
                )

        model = FastArgmaxModel()
        batch = GenerationBatch(
            model=model,
            uids=[0, 1],
            inputs=mx.array([5, 6], dtype=mx.int32),
            prompt_cache=[],
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            stop_criteria=lambda token: False,
            max_tokens=[2, 2],
            greedy_sampling=True,
        )
        batch.compute_logprobs = False

        first = batch.next()
        assert [r.token for r in first] == [5, 6]
        assert batch._next_tokens.tolist() == [7, 7]
        assert model.calls == [{}]

    def test_generation_batch_ignores_speculative_argmax_without_fused_decode(self):
        class FallbackArgmaxModel:
            def __init__(self):
                self.calls = []

            def __call__(self, input_ids, cache=None, **kwargs):
                del cache
                self.calls.append(kwargs)
                logits = mx.broadcast_to(
                    mx.array([0.0, 1.0, 4.0, 2.0]),
                    (input_ids.shape[0], input_ids.shape[1], 4),
                )
                return SimpleNamespace(logits=logits)

            def speculative_argmax_from_hidden(self, hidden):
                raise AssertionError("fallback argmax must not select the fused path")

        model = FallbackArgmaxModel()
        batch = GenerationBatch(
            model=model,
            uids=[0],
            inputs=mx.array([5], dtype=mx.int32),
            prompt_cache=[],
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            stop_criteria=lambda token: False,
            max_tokens=[2],
            greedy_sampling=True,
        )
        batch.compute_logprobs = False

        first = batch.next()
        assert [r.token for r in first] == [5]
        assert batch._next_tokens.tolist() == [2]
        assert model.calls == [{}]

    def test_generation_batch_seeds_produce_independent_streams_per_row(self):
        """O30: two rows sharing ONE GenerationBatch (and thus one sampler
        instance) must draw under THEIR OWN declared seeds, not the
        sampler's single construction-time seed."""
        from mlx_vlm.server import generation as server_generation

        class UniformLogitModel:
            def __call__(self, input_ids, cache=None, **kwargs):
                vocab = 4096
                logits = mx.zeros((input_ids.shape[0], input_ids.shape[1], vocab))
                return SimpleNamespace(logits=logits)

        sampler = server_generation._PositionedTargetSampler(
            temperature=1.0, top_p=1.0, seed=0
        )

        batch = GenerationBatch(
            model=UniformLogitModel(),
            uids=[0, 1],
            inputs=mx.array([5, 5], dtype=mx.int32),
            prompt_cache=[],
            sampler=sampler,
            stop_criteria=lambda token: False,
            max_tokens=[8, 8],
            seeds=[111, 222],
        )
        batch.compute_logprobs = False

        row0_tokens = []
        row1_tokens = []
        for _ in range(6):
            for r in batch.next():
                (row0_tokens if r.uid == 0 else row1_tokens).append(r.token)

        assert row0_tokens != row1_tokens

    def test_generation_batch_same_seed_reproduces_regardless_of_batchmates(self):
        """Determinism is keyed by (seed, position) only — a request drawing
        under seed=111 must reproduce byte-identically whether it runs alone
        or is batched alongside an unrelated request with a different seed
        and a different uid (O30 requirement 2)."""
        from mlx_vlm.server import generation as server_generation

        class UniformLogitModel:
            def __call__(self, input_ids, cache=None, **kwargs):
                vocab = 4096
                logits = mx.zeros((input_ids.shape[0], input_ids.shape[1], vocab))
                return SimpleNamespace(logits=logits)

        def make_batch(uids, seeds):
            sampler = server_generation._PositionedTargetSampler(
                temperature=1.0, top_p=1.0, seed=0
            )
            batch = GenerationBatch(
                model=UniformLogitModel(),
                uids=uids,
                inputs=mx.array([5] * len(uids), dtype=mx.int32),
                prompt_cache=[],
                sampler=sampler,
                stop_criteria=lambda token: False,
                max_tokens=[8] * len(uids),
                seeds=seeds,
            )
            batch.compute_logprobs = False
            return batch

        solo = make_batch([0], [111])
        grouped = make_batch([5, 6], [999, 111])

        solo_tokens = []
        grouped_tokens = []
        for _ in range(6):
            solo_tokens.extend(r.token for r in solo.next())
            grouped_tokens.extend(r.token for r in grouped.next() if r.uid == 6)

        assert solo_tokens == grouped_tokens

    def test_prompt_processing_batch_generate_honors_per_row_seeds(self):
        """O30: the FIRST token (sampled inside PromptProcessingBatch.generate,
        before a GenerationBatch even exists) must also honor per-row seeds."""
        from mlx_vlm.server import generation as server_generation

        class UniformLogitModel:
            def __call__(self, input_ids, cache=None, inputs_embeds=None, **kwargs):
                vocab = 4096
                logits = mx.zeros(
                    (inputs_embeds.shape[0], inputs_embeds.shape[1], vocab)
                )
                return SimpleNamespace(logits=logits)

        sampler = server_generation._PositionedTargetSampler(
            temperature=1.0, top_p=1.0, seed=0
        )

        batch = PromptProcessingBatch(
            model=UniformLogitModel(),
            uids=[0, 1],
            input_ids=[[1, 2, 3], [4, 5, 6]],
            max_tokens=[4, 4],
            inputs_embeds=mx.zeros((2, 3, 8)),
            prompt_kwargs={},
            prefill_step_size=None,
            warm_cache=[],
            seeds=[111, 222],
        )

        gen_batch = batch.generate(sampler, lambda token: False)

        first_tokens = gen_batch._next_tokens.tolist()
        assert first_tokens[0] != first_tokens[1]

    def test_speculative_generation_batch_drains_full_round(self, monkeypatch):
        def fake_rounds(*args, **kwargs):
            del args, kwargs
            yield [1, 10], {"round_pos": 0, "round_len": 2}
            yield [2, 11], {"round_pos": 1, "round_len": 2}
            yield [3, 12], {"round_pos": 0, "round_len": 1}

        monkeypatch.setattr(ar_module, "run_speculative_server_rounds", fake_rounds)

        batch = SpeculativeGenerationBatch(
            model=SimpleNamespace(),
            draft_model=SimpleNamespace(),
            draft_kind="eagle3",
            uids=[100, 200],
            first_tokens=mx.array([0, 9], dtype=mx.int32),
            prompt_cache=[],
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            stop_criteria=lambda token: False,
            max_tokens=[10, 10],
            hidden=mx.zeros((2, 1, 1)),
            shared_kv_states=None,
            prompt_tokens=mx.array([[0], [9]], dtype=mx.int32),
        )

        first = batch.next()
        assert [(r.uid, r.token) for r in first] == [(100, 0), (200, 9)]

        second = batch.next()
        assert [(r.uid, r.token) for r in second] == [
            (100, 1),
            (200, 10),
            (100, 2),
            (200, 11),
        ]

    def test_speculative_generation_batch_releases_cache_when_finished(
        self, monkeypatch
    ):
        closed = []

        def fake_rounds(*args, **kwargs):
            del args, kwargs
            try:
                yield [1], {"round_pos": 0, "round_len": 1}
                yield [2], {"round_pos": 0, "round_len": 1}
            finally:
                closed.append(True)

        monkeypatch.setattr(ar_module, "run_speculative_server_rounds", fake_rounds)

        cache = [SimpleNamespace(state=mx.zeros((4,)))]
        batch = SpeculativeGenerationBatch(
            model=SimpleNamespace(),
            draft_model=SimpleNamespace(),
            draft_kind="mtp",
            uids=[100],
            first_tokens=mx.array([0], dtype=mx.int32),
            prompt_cache=cache,
            sampler=lambda logprobs: mx.argmax(logprobs, axis=-1),
            stop_criteria=lambda token: token == 1,
            max_tokens=[10],
            hidden=mx.zeros((1, 1, 1)),
            shared_kv_states={"k": mx.zeros((1,))},
            prompt_tokens=mx.array([[0]], dtype=mx.int32),
        )

        batch.next()
        assert batch.prompt_cache is cache

        responses = batch.next()
        assert [(r.uid, r.token, r.finish_reason) for r in responses] == [
            (100, 1, "stop")
        ]
        assert len(batch) == 0
        assert batch.prompt_cache == []
        assert batch.hidden is None
        assert batch.shared_kv_states is None
        assert closed == [True]
        assert batch.next() == []

    def test_generation_batch_extend_keeps_processor_context_aligned(self):
        class FixedLogitModel:
            def __call__(self, input_ids, cache=None, **kwargs):
                token_scores = mx.array([0.0, 10.0, 0.0, 0.0])
                logits = mx.broadcast_to(
                    token_scores, (input_ids.shape[0], input_ids.shape[1], 4)
                )
                return MagicMock(logits=logits)

        seen_contexts = []

        def force_token_2(tokens, logits):
            seen_contexts.append(tokens.tolist())
            token_scores = mx.array([-1e9, -1e9, 0.0, -1e9])
            return mx.broadcast_to(token_scores, logits.shape)

        sampler = lambda logprobs: mx.argmax(logprobs, axis=-1)
        stop_criteria = lambda token: False
        plain = GenerationBatch(
            model=FixedLogitModel(),
            uids=[0, 1],
            inputs=mx.array([5, 6], dtype=mx.int32),
            prompt_cache=[],
            sampler=sampler,
            stop_criteria=stop_criteria,
            max_tokens=[2, 2],
            logits_processors=[None, None],
        )
        structured = GenerationBatch(
            model=FixedLogitModel(),
            uids=[2],
            inputs=mx.array([7], dtype=mx.int32),
            prompt_cache=[],
            sampler=sampler,
            stop_criteria=stop_criteria,
            max_tokens=[2],
            token_context=[[30]],
            logits_processors=[[force_token_2]],
        )

        plain.extend(structured)
        assert plain.token_context == [[], [], [30]]

        first = plain.next()
        assert [r.token for r in first] == [5, 6, 7]
        assert seen_contexts == [[30, 7]]

    def test_generation_batch_extend_expands_compact_processor_state(self):
        sampler = lambda logprobs: mx.argmax(logprobs, axis=-1)
        stop_criteria = lambda token: False

        def make_batch(uid, processor=None):
            return GenerationBatch(
                model=object(),
                uids=[uid],
                inputs=mx.array([uid + 1], dtype=mx.int32),
                prompt_cache=[],
                sampler=sampler,
                stop_criteria=stop_criteria,
                max_tokens=[2],
                token_context=[[30]] if processor is not None else None,
                logits_processors=[[processor]] if processor is not None else None,
            )

        first_plain = make_batch(0)
        second_plain = make_batch(1)
        structured_processor = lambda tokens, logits: logits
        structured = make_batch(2, structured_processor)

        first_plain.extend(second_plain)
        assert first_plain.logits_processors == []

        first_plain.extend(structured)

        assert first_plain.uids == [0, 1, 2]
        assert first_plain.token_context == [[], [], [30]]
        assert first_plain.logits_processors == [
            None,
            None,
            [structured_processor],
        ]

    def test_generation_batch_extend_discards_inactive_stale_processor_state(self):
        sampler = lambda logprobs: mx.argmax(logprobs, axis=-1)
        stop_criteria = lambda token: False
        finished_structured = GenerationBatch(
            model=MagicMock(),
            uids=[0],
            inputs=mx.array([5], dtype=mx.int32),
            prompt_cache=[],
            sampler=sampler,
            stop_criteria=stop_criteria,
            max_tokens=[2],
            token_context=[[30]],
            logits_processors=[None],
        )
        plain = GenerationBatch(
            model=MagicMock(),
            uids=[1],
            inputs=mx.array([6], dtype=mx.int32),
            prompt_cache=[],
            sampler=sampler,
            stop_criteria=stop_criteria,
            max_tokens=[2],
        )

        finished_structured.extend(plain)

        assert finished_structured.token_context == []
        assert finished_structured.logits_processors == []
        finished_structured.filter([1])
        assert finished_structured.uids == [1]

    def test_generation_batch_extend_promotes_singleton_kv_cache(self):
        def make_kv_cache(value):
            c = KVCache()
            keys = mx.full((1, 2, 3, 4), value, dtype=mx.float32)
            values = mx.full((1, 2, 3, 4), value + 1, dtype=mx.float32)
            c.update_and_fetch(keys, values)
            return c

        sampler = lambda logprobs: mx.argmax(logprobs, axis=-1)
        stop_criteria = lambda token: False
        first = GenerationBatch(
            model=MagicMock(),
            uids=[0],
            inputs=mx.array([5], dtype=mx.int32),
            prompt_cache=[make_kv_cache(1.0)],
            sampler=sampler,
            stop_criteria=stop_criteria,
            max_tokens=[2],
        )
        second = GenerationBatch(
            model=MagicMock(),
            uids=[1],
            inputs=mx.array([6], dtype=mx.int32),
            prompt_cache=[make_kv_cache(3.0)],
            sampler=sampler,
            stop_criteria=stop_criteria,
            max_tokens=[2],
        )

        first.extend(second)

        assert isinstance(first.prompt_cache[0], BatchKVCache)
        assert first.prompt_cache[0].left_padding.tolist() == [0, 0]
        assert first.prompt_cache[0].keys.shape[0] == 2
        assert first._next_tokens.tolist() == [5, 6]

    def test_remove_from_unprocessed(self, mock_model, mock_processor):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=50,
        )
        uids = gen.insert([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        assert len(gen.unprocessed_prompts) == 3

        assert gen.remove(uids[1]) is True
        assert len(gen.unprocessed_prompts) == 2
        remaining_uids = [seq[0] for seq in gen.unprocessed_prompts]
        assert uids[1] not in remaining_uids
        assert uids[0] in remaining_uids
        assert uids[2] in remaining_uids

    def test_remove_missing_uid_returns_false(self, mock_model, mock_processor):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=50,
        )
        gen.insert([[1, 2, 3]])
        assert gen.remove(9999) is False

    def test_batch_generator_empty_generation_batch_does_not_seed_flat_processors(
        self, mock_model, mock_processor
    ):
        """Regression: BatchGenerator must not seed its empty internal
        GenerationBatch with the flat broadcast logits_processors list.

        The empty batch starts with zero uids; per-uid lists are appended
        via extend() as sequences merge in from PromptProcessingBatch.
        Seeding the empty batch with a flat list mixes flat callables and
        per-uid lists, and `_step` then crashes with
        ``TypeError: 'function' object is not iterable`` when it tries to
        iterate ``self.logits_processors[i]`` and finds a bare callable.
        """
        rep_penalty = lambda tokens, logits: logits  # noqa: E731

        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=50,
            logits_processors=[rep_penalty],
        )
        # The empty inner batch must start with no per-uid entries —
        # NOT the broadcast flat list.
        assert gen._generation_batch.logits_processors == []
        # And the broadcast list is preserved on the outer BatchGenerator
        # so insert() can replicate it per-uid when callers don't supply
        # an explicit list.
        assert gen.logits_processors == [rep_penalty]

    @pytest.mark.parametrize("cancelled_row", [0, 1])
    def test_remove_from_active_prefill(
        self, mock_model, mock_processor, cancelled_row
    ):
        with contextlib.closing(
            BatchGenerator(
                mock_model.language_model,
                mock_processor,
                prefill_batch_size=2,
                prefill_step_size=6,
                max_tokens=2,
            )
        ) as gen:
            prompts = [[1, 2, 3, 4], list(range(1, 14))]
            uids = gen.insert(
                prompts,
                prompt_kwargs=[
                    {"inputs_embeds": mx.zeros((1, len(ids), 4))} for ids in prompts
                ],
            )
            gen.next()
            batch = gen._prompt_batch
            survivor = uids[1 - cancelled_row]

            assert gen.remove(uids[cancelled_row]) is True
            assert gen._prompt_batch is batch
            assert batch.uids == [survivor]
            assert batch._processed_prompt_columns == 3
            assert batch._input_ids.shape == (1, 10)
            assert not gen.unprocessed_prompts

            responses = []
            for _ in range(10):
                if not gen.has_work:
                    break
                progress, tokens = gen.next()
                assert all(p.uid == survivor for p in progress)
                responses.extend(tokens)
            assert not gen.has_work
            assert responses and all(r.uid == survivor for r in responses)

    def test_remove_all_prefill_rows_releases_apc(self, mock_model, mock_processor):
        manager = MagicMock()
        blocks = [object(), object()]
        with contextlib.closing(
            BatchGenerator(mock_model.language_model, mock_processor)
        ) as gen:
            batch = PromptProcessingBatch(
                model=mock_model.language_model,
                uids=[0, 1],
                input_ids=[[1, 2], [3, 4]],
                max_tokens=[1, 1],
                inputs_embeds=mx.zeros((2, 2, 4)),
                prompt_kwargs={},
                warm_cache=[],
                apc_manager=manager,
                apc_meta=[{"apc_blocks": [block]} for block in blocks],
            )
            gen._prompt_batch = batch

            assert gen.remove(0) is True
            manager.release.assert_called_once_with([blocks[0]])
            assert gen.remove(1) is True
            manager.release.assert_called_with([blocks[1]])
            assert manager.release.call_count == 2
            assert gen._prompt_batch is None
            assert not gen.has_work

    def test_remove_right_padded_prefill_preserves_finished_rows(self):
        class EchoModel:
            def __call__(self, inputs, **kwargs):
                return SimpleNamespace(logits=mx.eye(16)[inputs])

        batch = PromptProcessingBatch(
            model=EchoModel(),
            uids=[10, 11, 12],
            input_ids=[[1, 2, 3, 4, 5, 6, 7], [5, 6], [6, 7, 8]],
            max_tokens=[1, 1, 1],
            inputs_embeds=mx.zeros((3, 7, 4)),
            prompt_kwargs={
                "position_ids": mx.broadcast_to(mx.arange(7)[None, None], (3, 3, 7)),
                "rope_deltas": mx.array([[10], [11], [12]]),
            },
            prefill_step_size=2,
            warm_cache=[],
            right_pad_per_row=[0, 5, 4],
        )
        batch.prompt_step()
        batch.remove(10)
        assert batch._prompt_kwargs["position_ids"].shape == (3, 2, 5)
        assert batch._prompt_kwargs["rope_deltas"].tolist() == [[11], [12]]
        while batch.needs_processing():
            batch.prompt_step()
        decoded = batch.generate(lambda x: mx.argmax(x, axis=-1), lambda _: False)
        assert [(r.uid, r.token) for r in decoded.next()] == [(11, 6), (12, 8)]

    # Fork (O30): per-row seeds must follow a row removed during prefill, or
    # the survivors' first positioned sample rejects the batch size.
    @pytest.mark.parametrize("cancelled", [10, 11])
    def test_remove_from_prefill_keeps_per_row_seeds_aligned(self, cancelled):
        class EchoModel:
            def __call__(self, inputs, **kwargs):
                return SimpleNamespace(logits=mx.eye(16)[inputs])

        seeds = {10: 101, 11: 202, 12: 303}
        batch = PromptProcessingBatch(
            model=EchoModel(),
            uids=list(seeds),
            input_ids=[[1, 2, 3, 4], [5, 6, 7, 8], [6, 7, 8, 9]],
            max_tokens=[1, 1, 1],
            inputs_embeds=mx.zeros((3, 4, 4)),
            prompt_kwargs={},
            prefill_step_size=2,
            warm_cache=[],
            seeds=list(seeds.values()),
        )
        batch.prompt_step()
        batch.remove(cancelled)
        survivors = [uid for uid in seeds if uid != cancelled]
        assert batch.seeds == [seeds[uid] for uid in survivors]
        while batch.needs_processing():
            batch.prompt_step()
        sampler = ar_module._PositionedTargetSampler(temperature=1.0, top_p=1.0, seed=0)
        decoded = batch.generate(sampler, lambda _: False)
        assert decoded.seeds == [seeds[uid] for uid in survivors]
        assert [r.uid for r in decoded.next()] == survivors

    def test_remove_cancels_image_prefill_and_releases_cache(
        self, mock_model, mock_processor
    ):
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
            max_tokens=50,
        )
        prompt_batch = PromptProcessingBatch(
            model=mock_model.language_model,
            uids=[7],
            max_tokens=[50],
            input_ids=[[1, mock_model.config.image_token_index, 2]],
            inputs_embeds=mx.zeros((1, 3, 4)),
            prompt_kwargs={},
            warm_cache=[BatchKVCache([0])],
        )
        gen._prompt_batch = prompt_batch

        assert gen.remove(7) is True
        assert prompt_batch.uids == []
        assert prompt_batch.prompt_cache == []
        assert gen._prompt_batch is None


# ============================================================================
# Tests for batch_generate function
# ============================================================================


@pytest.mark.parametrize(
    "options, message",
    [
        ({"max_pixels": 0}, "max_pixels must be positive"),
        ({"min_pixels": -1}, "min_pixels must be positive"),
        ({"min_pixels": 4096, "max_pixels": 1024}, "min_pixels must not exceed"),
    ],
)
def test_batch_generate_rejects_invalid_pixel_limits(
    mock_model, mock_processor, options, message
):
    with pytest.raises(ValueError, match=message):
        ar_module.batch_generate(
            mock_model,
            mock_processor,
            prompts=["OCR:"],
            images=["unused.png"],
            **options,
        )


@pytest.mark.parametrize("media", [{}, {"audios": ["a"]}, {"videos": ["v"]}])
def test_batch_generate_pixel_limits_require_images(mock_model, mock_processor, media):
    with pytest.raises(TypeError, match="image-only batch"):
        ar_module.batch_generate(
            mock_model,
            mock_processor,
            prompts=["OCR:"],
            images=["unused.png"] if media else None,
            max_pixels=4096,
            **media,
        )


def test_batch_generate_rejects_unsupported_pixel_limits(mock_model, mock_processor):
    with pytest.raises(TypeError, match="does not support min_pixels"):
        ar_module.batch_generate(
            mock_model,
            mock_processor,
            prompts=["OCR:"],
            images=["unused.png"],
            max_pixels=4096,
        )


class TestBatchGenerate:
    """Tests for the batch_generate function."""

    @patch.object(ar_module, "_generate_batch")
    def test_text_only_batch(self, mock_generate_batch, mock_model, mock_processor):
        """Test batch generation without images."""
        from mlx_vlm.generate import batch_generate

        mock_generate_batch.return_value = (
            ["Response 1", "Response 2"],
            BatchStats(prompt_tokens=20, generation_tokens=10),
        )

        prompts = ["Hello", "World"]
        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=None,
            prompts=prompts,
            max_tokens=50,
        )

        assert isinstance(response, BatchResponse)
        assert response.texts == ["Response 1", "Response 2"]
        mock_generate_batch.assert_called_once()

    def test_generate_batch_passes_mask_and_split_prompt_kwargs_to_generator(
        self, mock_model, mock_processor
    ):
        """BatchGenerator receives the dense rows and their padding metadata."""

        class _EmbeddingOutput:
            def __init__(self, inputs_embeds, position_ids):
                self.inputs_embeds = inputs_embeds
                self.position_ids = position_ids

            def to_dict(self):
                return {
                    "inputs_embeds": self.inputs_embeds,
                    "position_ids": self.position_ids,
                }

        class _StopInsert(Exception):
            pass

        batch_size = 3
        seq_len = 5
        hidden_size = 7
        input_ids = mx.array(
            [
                [0, 0, 11, 12, 13],
                [21, 22, 23, 24, 25],
                [0, 31, 32, 33, 34],
            ],
            dtype=mx.int32,
        )
        attention_mask = mx.array(
            [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 1]],
            dtype=mx.int32,
        )
        prepared_attention_mask = attention_mask
        inputs_embeds = mx.arange(
            batch_size * seq_len * hidden_size, dtype=mx.float32
        ).reshape(batch_size, seq_len, hidden_size)
        position_ids = mx.arange(batch_size * seq_len, dtype=mx.int32).reshape(
            batch_size, seq_len
        )
        embedding_output = _EmbeddingOutput(inputs_embeds, position_ids)

        def fake_insert(
            self,
            prompts,
            max_tokens,
            prompt_kwargs=None,
            logits_processors=None,
            attention_mask=None,
        ):
            assert mx.array_equal(prompts, input_ids)
            assert mx.array_equal(attention_mask, prepared_attention_mask)
            assert len(prompt_kwargs) == batch_size
            for i, kw in enumerate(prompt_kwargs):
                assert kw["inputs_embeds"].shape == (1, seq_len, hidden_size)
                assert kw["position_ids"].shape == (1, seq_len)
                assert kw["inputs_embeds"].tolist() == inputs_embeds[i : i + 1].tolist()
                assert kw["position_ids"].tolist() == position_ids[i : i + 1].tolist()
            raise _StopInsert

        with (
            patch.object(
                ar_module,
                "apply_chat_template",
                side_effect=lambda processor, config, prompt, **kwargs: prompt,
            ),
            patch.object(
                ar_module,
                "prepare_inputs",
                return_value={
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                },
            ),
            patch.object(
                mock_model, "get_input_embeddings", return_value=embedding_output
            ),
            patch.object(ar_module.BatchGenerator, "insert", new=fake_insert),
        ):
            with pytest.raises(_StopInsert):
                ar_module._generate_batch(
                    mock_model,
                    mock_processor,
                    prompts=["alpha", "beta", "gamma"],
                    max_tokens=5,
                )

    def test_split_prompt_kwargs_handles_native_mrope_position_ids(self):
        batch_size = 2
        seq_len = 4
        position_ids = mx.arange(3 * batch_size * seq_len, dtype=mx.int32).reshape(
            3, batch_size, seq_len
        )

        rows = ar_module._split_prompt_kwargs_per_row(
            {"position_ids": position_ids}, batch_size
        )

        assert len(rows) == batch_size
        assert rows[0]["position_ids"].shape == (3, 1, seq_len)
        assert rows[1]["position_ids"].shape == (3, 1, seq_len)
        assert rows[0]["position_ids"].tolist() == position_ids[:, :1, :].tolist()
        assert rows[1]["position_ids"].tolist() == position_ids[:, 1:2, :].tolist()

    @patch.object(ar_module, "_generate_batch")
    @patch("mlx_vlm.utils.process_image")
    def test_with_images_same_shape(
        self, mock_process_image, mock_generate_batch, mock_model, mock_processor
    ):
        """Test batch generation with images of the same shape."""
        from PIL import Image

        from mlx_vlm.generate import batch_generate

        # Create mock images of the same size
        mock_img1 = MagicMock(spec=Image.Image)
        mock_img1.height = 224
        mock_img1.width = 224

        mock_img2 = MagicMock(spec=Image.Image)
        mock_img2.height = 224
        mock_img2.width = 224

        mock_process_image.side_effect = [mock_img1, mock_img2]
        mock_generate_batch.return_value = (
            ["Response 1", "Response 2"],
            BatchStats(prompt_tokens=40, generation_tokens=20),
        )

        prompts = ["Describe image 1", "Describe image 2"]
        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=["path/to/img1.jpg", "path/to/img2.jpg"],
            prompts=prompts,
            max_tokens=50,
        )

        assert isinstance(response, BatchResponse)
        assert len(response.texts) == 2
        # Same shape images should be processed in one batch
        assert mock_generate_batch.call_count == 1

    @patch.object(ar_module, "_generate_batch")
    @patch("mlx_vlm.utils.process_image")
    def test_with_images_different_shapes(
        self, mock_process_image, mock_generate_batch, mock_model, mock_processor
    ):
        """Test batch generation with images of different shapes."""
        from PIL import Image

        from mlx_vlm.generate import batch_generate

        # Create mock images of different sizes
        mock_img1 = MagicMock(spec=Image.Image)
        mock_img1.height = 224
        mock_img1.width = 224

        mock_img2 = MagicMock(spec=Image.Image)
        mock_img2.height = 336
        mock_img2.width = 336

        mock_img3 = MagicMock(spec=Image.Image)
        mock_img3.height = 224
        mock_img3.width = 224

        mock_process_image.side_effect = [mock_img1, mock_img2, mock_img3]

        # Return correct number of responses for each group:
        # Group 1 (224x224): 2 images (img1, img3) -> 2 responses
        # Group 2 (336x336): 1 image (img2) -> 1 response
        mock_generate_batch.side_effect = [
            (
                ["Response 1", "Response 3"],
                BatchStats(
                    prompt_tokens=20,
                    prompt_time=0.1,
                    generation_tokens=10,
                    generation_time=0.2,
                ),
            ),
            (
                ["Response 2"],
                BatchStats(
                    prompt_tokens=10,
                    prompt_time=0.15,
                    generation_tokens=5,
                    generation_time=0.3,
                ),
            ),
        ]

        prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=["img1.jpg", "img2.jpg", "img3.jpg"],
            prompts=prompts,
            max_tokens=50,
            group_by_shape=True,
        )

        assert isinstance(response, BatchResponse)
        # Different shapes should result in multiple batches (2 groups: 224x224 and 336x336)
        assert mock_generate_batch.call_count == 2
        # All 3 responses should be present
        assert len(response.texts) == 3
        # Check aggregation through batch_generate itself, across both groups.
        assert response.stats.prompt_tokens == 30
        assert response.stats.prompt_time == pytest.approx(0.25)
        assert response.stats.generation_tokens == 15
        assert response.stats.generation_time == pytest.approx(0.5)
        assert response.stats.prompt_tps == pytest.approx(120.0)
        assert response.stats.generation_tps == pytest.approx(30.0)

    @patch.object(ar_module, "_generate_batch")
    @patch("mlx_vlm.utils.process_image")
    def test_track_image_sizes(
        self, mock_process_image, mock_generate_batch, mock_model, mock_processor
    ):
        """Test that image sizes are tracked correctly."""
        from PIL import Image

        from mlx_vlm.generate import batch_generate

        mock_img = MagicMock(spec=Image.Image)
        mock_img.height = 512
        mock_img.width = 384

        mock_process_image.return_value = mock_img
        mock_generate_batch.return_value = (
            ["Response"],
            BatchStats(prompt_tokens=20, generation_tokens=10),
        )

        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=["test.jpg"],
            prompts=["Describe this"],
            track_image_sizes=True,
        )

        assert response.image_sizes is not None
        assert response.image_sizes[0] == (512, 384)

    @patch.object(ar_module, "_generate_batch")
    @patch("mlx_vlm.utils.process_image")
    def test_disable_track_image_sizes(
        self, mock_process_image, mock_generate_batch, mock_model, mock_processor
    ):
        """Test that image sizes tracking can be disabled."""
        from PIL import Image

        from mlx_vlm.generate import batch_generate

        mock_img = MagicMock(spec=Image.Image)
        mock_img.height = 512
        mock_img.width = 384

        mock_process_image.return_value = mock_img
        mock_generate_batch.return_value = (
            ["Response"],
            BatchStats(prompt_tokens=20, generation_tokens=10),
        )

        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=["test.jpg"],
            prompts=["Describe this"],
            track_image_sizes=False,
        )

        assert response.image_sizes is None

    @patch.object(ar_module, "_generate_batch")
    def test_per_sample_max_tokens(
        self, mock_generate_batch, mock_model, mock_processor
    ):
        """Test batch generation with per-sample max_tokens."""
        from mlx_vlm.generate import batch_generate

        mock_generate_batch.return_value = (
            ["Short", "Long response here"],
            BatchStats(),
        )

        prompts = ["Short prompt", "Longer prompt here"]
        max_tokens = [50, 200]

        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=None,
            prompts=prompts,
            max_tokens=max_tokens,
        )

        assert isinstance(response, BatchResponse)
        assert len(response.texts) == 2

    @patch.object(ar_module, "_generate_batch")
    @patch("mlx_vlm.utils.process_image")
    def test_single_image_string(
        self, mock_process_image, mock_generate_batch, mock_model, mock_processor
    ):
        """Test that a single image string is converted to list."""
        from PIL import Image

        from mlx_vlm.generate import batch_generate

        mock_img = MagicMock(spec=Image.Image)
        mock_img.height = 224
        mock_img.width = 224

        mock_process_image.return_value = mock_img
        mock_generate_batch.return_value = (["Response"], BatchStats())

        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images="single_image.jpg",  # String, not list
            prompts=["Describe this"],
        )

        assert isinstance(response, BatchResponse)
        mock_process_image.assert_called_once()

    @patch.object(ar_module, "_generate_batch")
    @patch("mlx_vlm.utils.process_image")
    def test_verbose_output(
        self,
        mock_process_image,
        mock_generate_batch,
        mock_model,
        mock_processor,
        capsys,
    ):
        """Test verbose output in batch generation."""
        from PIL import Image

        from mlx_vlm.generate import batch_generate

        mock_img = MagicMock(spec=Image.Image)
        mock_img.height = 224
        mock_img.width = 224

        mock_process_image.return_value = mock_img
        mock_generate_batch.return_value = (
            ["Response"],
            BatchStats(
                prompt_tokens=100,
                prompt_time=0.1,
                generation_tokens=50,
                generation_time=0.2,
            ),
        )

        batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=["test.jpg"],
            prompts=["Describe this"],
            verbose=True,
        )

        captured = capsys.readouterr()
        assert "[batch_generate]" in captured.out

    @patch.object(ar_module, "_generate_batch")
    @patch("mlx_vlm.utils.process_image")
    def test_disable_grouping(
        self, mock_process_image, mock_generate_batch, mock_model, mock_processor
    ):
        """Test batch generation with grouping disabled."""
        from PIL import Image

        from mlx_vlm.generate import batch_generate

        # Create mock images of different sizes
        mock_img1 = MagicMock(spec=Image.Image)
        mock_img1.height = 224
        mock_img1.width = 224

        mock_img2 = MagicMock(spec=Image.Image)
        mock_img2.height = 336
        mock_img2.width = 336

        mock_process_image.side_effect = [mock_img1, mock_img2]
        # When grouping is disabled, both images are in one group
        mock_generate_batch.return_value = (["Response 1", "Response 2"], BatchStats())

        response = batch_generate(
            model=mock_model,
            processor=mock_processor,
            images=["img1.jpg", "img2.jpg"],
            prompts=["Prompt 1", "Prompt 2"],
            group_by_shape=False,  # Disable grouping
        )

        assert isinstance(response, BatchResponse)
        assert len(response.texts) == 2


# ============================================================================
# Edge Cases
# ============================================================================


class TestEdgeCases:
    """Tests for edge cases in batch generation."""

    def test_empty_prompts_list(self, mock_model, mock_processor):
        """Test behavior with empty prompts list."""
        gen = BatchGenerator(
            model=mock_model.language_model,
            processor=mock_processor,
        )

        uids = gen.insert([])
        assert uids == []
        assert gen.uid_count == 0

    def test_single_token_prompt(self):
        """Test left padding with single token prompts."""
        prompts = [[1], [2], [3]]
        padded = _left_pad_prompts(prompts)

        assert padded.shape == (3, 1)
        assert mx.array_equal(padded[0], mx.array([1]))

    def test_very_long_prompt(self):
        """Test left padding with very long prompts."""
        short_prompt = [1, 2]
        long_prompt = list(range(1000))

        padded = _left_pad_prompts([short_prompt, long_prompt])

        assert padded.shape == (2, 1000)
        # First prompt should have 998 padding tokens
        assert padded[0, 0].item() == 0
        assert padded[0, -1].item() == 2


# ============================================================================
# Tests for ThinkingBudgetCriteria
# ============================================================================


class FakeTokenizer:
    """Mock tokenizer that maps token strings to fixed IDs."""

    TOKEN_MAP = {"<think>": 99, "</think>": 100, "\n": 10}

    def decode(self, tokens):
        strings = {token: text for text, token in self.TOKEN_MAP.items()}
        return "".join(strings.get(token, "x") for token in tokens)

    def encode(self, text, add_special_tokens=False):
        if text in self.TOKEN_MAP:
            return [self.TOKEN_MAP[text]]
        return [0]


class TestThinkingBudgetCriteria:
    """Tests for ThinkingBudgetCriteria class."""

    def test_thinking_model(self):
        """Test thinking budget for thinking models (enable_thinking=True)."""
        criteria = ThinkingBudgetCriteria(
            tokenizer=FakeTokenizer(),
            thinking_budget=5,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=True,
        )

        # enable_thinking=True — already in thinking mode
        assert criteria.in_thinking is True

        # Tokens within budget return None
        for i in range(5):
            assert criteria(50 + i) is None
        assert criteria.thinking_token_count == 5
        assert criteria.budget_exceeded is False

        # Exceeding budget forces \n then </think>
        assert criteria(60) == 10  # \n
        assert criteria(60) == 100  # </think>
        assert criteria.budget_exceeded is True

        # End token resets state
        assert criteria(100) is None
        assert criteria.in_thinking is False
        assert criteria.budget_exceeded is False

    def test_non_thinking_model(self):
        """Test thinking budget for non-thinking models (enable_thinking=False)."""
        criteria = ThinkingBudgetCriteria(
            tokenizer=FakeTokenizer(),
            thinking_budget=3,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=False,
        )

        # Not in thinking initially
        assert criteria.in_thinking is False

        # Tokens are not counted — model is not in thinking mode
        criteria(50)
        criteria(51)
        assert criteria.thinking_token_count == 0

        # Start token does NOT enter thinking mode when enable_thinking=False
        assert criteria(99) is None
        assert criteria.in_thinking is False

        # Tokens still not counted
        for i in range(3):
            assert criteria(50 + i) is None
        assert criteria.thinking_token_count == 0
        assert criteria.budget_exceeded is False

    def test_self_opening_model_budget_still_enforced(self):
        """Regression test for issue #1911."""
        criteria = ThinkingBudgetCriteria(
            tokenizer=FakeTokenizer(),
            thinking_budget=5,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=True,
            prompt_preopens_thinking=False,
        )

        assert criteria.in_thinking is False

        assert criteria(99) is None
        assert criteria.in_thinking is True

        for i in range(5):
            assert criteria(50 + i) is None
        assert criteria.thinking_token_count == 5
        assert criteria.budget_exceeded is False

        assert criteria(60) == 10  # \n
        assert criteria.pop_forced_token_id() == 10
        assert criteria(60) == 100  # </think>
        assert criteria.pop_forced_token_id() == 100
        assert criteria.budget_exceeded is True

    def _make_criteria(self, enable_thinking=True, prompt_preopens_thinking=True):
        return ThinkingBudgetCriteria(
            tokenizer=FakeTokenizer(),
            thinking_budget=5,
            thinking_end_token="</think>",
            thinking_start_token="<think>",
            enable_thinking=enable_thinking,
            prompt_preopens_thinking=prompt_preopens_thinking,
        )

    def test_pop_forced_token_id_safe_before_first_call(self):
        """Regression: pop_forced_token_id must be safe before __call__ ever runs.

        forced_token_id has to be initialised in __init__; otherwise the first
        pop_forced_token_id (e.g. on the very first decode step) raises
        AttributeError. This crashed real generations on Gemma-style models
        whose first generated token is the thinking delimiter.
        """
        criteria = self._make_criteria()
        # No __call__ yet: there is no pending token ID to consume.
        assert criteria.pop_forced_token_id() is None

    def test_pop_forced_token_id_safe_after_start_delimiter(self):
        """Regression: the start-token early return in __call__ does not set
        forced_token_id, so pop_forced_token_id must remain safe afterwards."""
        criteria = self._make_criteria()
        # First generated token is the start delimiter -> early return, no force.
        assert criteria(99) is None
        assert criteria.pop_forced_token_id() is None

    def test_pop_forced_token_id_safe_after_end_delimiter(self):
        """Regression: the end-token early return in __call__ does not set
        forced_token_id, so pop_forced_token_id must remain safe afterwards."""
        criteria = self._make_criteria()
        # End delimiter resets thinking state and returns None without forcing.
        assert criteria(100) is None
        assert criteria.pop_forced_token_id() is None

    def test_pop_forced_token_id_emits_forced_token_when_budget_exceeded(self):
        """End-to-end: once the budget is exceeded, the token returned by
        __call__ is the same one pop_forced_token_id exposes to the generator."""
        criteria = self._make_criteria()
        # Burn the budget (5 tokens), then trip it on the 6th.
        for i in range(5):
            assert criteria(50 + i) is None
        forced = criteria(60)  # \n forced
        assert forced == 10
        assert criteria.pop_forced_token_id() == 10

    def test_pop_forced_token_id_consumes_pending_token_id(self):
        criteria = self._make_criteria()
        for i in range(5):
            assert criteria(50 + i) is None

        assert criteria(60) == 10
        assert criteria.pop_forced_token_id() == 10
        assert criteria.pop_forced_token_id() is None


class TestSamplerArgs:
    """Tests for sampler argument forwarding."""

    @patch.object(generate_module.cache, "make_prompt_cache", return_value=[])
    @patch.object(generate_module, "make_logits_processors", return_value=[])
    @patch.object(generate_module, "make_sampler")
    def test_generate_step_passes_sampling_and_logits_processor_args(
        self,
        mock_make_sampler,
        mock_make_logits_processors,
        _mock_prompt_cache,
    ):
        mock_make_sampler.return_value = lambda logprobs: mx.array([0])

        model = MagicMock()
        model.language_model.return_value = MagicMock(
            logits=mx.zeros((1, 1, 4)),
            cross_attention_states=None,
            encoder_outputs=None,
        )

        embedding_output = MagicMock()
        embedding_output.inputs_embeds = mx.zeros((1, 1, 4))
        embedding_output.to_dict.return_value = {}
        model.get_input_embeddings.return_value = embedding_output

        gen = generate_module.generate_step(
            input_ids=mx.array([[1]], dtype=mx.int32),
            model=model,
            pixel_values=None,
            mask=None,
            max_tokens=1,
            temperature=0.7,
            top_p=0.9,
            min_p=0.05,
            top_k=32,
            repetition_penalty=1.15,
            repetition_context_size=512,
            presence_penalty=0.2,
            presence_context_size=256,
            frequency_penalty=0.3,
            frequency_context_size=128,
            logit_bias={3: -0.75},
        )

        next(gen)

        mock_make_sampler.assert_called_once_with(
            temp=0.7,
            top_p=0.9,
            min_p=0.05,
            top_k=32,
            top_n_sigma=0.0,
            p_less=False,
            typical_p=1.0,
        )
        mock_make_logits_processors.assert_called_once_with(
            {3: -0.75}, 1.15, 512, 0.2, 256, 0.3, 128
        )

    @patch.object(generate_module.cache, "make_prompt_cache", return_value=[])
    @patch.object(generate_module, "make_logits_processors", return_value=[])
    @patch.object(ar_module, "_PositionedTargetSampler")
    def test_seeded_top_k_uses_positioned_target_sampler(
        self,
        mock_positioned_sampler,
        _mock_logits_processors,
        _mock_prompt_cache,
    ):
        mock_positioned_sampler.return_value = lambda logprobs: mx.array([0])
        model = MagicMock()
        model.language_model.return_value = MagicMock(
            logits=mx.zeros((1, 1, 4)),
            cross_attention_states=None,
            encoder_outputs=None,
        )
        embedding_output = MagicMock()
        embedding_output.inputs_embeds = mx.zeros((1, 1, 4))
        embedding_output.to_dict.return_value = {}
        model.get_input_embeddings.return_value = embedding_output

        gen = generate_module.generate_step(
            input_ids=mx.array([[1]], dtype=mx.int32),
            model=model,
            pixel_values=None,
            mask=None,
            max_tokens=1,
            temperature=1.0,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            seed=7,
        )
        next(gen)

        # Fork: deployed sampling also forwards min_p through the seeded path.
        mock_positioned_sampler.assert_called_once_with(
            temperature=1.0,
            top_p=0.95,
            top_k=40,
            min_p=0.05,
            seed=7,
            top_n_sigma=0.0,
            p_less=False,
            typical_p=1.0,
        )


@pytest.mark.parametrize("top_p", [1.0, 0.95])
def test_positioned_target_sampler_honors_top_k(top_p):
    sampler = ar_module._PositionedTargetSampler(
        temperature=1.0,
        top_p=top_p,
        top_k=2,
        seed=42,
    )
    logits = mx.array([[0.0, 1.0, 2.0, 3.0]], dtype=mx.float32)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    repeated = mx.repeat(logprobs, 32, axis=0)

    tokens = sampler.sample_target(
        repeated,
        row_ids=[0] * 32,
        positions=list(range(32)),
    )
    mx.eval(tokens)

    assert set(tokens.tolist()) <= {2, 3}


@pytest.mark.parametrize("penalty", ["repetition", "presence", "frequency"])
@pytest.mark.parametrize("context_size", [0, 3, 20])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "history",
    [
        [],
        [0, 0, 2, 5, 0],
        [-1, 0, 2, -1, 2, 0],
        [-200, -1, 6, 7, 2**31 - 1],
        [2, 2, 2, -200, 6, 0],
    ],
    ids=["empty", "valid-repeats", "negative-marker", "only-invalid", "window-edge"],
)
def test_penalties_ignore_non_vocabulary_ids(
    penalty, context_size, compiled, dtype, history
):
    values = [[0, -3, 3, 6, -6, 9], [3, 6, -6, 0, 9, -3]]
    expected = np.array(values, dtype=np.float32)
    window = history[-context_size:]
    for token in set(window):
        if not 0 <= token < expected.shape[-1]:
            continue
        if penalty == "repetition":
            expected[:, token] = np.where(
                expected[:, token] < 0,
                expected[:, token] * 1.5,
                expected[:, token] / 1.5,
            )
        else:
            count = window.count(token) if penalty == "frequency" else 1
            expected[:, token] -= 1.5 * count

    processor = getattr(sampling, f"make_{penalty}_penalty")(1.5, context_size)
    if compiled:
        processor = mx.compile(processor)
    actual = processor(mx.array(history, dtype=mx.int32), mx.array(values, dtype=dtype))
    assert actual.dtype == dtype
    np.testing.assert_array_equal(np.array(actual.astype(mx.float32)), expected)


@pytest.mark.parametrize("penalty", ["repetition", "presence", "frequency"])
@pytest.mark.parametrize("unsigned_array", [False, True], ids=["list", "uint32"])
def test_penalties_preserve_token_container_support(penalty, unsigned_array):
    tokens = [0, 0, 1, 1000]
    if unsigned_array:
        tokens = mx.array(tokens + [2**32 - 1], dtype=mx.uint32)
    else:
        tokens.append(-200)
    processor = getattr(sampling, f"make_{penalty}_penalty")(1.5)
    expected = {
        "repetition": [[2.0, 4.0, 9.0]],
        "presence": [[1.5, 4.5, 9.0]],
        "frequency": [[0.0, 4.5, 9.0]],
    }
    assert processor(tokens, mx.array([[3.0, 6.0, 9.0]])).tolist() == expected[penalty]


@pytest.mark.parametrize("penalty", ["repetition", "presence", "frequency"])
@pytest.mark.parametrize("marker", [-200, 256], ids=["negative", "past-vocab"])
@pytest.mark.parametrize("prefill_step_size", [None, 1, 2048])
def test_generate_step_penalties_ignore_image_markers(
    penalty, marker, prefill_step_size
):
    prompt = mx.array([[1, marker, 2]])
    scores = [0.0] * 256
    scores[56], scores[57] = 10.0, 9.5
    model = SimpleNamespace(
        config=SimpleNamespace(),
        language_model=lambda *args, **kwargs: LanguageModelOutput(
            logits=mx.array(scores)[None, None, :]
        ),
        get_input_embeddings=lambda *args, **kwargs: InputEmbeddingsFeatures(
            inputs_embeds=mx.zeros((1, 12, 4))
        ),
    )
    seen = []

    def record_history(tokens, logits):
        seen.append(tokens.tolist())
        return logits

    generated = list(
        generate_module.generate_step(
            prompt,
            model,
            pixel_values=None,
            mask=None,
            prompt_cache=[],
            max_tokens=2,
            temperature=0,
            prefill_step_size=prefill_step_size,
            logits_processors=[record_history],
            **{f"{penalty}_penalty": 1.1, f"{penalty}_context_size": 0},
        )
    )
    tokens = [token for token, _ in generated]
    assert tokens == [56, 57]
    for i, history in enumerate(seen):
        assert history == prompt[0].tolist() + tokens[:i]


@pytest.mark.parametrize("prefix_length", [0, 2, 9])
@pytest.mark.parametrize("prefill_step_size", [None, 1, 4, 2048])
@pytest.mark.parametrize("penalty", ["repetition", "presence", "frequency"])
def test_generate_step_preserves_history_across_prefill(
    prefix_length, prefill_step_size, penalty
):
    prompt = mx.array([[2, 0, 2, 4]])
    scores = mx.array([0.0, 0.0, 10.0, 9.5, 0.0])
    model = SimpleNamespace(
        config=SimpleNamespace(),
        language_model=lambda *args, **kwargs: LanguageModelOutput(
            logits=scores[None, None, :]
        ),
        get_input_embeddings=lambda *args, **kwargs: InputEmbeddingsFeatures(
            inputs_embeds=mx.zeros((1, prefix_length + prompt.shape[1], 4))
        ),
    )
    seen = []

    def record_history(tokens, logits):
        seen.append(tokens.tolist())
        return logits

    generated = list(
        generate_module.generate_step(
            prompt,
            model,
            pixel_values=None,
            mask=None,
            prompt_cache=[],
            max_tokens=4,
            temperature=0,
            prefill_step_size=prefill_step_size,
            logits_processors=[record_history],
            **{f"{penalty}_penalty": 1.1, f"{penalty}_context_size": 0},
        )
    )
    tokens = [token for token, _ in generated]
    # Token 2 wins without the prompt penalty; token 3 wins with it.
    assert tokens[0] == 3
    assert len(seen) == len(tokens) + 1  # Includes the pending decode step.
    for i, history in enumerate(seen):
        assert history == prompt[0].tolist() + tokens[:i]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("prefill_step_size", [1, 2, 4, 2048])
def test_nemotron_visual_prefix_chunked_generation(
    batch, prefill_step_size, mock_processor, monkeypatch
):
    from mlx_vlm.models.nemotron_parse_v3_5 import (
        Model,
        ModelConfig,
        TextConfig,
        VisionConfig,
    )

    mx.random.seed(7)
    model = Model(
        ModelConfig(
            vision_config=VisionConfig(
                hidden_size=32, num_heads=4, mlp_ratio=2, num_layers=1, neck_dim=32
            ),
            text_config=TextConfig(
                d_model=32,
                decoder_attention_heads=4,
                self_attention_kv_heads=2,
                decoder_ffn_dim=64,
                decoder_layers=2,
                vocab_size=48,
            ),
        )
    )
    prompt = mx.array([[2, 0, 7, 8, 9, 10]])
    pixels = mx.zeros((16, 768))
    media = {
        "image_sizes": mx.array([[32, 128]]),
        "content_sizes": mx.array([[32, 128]]),
    }
    embeds = model.get_input_embeddings(prompt, pixels, **media).inputs_embeds
    prefill_lengths, prefill_logits = [], []
    original_call = type(model.language_model).__call__

    def record_forward(self, *args, **kwargs):
        output = original_call(self, *args, **kwargs)
        if kwargs.get("inputs_embeds") is not None:
            prefill_lengths.append(kwargs["inputs_embeds"].shape[1])
            prefill_logits.append(output.logits[:, -1, :])
        return output

    monkeypatch.setattr(type(model.language_model), "__call__", record_forward)

    def run(step):
        prefill_lengths.clear()
        prefill_logits.clear()
        seen = []

        def record_history(tokens, logits):
            seen.append(tokens.tolist())
            return logits

        if batch:
            processors = sampling.make_logits_processors(
                repetition_penalty=1.1, repetition_context_size=0
            ) + [record_history]
            with contextlib.closing(
                BatchGenerator(
                    model.language_model,
                    mock_processor,
                    max_tokens=4,
                    stop_tokens={100},
                    prefill_step_size=step,
                )
            ) as generator:
                generator.insert(
                    prompt,
                    prompt_kwargs=[{"inputs_embeds": embeds}],
                    logits_processors=[processors],
                )
                tokens = []
                while generator.has_work:
                    _, responses = generator.next()
                    tokens.extend(response.token for response in responses)
        else:
            tokens = [
                token
                for token, _ in generate_module.generate_step(
                    prompt,
                    model,
                    pixels,
                    None,
                    **media,
                    max_tokens=4,
                    temperature=0,
                    prefill_step_size=step,
                    repetition_penalty=1.1,
                    repetition_context_size=0,
                    logits_processors=[record_history],
                )
            ]
        assert len(tokens) == 4
        for i, history in enumerate(seen):
            assert history == prompt[0].tolist() + tokens[:i]
        return tokens, np.asarray(prefill_logits[-1])

    expected_tokens, expected_logits = run(None)
    actual_tokens, actual_logits = run(prefill_step_size)
    assert len(prefill_lengths) > 1
    assert max(prefill_lengths) <= prefill_step_size
    assert sum(prefill_lengths) == embeds.shape[1]
    assert actual_tokens == expected_tokens
    np.testing.assert_allclose(actual_logits, expected_logits, atol=1e-5, rtol=1e-5)


def test_generate_step_schedules_final_prefill_async():
    model = MagicMock()
    # Fork: generate_step resolves checkpoint sampling defaults from
    # model.config (#2545); a bare MagicMock config would supply mocks.
    model.config = None
    model.language_model.return_value = MagicMock(
        logits=mx.zeros((1, 1, 4)),
        cross_attention_states=None,
        encoder_outputs=None,
    )

    embedding_output = MagicMock()
    embedding_output.inputs_embeds = mx.zeros((1, 1, 4))
    embedding_output.to_dict.return_value = {}
    model.get_input_embeddings.return_value = embedding_output

    events = []
    original_async_eval = mx.async_eval
    original_eval = mx.eval

    def record_async_eval(*args):
        events.append("async")
        return original_async_eval(*args)

    def record_eval(*args):
        events.append("sync")
        return original_eval(*args)

    with (
        patch.object(generate_module.cache, "make_prompt_cache", return_value=[]),
        patch.object(generate_module, "make_logits_processors", return_value=[]),
        patch.object(
            generate_module, "make_sampler", return_value=lambda _: mx.array([0])
        ),
        patch.object(generate_module.mx, "async_eval", side_effect=record_async_eval),
        patch.object(generate_module.mx, "eval", side_effect=record_eval),
    ):
        gen = generate_module.generate_step(
            input_ids=mx.array([[1]], dtype=mx.int32),
            model=model,
            pixel_values=None,
            mask=None,
            max_tokens=1,
        )
        next(gen)

    assert events[0] == "async"


def test_generate_step_preserves_explicit_prompt_position_metadata():
    model = MagicMock()
    # Fork: generate_step resolves checkpoint sampling defaults from
    # model.config (#2545); a bare MagicMock config would supply mocks.
    model.config = None
    model.language_model.supports_logits_to_keep = False
    model.language_model.return_value = MagicMock(
        logits=mx.zeros((1, 1, 4)),
        cross_attention_states=None,
        encoder_outputs=None,
    )

    full_position_ids = mx.array([[10, 11]], dtype=mx.int32)
    full_rope_deltas = mx.array([[7]], dtype=mx.int32)
    embedding_output = MagicMock()
    embedding_output.inputs_embeds = mx.zeros((1, 2, 4))
    embedding_output.to_dict.return_value = {
        "position_ids": mx.array([[0, 1]], dtype=mx.int32),
        "rope_deltas": mx.array([[0]], dtype=mx.int32),
    }
    model.get_input_embeddings.return_value = embedding_output

    with (
        patch.object(generate_module, "make_logits_processors", return_value=[]),
        patch.object(
            generate_module, "make_sampler", return_value=lambda _: mx.array([0])
        ),
    ):
        gen = generate_module.generate_step(
            input_ids=mx.array([[1, 2]], dtype=mx.int32),
            model=model,
            pixel_values=None,
            mask=None,
            prompt_cache=[],
            max_tokens=1,
            position_ids=full_position_ids,
            rope_deltas=full_rope_deltas,
        )
        next(gen)

    # The generator prepares the following decode step before yielding the
    # current token, so inspect the first (prompt/suffix) forward call.
    call_kwargs = model.language_model.call_args_list[0].kwargs
    assert bool(mx.array_equal(call_kwargs["position_ids"], full_position_ids))
    assert bool(mx.array_equal(call_kwargs["rope_deltas"], full_rope_deltas))


@pytest.mark.parametrize(("verbose", "disabled"), [(False, True), (True, False)])
def test_generate_step_prefill_tqdm_respects_verbose(verbose, disabled):
    pbar = MagicMock()

    model = MagicMock()
    # Fork: generate_step resolves checkpoint sampling defaults from
    # model.config (#2545); a bare MagicMock config would supply mocks.
    model.config = None
    model.language_model.return_value = MagicMock(
        logits=mx.zeros((1, 1, 4)),
        cross_attention_states=None,
        encoder_outputs=None,
    )
    model.no_chunked_prefill = False

    embedding_output = MagicMock()
    embedding_output.inputs_embeds = mx.zeros((1, 5, 4))
    embedding_output.to_dict.return_value = {}
    model.get_input_embeddings.return_value = embedding_output

    with (
        patch.object(generate_module.cache, "make_prompt_cache", return_value=[]),
        patch.object(generate_module, "make_logits_processors", return_value=[]),
        patch.object(
            generate_module, "make_sampler", return_value=lambda _: mx.array([0])
        ),
        patch.object(ar_module, "tqdm") as mock_tqdm,
    ):
        mock_tqdm.return_value.__enter__.return_value = pbar

        gen = generate_module.generate_step(
            input_ids=mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32),
            model=model,
            pixel_values=None,
            mask=None,
            max_tokens=1,
            prefill_step_size=2,
            verbose=verbose,
        )

        next(gen)

    mock_tqdm.assert_called_once()
    assert mock_tqdm.call_args.kwargs["disable"] is disabled
    assert pbar.update.call_count > 0


def test_generate_step_chunks_prefill_when_model_policy_allows_speculation():
    model = MagicMock()
    # Fork: generate_step resolves checkpoint sampling defaults from
    # model.config (#2545); a bare MagicMock config would supply mocks.
    model.config = None
    model.no_chunked_prefill = False
    model.chunked_prefill_policy.return_value = True

    output = SimpleNamespace(
        logits=mx.zeros((1, 1, 4)),
        hidden_states=[mx.zeros((1, 1, 4))],
        shared_kv_states={},
        cross_attention_states=None,
        encoder_outputs=None,
    )
    model.language_model.return_value = output

    embedding_output = MagicMock()
    embedding_output.inputs_embeds = mx.zeros((1, 5, 4))
    embedding_output.to_dict.return_value = {}
    model.get_input_embeddings.return_value = embedding_output

    draft_model = SimpleNamespace(
        config=SimpleNamespace(target_layer_ids=[]),
    )

    with (
        patch("mlx_vlm.speculative.drafters.validate_drafter_compatibility"),
        patch.object(generate_module.cache, "make_prompt_cache", return_value=[]),
        patch.object(generate_module, "make_logits_processors", return_value=[]),
        patch.object(
            generate_module, "make_sampler", return_value=lambda _: mx.array([0])
        ),
        patch.object(ar_module, "run_speculative_rounds", return_value=iter(())),
    ):
        gen = generate_module.generate_step(
            input_ids=mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32),
            model=model,
            pixel_values=None,
            mask=None,
            max_tokens=1,
            prefill_step_size=2,
            draft_model=draft_model,
            draft_kind="mtp",
        )
        list(gen)

    assert model.language_model.call_args_list[0].kwargs["n_to_process"] == 2
    assert model.language_model.call_args_list[1].kwargs["n_to_process"] == 2
    model.chunked_prefill_policy.assert_called_once()


def test_chunked_prefill_policy_defaults_conservative_for_speculation():
    model = SimpleNamespace(no_chunked_prefill=False)

    assert ar_module._chunked_prefill_enabled(model)
    assert not ar_module._chunked_prefill_enabled(
        model,
        draft_model=SimpleNamespace(config=SimpleNamespace(target_layer_ids=[])),
        draft_kind="mtp",
        prefill_kwargs={"return_hidden": True, "return_shared_kv": True},
    )


def test_stream_generate_forwards_verbose_to_generate_step():
    captured = {}

    class FakeStoppingCriteria:
        def __call__(self, token):
            return False

    class FakeDetokenizer:
        def reset(self):
            self.segments = []

        def add_token(self, token, skip_special_token_ids=None):
            self.segments.append(str(token))

        @property
        def last_segment(self):
            return self.segments.pop(0) if self.segments else ""

        def finalize(self):
            pass

    def fake_generate_step(*args, **kwargs):
        captured["verbose"] = kwargs.get("verbose")
        yield 7, mx.zeros((4,))

    tokenizer = SimpleNamespace(stopping_criteria=FakeStoppingCriteria())
    processor = SimpleNamespace(tokenizer=tokenizer, detokenizer=FakeDetokenizer())
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="test", eos_token_id=[]),
        language_model=SimpleNamespace(),
    )

    with patch.object(dispatch_module, "generate_step", side_effect=fake_generate_step):
        list(
            dispatch_module.stream_generate(
                model=model,
                processor=processor,
                prompt="",
                input_ids=mx.array([[1]], dtype=mx.int32),
                pixel_values=None,
                mask=None,
                prompt_cache=[],
                max_tokens=1,
                verbose=True,
            )
        )

    assert captured["verbose"] is True


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"enable_thinking": None},
        {"enable_thinking": True},
        {"enable_thinking": False},
    ],
)
@pytest.mark.parametrize("prompt_ids", [[1, 99], [99, 50, 100, 1], [1, 2]])
@pytest.mark.parametrize("delimiters", ["default", "custom", "decode-omits-tags"])
def test_stream_generate_budget_follows_default_thinking(
    override, prompt_ids, delimiters
):
    tokenizer = FakeTokenizer()
    options = {}
    if delimiters == "custom":
        tokenizer.TOKEN_MAP = {"<reasoning>": 99, "</reasoning>": 100, "\n": 10}
        options.update(
            thinking_start_token="<reasoning>", thinking_end_token="</reasoning>"
        )
    elif delimiters == "decode-omits-tags":
        tokenizer.decode = lambda ids: "prompt"
    model = SimpleNamespace(config=MockConfig(), language_model=SimpleNamespace())
    with (
        patch.object(
            dispatch_module, "wired_limit", return_value=contextlib.nullcontext()
        ),
        patch.object(dispatch_module, "make_streaming_detokenizer"),
        patch.object(
            dispatch_module, "generate_step", return_value=iter(())
        ) as generate,
    ):
        list(
            dispatch_module.stream_generate(
                model,
                tokenizer,
                prompt="",
                input_ids=mx.array([prompt_ids]),
                pixel_values=None,
                mask=None,
                prompt_cache=[],
                thinking_budget=1,
                **options,
                **override,
            )
        )

    criteria = generate.call_args.kwargs["thinking_budget_criteria"]
    enabled = override.get("enable_thinking") is not False
    assert criteria.in_thinking is (enabled and prompt_ids[-1] == 99)
    if prompt_ids[-1] != 99:
        # Ordinary answer tokens and closed blocks must not consume the budget.
        assert criteria(50) is None
        assert criteria.thinking_token_count == 0
        criteria(99)  # The model can open a thinking block itself.
    assert criteria(50) is None
    assert criteria(51) == (10 if enabled else None)
    assert criteria(52) == (100 if enabled else None)


@pytest.mark.parametrize("reused_prefix", [0, 1, 2])
def test_stream_generate_stores_checkpoint_only_before_decode(reused_prefix):
    class FakeStoppingCriteria:
        def __call__(self, token):
            return False

    class FakeDetokenizer:
        last_segment = ""

        def reset(self):
            pass

        def add_token(self, token, skip_special_token_ids=None):
            pass

        def finalize(self):
            pass

    coordinator = MagicMock()
    coordinator.enabled = True
    coordinator.is_checkpoint = True
    coordinator.lookup.return_value = (
        {"prefix_len": reused_prefix, "warm_cache": []} if reused_prefix else None
    )
    coordinator.materialize_single.return_value = []
    coordinator.checkpoint_lengths.return_value = [2, 3]

    def fake_generate_step(*args, **kwargs):
        coordinator.prepare_prefill.assert_called_once_with(4)
        assert args[0].shape[1] == 4 - reused_prefix
        for n in kwargs["prompt_cache_checkpoint_lengths"]:
            kwargs["prompt_cache_checkpoint"](n, kwargs["prompt_cache"])
        yield 7, mx.zeros((4,))

    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(stopping_criteria=FakeStoppingCriteria()),
        detokenizer=FakeDetokenizer(),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="test", eos_token_id=[]),
        language_model=SimpleNamespace(),
    )
    prompt_cache = []

    with (
        patch.object(dispatch_module._apc, "APCCoordinator", return_value=coordinator),
        patch.object(dispatch_module._apc, "semantic_extra_hash", return_value=0),
        patch.object(
            dispatch_module, "wired_limit", return_value=contextlib.nullcontext()
        ),
        patch.object(dispatch_module, "generate_step", side_effect=fake_generate_step),
    ):
        list(
            dispatch_module.stream_generate(
                model=model,
                processor=processor,
                prompt="",
                input_ids=mx.array([[1, 2, 3, 4]], dtype=mx.int32),
                pixel_values=None,
                mask=None,
                prompt_cache=prompt_cache,
                apc_manager=MagicMock(),
                max_tokens=1,
            )
        )

    calls = coordinator.store_checkpoint.call_args_list
    assert [call.args[0] for call in calls] == [
        [1, 2, 3, 4][:n] for n in [2, 3] if n > reused_prefix
    ]
    assert all(call.args[1] == prompt_cache for call in calls)
    assert all(call.kwargs == {"extra_hash": 0} for call in calls)


def test_stream_generate_counts_route_resolution_in_prompt_time(monkeypatch):
    now = 1.0

    def resolve(ids, pixels, mask, kwargs):
        nonlocal now
        now += 2.0
        return ids, mask

    def decode(*args, **kwargs):
        nonlocal now
        now += 1.0
        yield 7, mx.zeros((4,))

    def stop(token):
        nonlocal now
        now += 1.0
        return True

    model = SimpleNamespace(config=MockConfig(), resolve_generation_inputs=resolve)
    processor = SimpleNamespace(stopping_criteria=stop)
    monkeypatch.setattr(
        dispatch_module, "time", SimpleNamespace(perf_counter=lambda: now)
    )
    monkeypatch.setattr(
        dispatch_module, "wired_limit", lambda *args: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dispatch_module,
        "make_streaming_detokenizer",
        lambda _: MagicMock(last_segment=""),
    )
    monkeypatch.setattr(dispatch_module, "generate_step", decode)
    result = list(
        dispatch_module.stream_generate(
            model,
            processor,
            "",
            input_ids=mx.array([[1, 2, 3]]),
            pixel_values=mx.zeros((1,)),
            prompt_cache=[],
        )
    )[-1]
    assert result.prompt_tps == pytest.approx(1.0)


@pytest.mark.parametrize(
    "geometry",
    ["image_grid_thw", "image_grid_hw", "image_permutations", "image_position_ids"],
)
def test_stream_generate_cache_preserves_image_metadata(geometry, monkeypatch):
    from mlx_vlm.vision_cache import VisionFeatureCache

    vision_cache = VisionFeatureCache()
    encode = MagicMock(side_effect=lambda pixels, **kwargs: [kwargs[geometry]])
    model = SimpleNamespace(config=MockConfig(), encode_images=encode)
    processor = SimpleNamespace(stopping_criteria=lambda token: False)
    monkeypatch.setattr(
        dispatch_module, "wired_limit", lambda *args: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dispatch_module,
        "make_streaming_detokenizer",
        lambda _: MagicMock(last_segment=""),
    )

    def decode(*args, **kwargs):
        assert mx.array_equal(kwargs["cached_image_features"][0], kwargs[geometry])
        yield 7, mx.zeros((4,))

    monkeypatch.setattr(dispatch_module, "generate_step", decode)
    for layout in (0, 1, 0):
        list(
            dispatch_module.stream_generate(
                model,
                processor,
                prompt="",
                image="same.png",
                input_ids=mx.array([[1, 2]]),
                pixel_values=mx.zeros((16, 3)),
                mask=None,
                prompt_cache=[],
                vision_cache=vision_cache,
                max_tokens=1,
                **{geometry: mx.array([layout])},
            )
        )
    assert encode.call_count == len(vision_cache) == 2


def test_stream_generate_excludes_prepared_sequence_tensors_from_apc_hash():
    captured = {}
    tokenizer = SimpleNamespace(stopping_criteria=SimpleNamespace())
    processor = SimpleNamespace(tokenizer=tokenizer)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="test"),
        language_model=SimpleNamespace(layers=[object()]),
    )
    prepared_mask = mx.ones((1, 4), dtype=mx.int32)

    def capture_hash(**kwargs):
        captured.update(kwargs)
        return 0

    with (
        patch.object(
            dispatch_module,
            "prepare_inputs",
            return_value={
                "input_ids": mx.array([[1, 2, 3, 4]], dtype=mx.int32),
                "attention_mask": prepared_mask,
            },
        ),
        patch.object(dispatch_module._apc, "model_apc_mode", return_value="block"),
        patch.object(
            dispatch_module._apc, "semantic_extra_hash", side_effect=capture_hash
        ),
        patch.object(dispatch_module._apc, "apc_lookup_plan", return_value=None),
        patch.object(
            dispatch_module.cache,
            "make_prompt_cache",
            return_value=[dispatch_module.cache.KVCache()],
        ),
        patch.object(
            dispatch_module, "wired_limit", return_value=contextlib.nullcontext()
        ),
        patch.object(dispatch_module, "make_streaming_detokenizer"),
        patch.object(dispatch_module, "generate_step", return_value=iter(())),
    ):
        list(
            dispatch_module.stream_generate(
                model=model,
                processor=processor,
                prompt="hello",
                apc_manager=MagicMock(),
                max_tokens=0,
            )
        )

    assert captured["media"]["embeddings"] is None
    assert captured["media"]["masks"] is None


def test_stream_generate_hashes_explicit_sequence_tensors_for_apc_safety():
    captured = {}
    tokenizer = SimpleNamespace(stopping_criteria=SimpleNamespace())
    processor = SimpleNamespace(tokenizer=tokenizer)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="test"),
        language_model=SimpleNamespace(layers=[object()]),
    )
    custom_embeds = mx.ones((1, 4, 3))
    custom_mask = mx.array([[1, 1, 0, 0]], dtype=mx.int32)

    def capture_hash(**kwargs):
        captured.update(kwargs)
        return 0

    with (
        patch.object(dispatch_module._apc, "model_apc_mode", return_value="block"),
        patch.object(
            dispatch_module._apc, "semantic_extra_hash", side_effect=capture_hash
        ),
        patch.object(dispatch_module._apc, "apc_lookup_plan", return_value=None),
        patch.object(
            dispatch_module.cache,
            "make_prompt_cache",
            return_value=[dispatch_module.cache.KVCache()],
        ),
        patch.object(
            dispatch_module, "wired_limit", return_value=contextlib.nullcontext()
        ),
        patch.object(dispatch_module, "make_streaming_detokenizer"),
        patch.object(dispatch_module, "generate_step", return_value=iter(())),
    ):
        list(
            dispatch_module.stream_generate(
                model=model,
                processor=processor,
                prompt="",
                input_ids=mx.array([[1, 2, 3, 4]], dtype=mx.int32),
                inputs_embeds=custom_embeds,
                mask=custom_mask,
                apc_manager=MagicMock(),
                max_tokens=0,
            )
        )

    assert captured["media"]["embeddings"] is custom_embeds
    assert captured["media"]["masks"] is custom_mask


def test_public_generation_annotations_match_runtime_results():
    hints = typing.get_type_hints(dispatch_module.stream_generate)

    assert hints["return"] == typing.Generator[GenerationResult, None, None]
    assert type(None) in typing.get_args(hints["image"])
    assert type(None) in typing.get_args(hints["audio"])
    assert type(None) in typing.get_args(hints["video"])


def test_batch_generate_optional_input_annotations_match_defaults():
    hints = typing.get_type_hints(ar_module.batch_generate)

    assert type(None) in typing.get_args(hints["images"])
    assert type(None) in typing.get_args(hints["audios"])
    assert type(None) in typing.get_args(hints["prompts"])
    assert hints["return"] is BatchResponse


def test_normalize_resize_shape_expands_single_value():
    assert normalize_resize_shape([224]) == (224, 224)


def test_normalize_resize_shape_accepts_two_values():
    assert normalize_resize_shape((224, 448)) == (224, 448)


@pytest.mark.parametrize("value", [224, "22", [1.5], [True], [1, 2, 3]])
def test_normalize_resize_shape_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="resize_shape must contain 1 or 2 integers"):
        normalize_resize_shape(value)


def test_generate_cli_smoke(capsys):
    args = Namespace(
        model="demo",
        output_modality="text",
        output=None,
        size="512x512",
        steps=4,
        seed=None,
        guidance=1.0,
        adapter_path=None,
        image=["image.png"],
        audio=None,
        video=None,
        fps=2.0,
        resize_shape=[224],
        prompt=["Describe this image."],
        system=None,
        max_tokens=12,
        temperature=0.7,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=None,
        repetition_context_size=20,
        presence_penalty=None,
        presence_context_size=20,
        frequency_penalty=None,
        frequency_context_size=20,
        chat=False,
        verbose=False,
        eos_tokens=None,
        max_kv_size=None,
        kv_bits=None,
        kv_group_size=64,
        quantized_kv_start=512,
        skip_special_tokens=False,
        force_download=False,
        revision="main",
        trust_remote_code=False,
        quantize_activations=False,
        expert_cache_gb=None,
        processor_kwargs={},
        prefill_step_size=128,
        enable_thinking=True,
        thinking_mode=None,
        reasoning_effort=None,
        thinking_budget=None,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
        draft_model=None,
        draft_kind="dflash",
        draft_block_size=None,
    )
    model = SimpleNamespace(config=SimpleNamespace(model_type="demo"))
    processor = SimpleNamespace()

    with (
        patch.object(dispatch_module, "parse_arguments", return_value=args),
        patch.object(dispatch_module, "load", return_value=(model, processor)),
        patch.object(
            dispatch_module, "apply_chat_template", return_value="prompt"
        ) as mock_apply_chat_template,
        patch.object(
            dispatch_module,
            "generate",
            return_value=SimpleNamespace(text="done"),
        ) as mock_generate,
    ):
        dispatch_module.main()

    assert mock_apply_chat_template.call_args.kwargs["enable_thinking"] is True
    assert "thinking_mode" not in mock_apply_chat_template.call_args.kwargs
    assert mock_generate.call_args.kwargs["enable_thinking"] is True
    assert "thinking_mode" not in mock_generate.call_args.kwargs
    assert mock_generate.call_args.kwargs["max_tokens"] == 12
    assert mock_generate.call_args.kwargs["temperature"] == pytest.approx(0.7)
    assert mock_generate.call_args.kwargs["prefill_step_size"] == 128
    assert capsys.readouterr().out.strip() == "done"


def test_generate_cli_forwards_video_to_template_and_generate(capsys):
    args = Namespace(
        model="demo",
        output_modality="text",
        output=None,
        size="512x512",
        steps=4,
        seed=None,
        guidance=1.0,
        adapter_path=None,
        image=None,
        audio=None,
        video=["clip.mp4"],
        fps=1.0,
        resize_shape=None,
        prompt=["Describe this video."],
        system=None,
        max_tokens=8,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=None,
        repetition_context_size=20,
        presence_penalty=None,
        presence_context_size=20,
        frequency_penalty=None,
        frequency_context_size=20,
        chat=False,
        verbose=False,
        eos_tokens=None,
        max_kv_size=None,
        kv_bits=None,
        kv_group_size=64,
        kv_quant_scheme="uniform",
        quantized_kv_start=512,
        skip_special_tokens=False,
        force_download=False,
        revision=None,
        trust_remote_code=False,
        quantize_activations=False,
        expert_cache_gb=None,
        processor_kwargs={},
        gen_kwargs={},
        prefill_step_size=None,
        enable_thinking=False,
        thinking_mode=None,
        reasoning_effort=None,
        thinking_budget=None,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
        draft_model=None,
        draft_kind=None,
        draft_block_size=None,
    )
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4"))
    # A processor with native video support (a declared ``videos`` kwarg plus a
    # video_processor component) forwards --video untouched; anything less
    # diverts into the frames fallback.
    processor = SimpleNamespace(
        video_processor=SimpleNamespace(),
        process=lambda text=None, images=None, videos=None, **kwargs: None,
    )

    with (
        patch.object(dispatch_module, "parse_arguments", return_value=args),
        patch.object(dispatch_module, "load", return_value=(model, processor)),
        patch.object(
            dispatch_module, "apply_chat_template", return_value="prompt"
        ) as mock_apply_chat_template,
        patch.object(
            dispatch_module,
            "generate",
            return_value=SimpleNamespace(text="done"),
        ) as mock_generate,
    ):
        dispatch_module.main()

    assert mock_apply_chat_template.call_args.kwargs["video"] == ["clip.mp4"]
    assert mock_apply_chat_template.call_args.kwargs["fps"] == pytest.approx(1.0)
    assert mock_generate.call_args.kwargs["video"] == ["clip.mp4"]
    assert mock_generate.call_args.kwargs["fps"] == pytest.approx(1.0)
    assert capsys.readouterr().out.strip() == "done"


def test_resolve_video_inputs_keeps_native_video_unchanged():
    video_module = __import__("mlx_vlm.generate.video", fromlist=[""])
    images = [object()]
    videos = ["first.mp4", "second.mp4"]
    processor = SimpleNamespace(
        video_processor=SimpleNamespace(),
        process=lambda text=None, images=None, videos=None, **kwargs: None,
    )

    with patch.object(video_module, "sample_video_frames") as mock_sample:
        resolution = video_module.resolve_video_inputs(
            processor,
            videos,
            images=images,
        )

    assert resolution.images == images
    assert resolution.videos == videos
    assert resolution.used_fallback is False
    mock_sample.assert_not_called()


def test_resolve_video_inputs_uses_one_global_frame_budget():
    video_module = __import__("mlx_vlm.generate.video", fromlist=[""])
    still = object()
    images = [still]
    videos = ["first.mp4", "second.mp4"]
    frames = [object() for _ in range(10)]

    with patch.object(
        video_module,
        "sample_video_frames",
        return_value=(frames, 1.5),
    ) as mock_sample:
        resolution = video_module.resolve_video_inputs(
            SimpleNamespace(),
            videos,
            images=images,
            fps=1.5,
            max_frames=4,
        )

    assert resolution.images == [still, frames[0], frames[3], frames[6], frames[9]]
    assert resolution.videos == []
    assert resolution.used_fallback is True
    assert resolution.sampled_count == 10
    assert resolution.selected_count == 4
    assert resolution.frame_fps == pytest.approx(1.5)
    assert images == [still]
    assert videos == ["first.mp4", "second.mp4"]
    mock_sample.assert_called_once_with(videos, 1.5, None)


def test_resolve_video_inputs_does_not_partially_mutate_on_decode_failure():
    video_module = __import__("mlx_vlm.generate.video", fromlist=[""])
    images = [object()]
    videos = ["good.mp4", "bad.mp4"]

    with (
        patch.object(
            video_module,
            "sample_video_frames",
            side_effect=RuntimeError("decode failed"),
        ),
        pytest.raises(RuntimeError, match="decode failed"),
    ):
        video_module.resolve_video_inputs(
            SimpleNamespace(),
            videos,
            images=images,
        )

    assert len(images) == 1
    assert videos == ["good.mp4", "bad.mp4"]


def test_generate_cli_video_frames_fallback_without_video_processor(capsys):
    video_module = __import__("mlx_vlm.generate.video", fromlist=[""])

    args = Namespace(
        model="demo",
        output_modality="text",
        output=None,
        size="512x512",
        steps=4,
        seed=None,
        guidance=1.0,
        adapter_path=None,
        image=None,
        audio=None,
        video=["clip.mp4"],
        fps=1.0,
        resize_shape=None,
        prompt=["Describe this video."],
        system=None,
        max_tokens=8,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=None,
        repetition_context_size=20,
        presence_penalty=None,
        presence_context_size=20,
        frequency_penalty=None,
        frequency_context_size=20,
        chat=False,
        verbose=False,
        eos_tokens=None,
        max_kv_size=None,
        kv_bits=None,
        kv_group_size=64,
        kv_quant_scheme="uniform",
        quantized_kv_start=512,
        skip_special_tokens=False,
        force_download=False,
        revision=None,
        trust_remote_code=False,
        quantize_activations=False,
        expert_cache_gb=None,
        processor_kwargs={},
        gen_kwargs={},
        prefill_step_size=None,
        enable_thinking=False,
        thinking_mode=None,
        reasoning_effort=None,
        thinking_budget=None,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
        draft_model=None,
        draft_kind=None,
        draft_block_size=None,
        video_max_frames=4,
    )
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma4"))
    processor = SimpleNamespace()
    frames = [object() for _ in range(6)]

    with (
        patch.object(dispatch_module, "parse_arguments", return_value=args),
        patch.object(dispatch_module, "load", return_value=(model, processor)),
        patch.object(video_module, "sample_video_frames", return_value=(frames, 2.0)),
        patch.object(
            dispatch_module, "apply_chat_template", return_value="prompt"
        ) as mock_apply_chat_template,
        patch.object(
            dispatch_module,
            "generate",
            return_value=SimpleNamespace(text="done"),
        ) as mock_generate,
    ):
        dispatch_module.main()

    # 6 sampled frames capped to 4, sent as ordered images; --video is spent.
    assert mock_apply_chat_template.call_args.kwargs["num_images"] == 4
    assert "video" not in mock_apply_chat_template.call_args.kwargs
    assert len(mock_generate.call_args.kwargs["image"]) == 4
    assert mock_generate.call_args.kwargs["video"] is None
    out = capsys.readouterr().out
    assert "no native video support" in out
    assert "4 of 6 sampled frames" in out


def test_generate_image_cli_routes_before_vlm_load():
    args = Namespace(
        model="bonsai-ternary",
        output_modality="image",
        task="generate",
        output="out.png",
        size="512x512",
        steps=4,
        seed=7,
        guidance=1.0,
    )

    with (
        patch.object(dispatch_module, "parse_arguments", return_value=args),
        patch.object(dispatch_module, "run_image_generation_cli") as mock_run_image,
        patch.object(dispatch_module, "load") as mock_load,
    ):
        dispatch_module.main()

    mock_run_image.assert_called_once_with(args)
    mock_load.assert_not_called()


def test_generate_image_cli_edit_task_loads_edit_model_and_saves_output(tmp_path):
    output_path = tmp_path / "edited.png"
    args = Namespace(
        model="black-forest-labs/FLUX.2-klein-9b-kv",
        task="edit",
        image=["reference.png"],
        prompt=["add", "sunglasses"],
        output=str(output_path),
        size="256x512",
        steps=2,
        seed=7,
        guidance=1.0,
    )
    result = SimpleNamespace(
        path=output_path,
        seed=7,
        width=256,
        height=512,
        steps=2,
        variant="flux2-klein-9b-kv",
    )
    model = SimpleNamespace()

    with (
        patch.object(image_module, "load_image_model", return_value=model),
        patch.object(image_module, "generate_image", return_value=result) as mock_edit,
    ):
        image_module.run_image_generation_cli(args)

    edit_request = mock_edit.call_args.args[1]
    assert edit_request.prompt == "add sunglasses"
    assert edit_request.image_paths == ("reference.png",)
    assert edit_request.width == 256
    assert edit_request.height == 512
    assert mock_edit.call_args.kwargs["task"] == "edit"
    assert mock_edit.call_args.kwargs["output_path"] == output_path


def test_parse_arguments_defaults_thinking_tokens(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mlx_vlm.generate"])

    args = generate_module.parse_arguments()

    assert args.thinking_start_token == "<think>"
    assert args.thinking_end_token == "</think>"
    assert args.output_modality == "text"
    assert args.task == "generate"
    assert args.size is None
    assert args.verbose is False


def test_cached_prefix_rope_failure_falls_back_to_cold(caplog):
    class BrokenRopeLanguageModel:
        def __init__(self):
            self._rope_deltas = mx.array([1])
            self._position_ids = mx.array([[0, 1, 2]])

        def get_rope_index(self, *args, **kwargs):
            raise ValueError("bad grid")

    language_model = BrokenRopeLanguageModel()
    model = SimpleNamespace(language_model=language_model)
    rope_deltas_before = language_model._rope_deltas
    position_ids_before = language_model._position_ids
    kwargs = {}

    with caplog.at_level(logging.WARNING, logger="mlx_vlm.generate"):
        ok = _prime_cached_prefix_rope_state(
            model,
            mx.array([[1, 2, 3]]),
            None,
            kwargs,
        )

    assert ok is False
    assert "position_ids" not in kwargs
    assert "rope_deltas" not in kwargs
    assert bool(mx.array_equal(language_model._rope_deltas, rope_deltas_before))
    assert bool(mx.array_equal(language_model._position_ids, position_ids_before))
    assert "falling back to cold prefill" in caplog.text


def test_cached_prefix_rope_forwards_full_prompt_metadata():
    position_ids = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
    rope_deltas = mx.array([[7]], dtype=mx.int32)

    class RopeLanguageModel:
        _position_ids = None
        _rope_deltas = None

        @staticmethod
        def get_rope_index(*args, **kwargs):
            return position_ids, rope_deltas

    language_model = RopeLanguageModel()
    kwargs = {}

    ok = _prime_cached_prefix_rope_state(
        SimpleNamespace(language_model=language_model),
        mx.array([[1, 2, 3, 4]], dtype=mx.int32),
        None,
        kwargs,
    )

    assert ok is True
    assert bool(mx.array_equal(kwargs["position_ids"], position_ids))
    assert bool(mx.array_equal(kwargs["rope_deltas"], rope_deltas))
    assert bool(mx.array_equal(language_model._position_ids, position_ids))
    assert bool(mx.array_equal(language_model._rope_deltas, rope_deltas))


def test_cached_prefix_rope_forwards_video_timing_when_supported():
    # PR #2760 regression: Qwen2.5-VL's get_rope_index scales video temporal
    # positions by second_per_grid_ts, so priming without it produced a
    # different _rope_deltas than prefill and corrupted APC prefix reuse.
    seen = {}
    position_ids = mx.array([[0, 1, 2]], dtype=mx.int32)
    rope_deltas = mx.array([[9]], dtype=mx.int32)

    class VideoRopeLanguageModel:
        _position_ids = None
        _rope_deltas = None

        @staticmethod
        def get_rope_index(
            input_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
            second_per_grid_ts=None,
        ):
            seen["second_per_grid_ts"] = second_per_grid_ts
            return position_ids, rope_deltas

    seconds = mx.array([0.5, 1.0])
    kwargs = {
        "video_grid_thw": mx.array([[2, 4, 4]]),
        "second_per_grid_ts": seconds,
    }

    ok = _prime_cached_prefix_rope_state(
        SimpleNamespace(language_model=VideoRopeLanguageModel()),
        mx.array([[1, 2, 3]], dtype=mx.int32),
        None,
        kwargs,
    )

    assert ok is True
    assert seen["second_per_grid_ts"] is seconds
    assert bool(mx.array_equal(kwargs["rope_deltas"], rope_deltas))


@pytest.mark.parametrize("cache_kind", ["apc", "per_turn"])
def test_video_prefix_reuse_requires_matching_timing(
    cache_kind, mock_processor, monkeypatch
):
    from mlx_vlm.models import qwen2_5_vl
    from mlx_vlm.tests.test_models import build_config, model_case

    case = model_case("TestGetInputEmbeddings.qwen2_5_vl_input_embeddings")
    config = build_config(qwen2_5_vl, case["config"])
    config.vision_start_token_id, config.video_token_id = 27, 28
    config.vision_config.window_size = 56
    model = qwen2_5_vl.Model(config)
    pixels = mx.random.normal((8, 1176))
    if cache_kind == "apc":
        monkeypatch.setenv("APC_LAYER_MAJOR_MEMORY_MIN_TOKENS", "4")
        cache_kwargs = {
            "apc_manager": apc_module.APCManager(num_blocks=8, block_size=4)
        }
    else:
        cache_kwargs = {"prompt_cache_state": PromptCacheState()}

    def run(seconds, suffix, **kwargs):
        return list(
            dispatch_module.stream_generate(
                model,
                mock_processor,
                prompt="",
                max_tokens=1,
                input_ids=mx.array([[27, 28, 28] + [5] * 17 + [suffix]]),
                pixel_values_videos=pixels,
                video_grid_thw=mx.array([[2, 2, 2]]),
                second_per_grid_ts=seconds,
                **kwargs,
            )
        )[-1]

    assert run([1.0], 6, **cache_kwargs).cached_tokens == 0
    assert run(mx.array([1.0]), 7, **cache_kwargs).cached_tokens == 20
    changed = run(mx.array([0.75]), 8, **cache_kwargs)
    assert changed.cached_tokens == 0
    assert mx.array_equal(changed.logprobs, run([0.75], 8).logprobs)


def test_inkling_audio_prefix_reuse_with_text_only_suffix(mock_processor, monkeypatch):
    from mlx_vlm.models import inkling
    from mlx_vlm.tests.test_models import build_config, model_case

    monkeypatch.setattr(
        dispatch_module, "wired_limit", lambda *args: contextlib.nullcontext()
    )
    config = build_config(inkling, model_case("inkling")["config"])
    config.audio_token_id = 51
    model = inkling.Model(config)
    audio = {
        "audio_input_ids": mx.zeros((1, 3, config.audio_config.n_mel_bins), mx.int32),
        "audio_input_ids_mask": mx.array([[True, True, False]]),
    }

    def follow_up(keep_audio):
        state = PromptCacheState()

        def run(ids, **kwargs):
            return list(
                dispatch_module.stream_generate(
                    model,
                    mock_processor,
                    prompt="",
                    max_tokens=1,
                    temperature=0,
                    input_ids=mx.array([ids]),
                    prompt_cache_state=state,
                    **kwargs,
                )
            )[-1]

        run([1, 51, 51, 2, 3], **audio)
        prefix = state.token_ids
        result = run(prefix + [12], **(audio if keep_audio else {}))
        assert result.cached_tokens == len(prefix)
        return result.logprobs

    # The processor can still supply audio for the already cached prefix.
    assert mx.array_equal(follow_up(True), follow_up(False)).item()


def test_cached_prefix_rope_keeps_legacy_signature_working():
    seen = {}
    position_ids = mx.array([[0, 1, 2]], dtype=mx.int32)
    rope_deltas = mx.array([[0]], dtype=mx.int32)

    class LegacyRopeLanguageModel:
        _position_ids = None
        _rope_deltas = None

        @staticmethod
        def get_rope_index(
            input_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            attention_mask=None,
        ):
            seen["called"] = True
            return position_ids, rope_deltas

    kwargs = {"second_per_grid_ts": mx.array([0.5])}

    ok = _prime_cached_prefix_rope_state(
        SimpleNamespace(language_model=LegacyRopeLanguageModel()),
        mx.array([[1, 2, 3]], dtype=mx.int32),
        None,
        kwargs,
    )

    assert ok is True
    assert seen["called"] is True
    assert bool(mx.array_equal(kwargs["position_ids"], position_ids))


class TestPrefixCacheReuseTrim:
    # Fork: REVIEWED divergence (handoff §4, c503fa7b). Upstream's 9 methods here test
    # _prefix_cache_trim_amount/_cache_fully_retained; this fork gates rewind with
    # _rotating_rewind_safe + a snapshot ring, so its own 9 replacements test that
    # instead — see the docstring below and mlx-vlm #1715. Deliberately NOT converged;
    # the 9 .symbol-exclusions entries carry the same reason.
    """Prompt-cache prefix reuse must respect each cache's own retention.

    Fork counterpart of upstream's ``TestPrefixCacheReuseTrim``. Upstream gates
    reuse with ``_prefix_cache_trim_amount``/``_cache_fully_retained``; this fork
    uses ``_rotating_rewind_safe`` plus a snapshot ring instead, so the scenarios
    are the same but the entry points differ.

    Both guards previously dispatched on ``type(c).__name__``, which does not
    match subclasses. ``BufferedRotatingKVCache`` -- installed by speculative
    decoding (``speculative/mtp.py``, ``drafters/qwen3_dflash``) -- therefore
    slipped through as if it were a flat cache: the guard declared an evicted
    rewind safe, and ``_trim_cache`` then physically sliced the ring buffer while
    ``.trim()`` had already moved the offset, desyncing the ring index
    (mlx-vlm issue #1715).
    """

    @staticmethod
    def _ring(offset, *, max_size=16, start_position=None, buffer_size=4):
        c = BufferedRotatingKVCache(max_size=max_size, buffer_size=buffer_size)
        c.keys = mx.zeros((1, 2, min(offset, max_size), 4))
        c.values = mx.zeros((1, 2, min(offset, max_size), 4))
        c.offset = offset
        if start_position is not None:
            c.start_position = start_position
        return c

    @pytest.mark.parametrize(
        "incoming, reused",
        [([1, 2, 9], 0), ([1, 2, 3, 9], 3)],
        ids=["edited-prefix", "full-extension"],
    )
    def test_hybrid_with_untrimmable_state_is_not_reusable(
        self, incoming, reused, monkeypatch
    ):
        # The fork requires a snapshot for partial recurrent-state rewind.
        kv = KVCache()
        kv.keys = kv.values = mx.zeros((1, 2, 3, 4))
        kv.offset = 3
        warm_cache = [kv, ArraysCache(1)]
        state = common_module.PromptCacheState(rewind_enabled=False)
        state.update([1, 2, 3], warm_cache)
        cold_cache = []
        model = SimpleNamespace(config=MockConfig(), language_model=SimpleNamespace())
        processor = SimpleNamespace(stopping_criteria=lambda token: False)

        def decode(input_ids, *args, **kwargs):
            assert input_ids.tolist() == [incoming[reused:]]
            assert kwargs["prompt_cache"] is (warm_cache if reused else cold_cache)
            return iter(())

        monkeypatch.setattr(dispatch_module, "generate_step", decode)
        monkeypatch.setattr(
            dispatch_module, "wired_limit", lambda *args: contextlib.nullcontext()
        )
        monkeypatch.setattr(
            dispatch_module, "make_streaming_detokenizer", lambda _: MagicMock()
        )
        (result,) = list(
            dispatch_module.stream_generate(
                model,
                processor,
                "",
                input_ids=mx.array([incoming], dtype=mx.int32),
                prompt_cache=cold_cache,
                prompt_cache_state=state,
                max_tokens=1,
            )
        )
        assert result.cached_tokens == reused

    def test_wrapped_buffered_rotating_declines_evicted_rewind(self):
        # from_cache() sets start_position = offset - keep; tokens 0..19 are gone.
        c = self._ring(36, start_position=20)
        assert common_module._rotating_rewind_safe([c], 5) is False

    def test_wrapped_buffered_rotating_allows_rewind_only_with_its_window_retained(
        self,
    ):
        # M48 review (P3): the rewind POINT being retained is not enough — the
        # whole attention window behind it must be, else the replayed token
        # attends over a truncated window (measured: window 4, buffer 32,
        # tokens 0..36, rewind to 35 left [33,34] where [31..34] was needed).
        c = self._ring(36, start_position=20)
        assert common_module._rotating_rewind_safe([c], 25) is False  # needs [9, 25)
        assert common_module._rotating_rewind_safe([c], 36) is True  # needs [20, 36)

    def test_unwrapped_buffered_rotating_is_rewindable(self):
        # start_position == 0 => nothing evicted, still rollback-able even though
        # is_trimmable() is unconditionally True for this class.
        c = self._ring(100, max_size=512, start_position=0)
        assert common_module._rotating_rewind_safe([c], 40) is True

    def test_directly_built_wrapped_buffered_is_declined(self):
        # Built directly rather than via from_cache: start_position stays 0 while
        # the ring wraps, so the ring-wrap arithmetic must also be subclass-aware.
        c = self._ring(36)
        assert c.start_position == 0
        assert common_module._rotating_rewind_safe([c], 5) is False

    def test_nested_and_container_caches_are_walked(self):
        unsafe = self._ring(36, start_position=20)
        assert common_module._rotating_rewind_safe([[unsafe]], 5) is False
        assert (
            common_module._rotating_rewind_safe([SimpleNamespace(caches=[unsafe])], 5)
            is False
        )

    def test_trim_does_not_physically_slice_buffered_ring(self):
        c = self._ring(36, start_position=20)
        before = c.keys.shape
        common_module._trim_cache(c, 5)
        assert c.keys.shape == before, "ring buffer must not be sliced"

    def test_trim_matches_parent_class_behaviour(self):
        parent = RotatingKVCache(max_size=16)
        parent.keys = mx.zeros((1, 2, 16, 4))
        parent.values = mx.zeros((1, 2, 16, 4))
        parent.offset = 36
        child = self._ring(36, start_position=20)
        common_module._trim_cache(parent, 5)
        common_module._trim_cache(child, 5)
        assert child.keys.shape == parent.keys.shape

    def test_flat_cache_is_still_physically_sliced(self):
        # Guard against over-broadening the skip-list: flat caches must still be
        # sliced, or ghost tokens desync RoPE on the next forward pass.
        c = KVCache()
        c.keys = mx.zeros((1, 2, 20, 4))
        c.values = mx.zeros((1, 2, 20, 4))
        c.offset = 20
        common_module._trim_cache(c, 8)
        assert c.keys.shape[2] == 8
        assert int(c.offset) == 8


def test_batch_apc_extra_hash_uses_precomputed_image_hash():
    batch_generator = SimpleNamespace(apc_manager=object())

    got = BatchGenerator._apc_extra_hash(
        batch_generator,
        {"_apc_image_hash": 123, "_apc_tenant": "tenant-a"},
    )

    assert got == apc_module.tenant_scoped_hash("tenant-a", 123)


def test_batch_apc_extra_hash_returns_precomputed_semantic_hash():
    batch_generator = SimpleNamespace(apc_manager=object())
    semantic_hash = 7088136067003016882

    short_hash = BatchGenerator._apc_extra_hash(
        batch_generator,
        {
            "_apc_semantic_hash": semantic_hash,
            "inputs_embeds": mx.ones((1, 8, 4)),
            "attention_mask": mx.ones((1, 8), dtype=mx.int32),
        },
    )
    extended_hash = BatchGenerator._apc_extra_hash(
        batch_generator,
        {
            "_apc_semantic_hash": semantic_hash,
            "inputs_embeds": mx.ones((1, 12, 4)),
            "attention_mask": mx.ones((1, 12), dtype=mx.int32),
        },
    )

    assert short_hash == semantic_hash
    assert extended_hash == semantic_hash


def test_batch_apc_extra_hash_still_tracks_non_text_media():
    batch_generator = SimpleNamespace(apc_manager=object())
    base = {
        "_apc_image_hash": 123,
        "_apc_tenant": "tenant-a",
        "inputs_embeds": mx.ones((1, 8, 4)),
        "attention_mask": mx.ones((1, 8), dtype=mx.int32),
    }

    first_hash = BatchGenerator._apc_extra_hash(
        batch_generator,
        {**base, "input_features": mx.zeros((1, 4, 8))},
    )
    second_hash = BatchGenerator._apc_extra_hash(
        batch_generator,
        {**base, "input_features": mx.ones((1, 4, 8))},
    )

    assert first_hash != second_hash


def test_batch_apc_extra_hash_tracks_explicit_sequence_tensors():
    batch_generator = SimpleNamespace(apc_manager=object())
    base = {
        "_apc_image_hash": 123,
        "_apc_tenant": "tenant-a",
    }

    first_hash = BatchGenerator._apc_extra_hash(
        batch_generator,
        {
            **base,
            "inputs_embeds": mx.zeros((1, 8, 4)),
            "attention_mask": mx.ones((1, 8), dtype=mx.int32),
        },
    )
    second_hash = BatchGenerator._apc_extra_hash(
        batch_generator,
        {
            **base,
            "inputs_embeds": mx.ones((1, 8, 4)),
            "attention_mask": mx.ones((1, 8), dtype=mx.int32),
        },
    )

    assert first_hash != second_hash


def test_failed_prefill_close_returns_block_leases(mock_model, mock_processor):
    manager = apc_module.APCManager(num_blocks=2, block_size=4)
    manager._memory_headroom = lambda: 1 << 40
    prefix = list(range(8))
    kv = [mx.ones((1, 1, len(prefix), 2)) for _ in mock_model.make_cache()]
    blocks = manager.store_kv_blocks(prefix, kv, kv, extra_hash=42)
    manager.release(blocks)
    engine = BatchGenerator(
        mock_model, mock_processor, apc_manager=manager, manage_wired_limit=False
    )
    (uid,) = engine.insert(
        [list(range(12))],
        prompt_kwargs=[
            {"_apc_semantic_hash": 42, "inputs_embeds": mx.ones((1, 12, 4))}
        ],
    )
    with (
        patch.object(
            ar_module.PromptProcessingBatch,
            "prompt_step",
            side_effect=RuntimeError("prefill failed"),
        ),
        pytest.raises(RuntimeError, match="prefill failed"),
    ):
        engine.prefill_step()
    assert [block.ref_cnt for block in blocks] == [1, 1]
    with patch.object(mx, "eval", side_effect=RuntimeError("removal failed")):
        with pytest.raises(RuntimeError, match="removal failed"):
            engine.remove(uid)
        engine.close()
        engine.close()
    assert [block.ref_cnt for block in blocks] == [0, 0]
    replacement = manager.store_kv_blocks(list(range(8, 16)), kv, kv)
    assert {id(block) for block in replacement} == {id(block) for block in blocks}
    manager.release(replacement)


def test_precomputed_semantic_hash_reuses_actual_growing_apc_prefix():
    # Fork: the request tuple carries a 7th per-request `seed` element (O30,
    # ab5273f8); the trailing None below is that seed.
    manager = apc_module.APCManager(num_blocks=4, block_size=4)
    manager.exact_cache_guard_tokens = 1
    semantic_hash = 7088136067003016882
    short_tokens = list(range(8))
    extended_tokens = [*short_tokens, 8, 9]
    layer_keys = [mx.ones((1, 1, len(short_tokens), 2))]
    layer_values = [mx.ones((1, 1, len(short_tokens), 2)) * 2]

    stored = manager.store_kv_blocks(
        short_tokens,
        layer_keys,
        layer_values,
        extra_hash=semantic_hash,
    )
    manager.release(stored)

    batch_generator = object.__new__(BatchGenerator)
    batch_generator.apc_manager = manager
    batch_generator.apc_mode = "block"
    batch_generator.model = SimpleNamespace(config=SimpleNamespace())
    batch_generator._wire_stack = None

    pick = batch_generator._apc_pick_for(
        (
            1,
            extended_tokens,
            1,
            {"_apc_semantic_hash": semantic_hash},
            [],
            None,
            None,
        )
    )

    assert pick is not None
    assert pick["prefix_len"] == len(short_tokens)
    assert pick["extra_hash"] == semantic_hash
    manager.release(pick["matched_blocks"])


def test_cold_batch_left_pads_sequence_aligned_prompt_kwargs():
    # Fork: the request tuple carries a 7th per-request `seed` element (O30,
    # ab5273f8); the trailing None below is that seed.
    class EmptyGenerationBatch:
        def __len__(self):
            return 0

    bg = object.__new__(BatchGenerator)
    bg._generation_batch = EmptyGenerationBatch()
    bg._prompt_batch = None
    bg._prompt_tokens_counter = 0
    bg._prompt_time_counter = 0
    bg._gen_tokens_counter = 0
    bg._steps_counter = 0
    bg.completion_batch_size = 4
    bg.prefill_batch_size = 4
    bg.prefill_step_size = 4
    bg.kv_bits = None
    bg.kv_group_size = 64
    bg.kv_quant_scheme = "affine"
    bg.apc_manager = None
    bg.apc_mode = None
    bg.model = SimpleNamespace()
    bg._wire_stack = None
    bg.compute_logprobs = False
    bg.top_logprobs_k = 0
    bg.sampler = lambda logprobs: mx.argmax(logprobs, axis=-1)
    bg.tokenizer = SimpleNamespace(stopping_criteria=object())

    lengths = [2, 4, 3, 1]
    bg._unprocessed_sequences = [
        (
            i,
            list(range(length)),
            1,
            {
                "inputs_embeds": mx.ones((1, length, 3)) * (i + 1),
                "per_layer_inputs": mx.ones((1, length, 2, 5)) * (i + 1),
                "attention_mask": mx.ones((1, length), dtype=mx.int32),
                "position_ids": mx.ones((3, 1, length), dtype=mx.int32) * (i + 1),
                "pixel_values": mx.ones((1, 3, 2, 2)) * (i + 1),
                "keep_tensor": mx.array([[i + 1]], dtype=mx.int32),
                "rope_deltas": mx.array([[i + 10]], dtype=mx.int32),
                "_apc_tenant": "tenant",
            },
            [],
            None,
            None,
        )
        for i, length in enumerate(lengths)
    ]

    captured = {}

    def fake_prompt_batch(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            uids=kwargs["uids"],
            total_prompt_tokens=sum(len(ids) for ids in kwargs["input_ids"]),
            prefill_step_size=kwargs["prefill_step_size"],
            needs_processing=lambda: True,
            prompt_step=lambda: 0,
        )

    with patch.object(generate_module, "PromptProcessingBatch", fake_prompt_batch):
        bg._prefill_step()

    prompt_kwargs = captured["prompt_kwargs"]
    assert captured["inputs_embeds"].shape == (4, 4, 3)
    assert prompt_kwargs["per_layer_inputs"].shape == (4, 4, 2, 5)
    assert prompt_kwargs["attention_mask"].shape == (4, 4)
    assert prompt_kwargs["position_ids"].shape == (3, 4, 4)
    assert prompt_kwargs["pixel_values"].shape == (4, 3, 2, 2)
    assert prompt_kwargs["keep_tensor"].shape == (4, 1)
    assert prompt_kwargs["rope_deltas"].shape == (4, 1)
    assert "_apc_tenant" not in prompt_kwargs
    assert prompt_kwargs["per_layer_inputs"][0, :, 0, 0].tolist() == [0, 0, 1, 1]
    assert prompt_kwargs["per_layer_inputs"][3, :, 0, 0].tolist() == [0, 0, 0, 4]
    assert prompt_kwargs["position_ids"][0, 0].tolist() == [0, 0, 1, 1]
    assert prompt_kwargs["position_ids"][0, 3].tolist() == [0, 0, 0, 4]


def test_cold_batch_merges_mixed_text_and_mrope_position_ids():
    inputs_embeds, prompt_kwargs = ar_module._merge_prefill_prompt_kwargs(
        [
            {
                "inputs_embeds": mx.ones((1, 2, 3)),
                "position_ids": mx.array([[4, 5]], dtype=mx.int32),
            },
            {
                "inputs_embeds": mx.ones((1, 3, 3)) * 2,
                "position_ids": mx.ones((3, 1, 3), dtype=mx.int32) * 7,
            },
        ],
        [[1, 2], [3, 4, 5]],
    )

    assert inputs_embeds.shape == (2, 3, 3)
    assert prompt_kwargs["position_ids"].shape == (3, 2, 3)
    assert prompt_kwargs["position_ids"][0, 0].tolist() == [0, 4, 5]
    assert prompt_kwargs["position_ids"][1, 0].tolist() == [0, 4, 5]
    assert prompt_kwargs["position_ids"][2, 0].tolist() == [0, 4, 5]
    assert prompt_kwargs["position_ids"][0, 1].tolist() == [7, 7, 7]


@pytest.mark.parametrize("text_first", [True, False])
def test_cold_batch_zero_fills_media_kwargs_for_text_only_rows(text_first):
    # Regression for #2448: the text row was dropped from media kwargs,
    # which moved the image row's values to row 0.
    image_row = {
        "inputs_embeds": mx.ones((1, 4, 3)) * 2,
        "mm_token_type_ids": mx.array([[0, 1, 1, 0]], dtype=mx.int32),
        "token_type_ids": mx.array([[0, 2, 2, 0]], dtype=mx.int32),
        "visual_pos_masks": mx.array([[0, 1, 1, 0]], dtype=mx.bool_),
    }
    text_row = {"inputs_embeds": mx.ones((1, 2, 3))}
    rows = [text_row, image_row] if text_first else [image_row, text_row]
    input_ids = [[1, 2], [3, 4, 5, 6]] if text_first else [[3, 4, 5, 6], [1, 2]]

    _, prompt_kwargs = ar_module._merge_prefill_prompt_kwargs(rows, input_ids)

    text_idx, image_idx = (0, 1) if text_first else (1, 0)
    assert prompt_kwargs["mm_token_type_ids"].shape == (2, 4)
    assert prompt_kwargs["mm_token_type_ids"][text_idx].tolist() == [0, 0, 0, 0]
    assert prompt_kwargs["mm_token_type_ids"][image_idx].tolist() == [0, 1, 1, 0]
    assert prompt_kwargs["token_type_ids"][text_idx].tolist() == [0, 0, 0, 0]
    assert prompt_kwargs["token_type_ids"][image_idx].tolist() == [0, 2, 2, 0]
    assert prompt_kwargs["visual_pos_masks"][text_idx].tolist() == [False] * 4
    assert prompt_kwargs["visual_pos_masks"][image_idx].tolist() == [
        False,
        True,
        True,
        False,
    ]


def test_cold_batch_zero_fills_longer_text_row_between_image_rows():
    rows = [
        {
            "inputs_embeds": mx.ones((1, 2, 2)),
            "mm_token_type_ids": mx.array([[1, 1]], dtype=mx.int32),
        },
        {"inputs_embeds": mx.ones((1, 4, 2))},
        {
            "inputs_embeds": mx.ones((1, 3, 2)),
            "mm_token_type_ids": mx.array([[0, 2, 2]], dtype=mx.int32),
        },
    ]

    _, prompt_kwargs = ar_module._merge_prefill_prompt_kwargs(
        rows, [[1, 2], [3, 4, 5, 6], [7, 8, 9]]
    )

    assert prompt_kwargs["mm_token_type_ids"].tolist() == [
        [0, 0, 1, 1],
        [0, 0, 0, 0],
        [0, 0, 2, 2],
    ]


def test_align_per_row_prompt_kwargs_rejects_mismatched_shapes():
    a = mx.zeros((1, 3), dtype=mx.int32)
    b = mx.zeros((1, 4), dtype=mx.int32)

    with pytest.raises(ValueError, match="mm_token_type_ids"):
        ar_module._align_per_row_prompt_kwargs("mm_token_type_ids", [(0, a), (2, b)], 3)


def test_prompt_processing_batch_slices_native_mrope_position_ids():
    batch = object.__new__(PromptProcessingBatch)
    position_ids = mx.arange(3 * 2 * 5, dtype=mx.int32).reshape(3, 2, 5)
    batch._prompt_kwargs = {"position_ids": position_ids}
    batch._prompt_length_aware_keys = ["position_ids"]

    step_kwargs = batch._prompt_kwargs_for_step(2)

    assert step_kwargs["position_ids"].shape == (3, 2, 2)
    assert step_kwargs["position_ids"].tolist() == position_ids[:, :, :2].tolist()


@pytest.mark.parametrize("budget,chunk_size", [(None, None), (8, 4)])
def test_mixed_apc_batch_strips_private_kwargs_before_prefill(budget, chunk_size):
    # Fork: the request tuple carries a 7th per-request `seed` element (O30,
    # ab5273f8); the trailing None below is that seed.
    bg = object.__new__(BatchGenerator)
    bg.apc_manager = object()
    bg.model = SimpleNamespace(layers=[object()])
    bg.prefill_step_size = budget
    bg.kv_bits = None
    bg.kv_group_size = 64
    bg.kv_quant_scheme = "affine"
    bg._wire_stack = None

    captured = {}

    def fake_prompt_batch(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    sequences = [
        (
            1,
            list(range(8)),
            1,
            {
                "inputs_embeds": mx.ones((1, 8, 4)),
                "keep_tensor": mx.ones((1, 1)),
                "_apc_tenant": "tenant-a",
                "_apc_image_hash": 123,
                "_apc_semantic_hash": 7,
            },
            [],
            None,
            None,
        ),
        (
            2,
            list(range(6)),
            1,
            {
                "inputs_embeds": mx.ones((1, 6, 4)),
                "keep_tensor": mx.zeros((1, 1)),
                "_apc_tenant": "tenant-b",
                "_apc_image_hash": 456,
            },
            [],
            None,
            None,
        ),
    ]
    picks = [
        {
            "matched_blocks": [],
            "prefix_len": 4,
            "extra_hash": 7,
            "full_input_ids": list(range(8)),
        },
        None,
    ]

    with (
        patch.object(BatchGenerator, "_apc_pick_for", side_effect=picks),
        patch.object(
            ar_module._apc,
            "make_warm_batch_kv_cache_multi",
            return_value=([], 4),
        ),
        patch.object(generate_module, "PromptProcessingBatch", fake_prompt_batch),
    ):
        batch = bg._build_mixed_prompt_batch(sequences)

    assert batch is not None
    assert captured["prefill_step_size"] == chunk_size
    assert "_apc_tenant" not in captured["prompt_kwargs"]
    assert "_apc_image_hash" not in captured["prompt_kwargs"]
    assert "_apc_semantic_hash" not in captured["prompt_kwargs"]
    assert captured["prompt_kwargs"]["keep_tensor"].shape == (2, 1)


def test_mixed_apc_batch_zero_fills_media_kwargs_for_text_only_rows():
    # Regression for #2448 in the mixed warm/cold APC prefill.
    bg = object.__new__(BatchGenerator)
    bg.apc_manager = object()
    bg.model = SimpleNamespace(layers=[object()])
    bg.prefill_step_size = None
    bg.kv_bits = None
    bg.kv_group_size = 64
    bg.kv_quant_scheme = "affine"
    bg._wire_stack = None

    captured = {}

    def fake_prompt_batch(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    sequences = [
        (
            1,
            list(range(8)),
            1,
            {
                "inputs_embeds": mx.ones((1, 8, 4)),
                "mm_token_type_ids": mx.array(
                    [[0, 0, 1, 1, 1, 0, 0, 0]], dtype=mx.int32
                ),
                "token_type_ids": mx.array([[0, 0, 2, 2, 2, 0, 0, 0]], dtype=mx.int32),
                "visual_pos_masks": mx.array(
                    [[0, 0, 1, 1, 1, 0, 0, 0]], dtype=mx.bool_
                ),
            },
            [],
            None,
        ),
        (
            2,
            list(range(6)),
            1,
            {"inputs_embeds": mx.ones((1, 6, 4))},
            [],
            None,
        ),
    ]
    picks = [
        {
            "matched_blocks": [],
            "prefix_len": 4,
            "extra_hash": 7,
            "full_input_ids": list(range(8)),
        },
        None,
    ]

    with (
        patch.object(BatchGenerator, "_apc_pick_for", side_effect=picks),
        patch.object(
            ar_module._apc, "make_warm_batch_kv_cache_multi", return_value=([], 4)
        ),
        patch.object(generate_module, "PromptProcessingBatch", fake_prompt_batch),
    ):
        batch = bg._build_mixed_prompt_batch(sequences)

    assert batch is not None
    prompt_kwargs = captured["prompt_kwargs"]
    # The warm row keeps positions 4 to 7, right-padded to the cold row's
    # length. The cold text row is all zeros.
    assert prompt_kwargs["mm_token_type_ids"].tolist() == [
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    assert prompt_kwargs["token_type_ids"].tolist() == [
        [2, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    assert prompt_kwargs["visual_pos_masks"].tolist() == [
        [True, False, False, False, False, False],
        [False] * 6,
    ]


def test_apc_pick_rejects_image_tokens_and_releases_blocks():
    # Fork: the request tuple carries a 7th per-request `seed` element (O30,
    # ab5273f8); the trailing None below is that seed.
    block_size = 4
    image_token_id = 99
    token_ids = [image_token_id, 1, 2, 3, 4]
    manager = apc_module.APCManager(num_blocks=4, block_size=block_size)
    layer_keys = [mx.ones((1, 1, block_size, 2))]
    layer_values = [mx.ones((1, 1, block_size, 2)) * 2]
    stored = manager.store_kv_blocks(
        token_ids[:block_size],
        layer_keys,
        layer_values,
    )
    manager.release(stored)

    bg = object.__new__(BatchGenerator)
    bg.apc_manager = manager
    bg.model = SimpleNamespace(config=SimpleNamespace(image_token_id=image_token_id))
    bg._wire_stack = None

    pick = bg._apc_pick_for((1, token_ids, 1, {}, [], None, None))

    assert pick is None
    assert all(block.ref_cnt == 0 for block in stored)


class TestBatchTurboQuantizedKVStart:
    def _cache_kinds(self, **kwargs):
        from mlx_vlm.generate.ar import _make_cache

        caches = _make_cache(
            MockModel(),
            [0],
            kv_bits=3.5,
            kv_quant_scheme="turboquant",
            **kwargs,
        )
        return [type(c).__name__ for c in caches]

    def test_defers_to_float_below_threshold(self):
        kinds = self._cache_kinds(quantized_kv_start=5000, prefill_length=16)
        assert "BatchTurboQuantKVCache" not in kinds
        assert set(kinds) == {"BatchKVCache"}

    def test_quantizes_at_or_above_threshold(self):
        kinds = self._cache_kinds(quantized_kv_start=8, prefill_length=32)
        assert "BatchTurboQuantKVCache" in kinds

    def test_immediate_when_start_zero(self):
        kinds = self._cache_kinds(quantized_kv_start=0, prefill_length=16)
        assert "BatchTurboQuantKVCache" in kinds

    def test_default_preserves_immediate_quantization(self):
        kinds = self._cache_kinds()
        assert "BatchTurboQuantKVCache" in kinds


class TestTokenizerPaddedBatchRows:
    """BatchGenerator canonicalizes masked dense rows before queueing them."""

    def _generator(self):
        gen = object.__new__(BatchGenerator)
        gen.max_tokens = 4
        gen.logits_processors = []
        gen._unprocessed_sequences = []
        gen.uid_count = 0
        gen._wire_stack = None
        return gen

    def _batch(self, rows):
        import mlx.nn as nn

        from mlx_vlm.generate.ar import PromptProcessingBatch

        class Tiny(nn.Module):
            def make_cache(self):
                from mlx_vlm.models.cache import ArraysCache, KVCache

                return [KVCache(), ArraysCache(1)]

        return PromptProcessingBatch(
            model=Tiny(),
            uids=list(range(len(rows))),
            input_ids=rows,
            max_tokens=[4] * len(rows),
            inputs_embeds=None,
            prompt_kwargs={},
        )

    def test_unpads_tokens_and_sequence_aligned_prompt_tensors(self):
        input_ids = mx.array([[0, 0, 4, 5], [6, 7, 8, 9], [10, 11, 0, 0]])
        attention_mask = mx.array([[0, 0, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0]])
        inputs_embeds = mx.arange(3 * 4 * 3).reshape(3, 4, 3)
        position_ids = mx.arange(3 * 3 * 4).reshape(3, 3, 4)
        prompt_kwargs = ar_module._split_prompt_kwargs_per_row(
            {
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "rope_deltas": mx.array([[2], [3], [4]]),
            },
            batch_size=3,
        )

        gen = self._generator()
        assert gen.insert(
            input_ids,
            prompt_kwargs=prompt_kwargs,
            attention_mask=attention_mask,
        ) == [0, 1, 2]
        queued = {sequence[0]: sequence for sequence in gen._unprocessed_sequences}

        assert queued[0][1] == [4, 5]
        assert queued[1][1] == [6, 7, 8, 9]
        assert queued[2][1] == [10, 11]
        assert queued[0][3]["inputs_embeds"].shape == (1, 2, 3)
        assert queued[1][3]["inputs_embeds"].shape == (1, 4, 3)
        assert queued[2][3]["inputs_embeds"].shape == (1, 2, 3)
        assert queued[0][3]["position_ids"].shape == (3, 1, 2)
        assert queued[1][3]["position_ids"].shape == (3, 1, 4)
        assert queued[2][3]["position_ids"].shape == (3, 1, 2)
        assert queued[0][3]["rope_deltas"].tolist() == [[2]]
        assert queued[2][3]["rope_deltas"].tolist() == [[4]]

    def test_rejects_noncontiguous_padding_mask(self):
        gen = self._generator()
        with pytest.raises(ValueError, match="one contiguous prompt span"):
            gen.insert(
                mx.array([[0, 4, 0, 5]]),
                prompt_kwargs=[{"inputs_embeds": mx.ones((1, 4, 3))}],
                attention_mask=mx.array([[0, 1, 0, 1]]),
            )
        assert gen._unprocessed_sequences == []

    def test_accepts_mask_with_existing_python_prompt_rows(self):
        gen = self._generator()

        gen.insert(
            [[0, 4, 5], [6, 7, 8]],
            attention_mask=mx.array([[0, 1, 1], [1, 1, 1]]),
        )

        queued = {sequence[0]: sequence[1] for sequence in gen._unprocessed_sequences}
        assert queued == {0: [4, 5], 1: [6, 7, 8]}

    def test_ragged_rows_initialize_both_cache_types(self):
        batch = self._batch([[4, 5], [6, 7, 8, 9]])

        assert batch._left_padding_per_row == [2, 0]
        assert batch.total_prompt_tokens == 6
        assert batch.prompt_cache[0].offset.tolist() == [-2, 0]
        assert batch.prompt_cache[1].left_padding.tolist() == [2, 0]

    def test_arrays_cache_masks_the_declared_padding(self):
        import mlx.core as mx

        from mlx_vlm.models.cache import ArraysCache

        entry = ArraysCache(1)
        entry.left_padding = mx.array([2, 0])

        mask = entry.make_mask(4)

        assert mask.shape == (2, 4)
        assert mask[0].tolist() == [False, False, True, True]
        assert mask[1].tolist() == [True] * 4


# Fork: ported from upstream 2c54d499 (v0.7.6 sync); the fork keeps its own copy of
# this file (C104), so upstream's new sampling test is carried explicitly.
def _np_typical_keep(logits, typical_p):
    logp = np.asarray(logits, dtype=np.float64)
    logp = logp - logp.max()
    logp = logp - np.log(np.exp(logp).sum())
    p = np.exp(logp)
    positive = p > 0
    ent = -np.dot(p[positive], logp[positive])
    order = np.argsort(np.abs(-logp - ent), kind="stable")
    cum_before_sorted = np.cumsum(p[order]) - p[order]
    cum_before = np.zeros(len(p))
    cum_before[order] = cum_before_sorted
    return (cum_before < typical_p) & np.isfinite(logp), np.abs(cum_before - typical_p)


@pytest.mark.parametrize("special_tokens", [[], [0]])
@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_xtc_keeps_the_same_candidates_alone_and_in_a_batch(
    special_tokens, probability
):
    scores = mx.log(
        mx.array([[0.7, 0.2, 0.1], [0.34, 0.33, 0.33], [0.98, 0.015, 0.005]])
    )
    batched = sampling.apply_xtc(scores, probability, 0.1, special_tokens)
    individual = mx.stack(
        [sampling.apply_xtc(row, probability, 0.1, special_tokens) for row in scores]
    )
    assert mx.array_equal(batched, individual).item()
    assert mx.all(mx.any(mx.isfinite(batched), axis=-1)).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "typical_p,expected",
    [
        (0.3, [[False, True, False, False], [False, False, False, True]]),
        (0.5, [[False, True, True, False], [False, True, False, True]]),
        (0.7, [[False, True, True, False], [False, True, False, True]]),
    ],
)
def test_typical_p_masked_logprobs_match_reference(dtype, typical_p, expected):
    # Both token orders expose incorrect filtering, without cutoff ties.
    logprobs = mx.log(
        mx.array([[0.05, 0.35, 0.60, 0.0], [0.0, 0.60, 0.05, 0.35]])
    ).astype(dtype)
    reference = [
        _np_typical_keep(row, typical_p)[0].tolist() for row in logprobs.tolist()
    ]
    assert reference == expected

    filtered = sampling.apply_typical_p(logprobs, typical_p)
    kept = mx.isfinite(filtered)
    assert kept.tolist() == expected
    assert filtered.shape == logprobs.shape
    assert filtered.dtype == dtype
    assert not mx.any(mx.isnan(filtered)).item()
    assert mx.array_equal(
        mx.where(kept, filtered, 0.0), mx.where(kept, logprobs, 0.0)
    ).item()
    for row, expected_row in zip(logprobs, expected):
        isolated = sampling.apply_typical_p(row, typical_p)
        assert mx.isfinite(isolated).tolist() == expected_row


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("typical_p", [1e-8, 0.5])
def test_typical_p_single_survivor(dtype, typical_p):
    logprobs = mx.array([-mx.inf, 0.0, -mx.inf], dtype=dtype)
    filtered = sampling.apply_typical_p(logprobs, typical_p)
    assert filtered.dtype == dtype
    assert mx.array_equal(filtered, logprobs).item()


@pytest.fixture
def typical_p_categorical_inputs(monkeypatch):
    captured = []
    original = sampling.categorical_sampling

    def capture(logprobs, temp):
        captured.append(logprobs)
        return original(logprobs, temp)

    monkeypatch.setattr(sampling, "categorical_sampling", capture)
    return captured


@pytest.mark.parametrize(
    "scores,masked_token,expected",
    [
        ([0.05, 0.35, 0.60, 1.0], 3, [False, True, True, False]),
        ([1.0, 0.60, 0.05, 0.35], 0, [False, True, False, True]),
    ],
)
def test_generate_step_typical_p_with_masked_logits(
    scores, masked_token, expected, typical_p_categorical_inputs
):
    model = MagicMock(config=SimpleNamespace())
    model.language_model.return_value = LanguageModelOutput(
        logits=mx.log(mx.array([[scores]]))
    )
    model.get_input_embeddings.return_value = InputEmbeddingsFeatures(
        inputs_embeds=mx.zeros((1, 1, 4))
    )
    output = list(
        ar_module.generate_step(
            mx.array([[1]], mx.int32),
            model,
            None,
            None,
            prompt_cache=[],
            max_tokens=1,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            typical_p=0.5,
            logit_bias={masked_token: -mx.inf},
        )
    )
    assert len(output) == 1
    assert typical_p_categorical_inputs
    for logprobs in typical_p_categorical_inputs:
        assert mx.isfinite(logprobs).tolist() == [expected]


def test_generation_batch_typical_p_with_masked_logits(typical_p_categorical_inputs):
    model = MagicMock(spec=FixedLogitModel)
    model.return_value = LanguageModelOutput(
        logits=mx.log(mx.array([[[0.05, 0.35, 0.60, 1.0]], [[1.0, 0.60, 0.05, 0.35]]]))
    )
    batch = _generation_batch(
        model,
        inputs=(1, 1),
        sampler=sampling.make_sampler(temp=1.0, typical_p=0.5),
        token_context=[[1], [1]],
        logits_processors=[
            sampling.make_logits_processors(logit_bias={3: -mx.inf}),
            sampling.make_logits_processors(logit_bias={0: -mx.inf}),
        ],
    )
    batch.next()
    assert len(typical_p_categorical_inputs) == 1
    assert mx.isfinite(typical_p_categorical_inputs[0]).tolist() == [
        [False, True, True, False],
        [False, True, False, True],
    ]


@pytest.mark.parametrize("penalty", [None, 0.0, 1.0, 1.1])
def test_neutral_repetition_penalty_preserves_other_processors(penalty):
    processors = sampling.make_logits_processors(
        repetition_penalty=penalty, presence_penalty=1.0, frequency_penalty=1.0
    )
    assert len(processors) == (3 if penalty == 1.1 else 2)
    tokens = mx.array([0, 0, 1])
    logits = mx.array([[2.0, -2.0, 3.0]])
    for processor in processors:
        logits = processor(tokens, logits)
    expected = [2.0 / 1.1 - 3, -2.0 * 1.1 - 2, 3.0] if penalty == 1.1 else [-1, -4, 3]
    assert mx.allclose(logits, mx.array([expected])).item()
    if penalty != 1.1:
        assert sampling.make_logits_processors(repetition_penalty=penalty) == []


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("typical_p", [0.2, 0.5, 0.9])
def test_typical_p_low_precision_logprobs_match_float32(dtype, typical_p):
    # A float16/bfloat16 running sum of many small probabilities stops growing
    # below typical_p, which kept every token.
    vocab_size = 32768
    logits = mx.random.normal((1, vocab_size), key=mx.random.key(0)) * 2.0
    logprobs = (logits - mx.logsumexp(logits, axis=-1, keepdims=True)).astype(dtype)
    expected = sampling.apply_typical_p(logprobs.astype(mx.float32), typical_p)
    actual = sampling.apply_typical_p(logprobs, typical_p)
    assert actual.dtype == dtype
    kept = actual > -mx.inf
    assert kept.sum().item() < vocab_size
    assert mx.array_equal(kept, expected > -mx.inf).item()


def test_top_k_equal_to_vocab_size_keeps_all_tokens():
    logprobs = mx.log(mx.array([[0.1, 0.2, 0.3, 0.4]]))
    filtered = sampling.apply_top_k(logprobs, 4)
    assert mx.array_equal(filtered, logprobs).item()
    with pytest.raises(ValueError):
        sampling.apply_top_k(logprobs, 5)


def test_prompt_shorter_than_prefill_step_size_is_still_chunked():
    """Short prompts must not skip chunking: the unchunked path feeds the whole
    prompt to _step, which reads logits[:, -1, :] and materializes [1, N, vocab]."""
    model = MagicMock()
    # Fork: generate_step resolves checkpoint sampling defaults from
    # model.config (#2545); a bare MagicMock config would supply mocks.
    model.config = None
    model.chunked_prefill_policy = MagicMock(return_value=True)
    output = SimpleNamespace(
        logits=mx.zeros((1, 1, 8)),
        hidden_states=[mx.zeros((1, 1, 4))],
        shared_kv_states={},
        cross_attention_states=None,
        encoder_outputs=None,
    )
    model.language_model.return_value = output

    embedding_output = MagicMock()
    embedding_output.inputs_embeds = mx.zeros((1, 5, 4))
    embedding_output.to_dict.return_value = {}
    model.get_input_embeddings.return_value = embedding_output

    with (
        patch.object(generate_module.cache, "make_prompt_cache", return_value=[]),
        patch.object(generate_module, "make_logits_processors", return_value=[]),
        patch.object(
            generate_module, "make_sampler", return_value=lambda _: mx.array([0])
        ),
    ):
        # 5 prompt tokens, prefill_step_size 2048: previously unchunked.
        list(
            generate_module.generate_step(
                input_ids=mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32),
                model=model,
                pixel_values=None,
                mask=None,
                max_tokens=1,
                prefill_step_size=2048,
            )
        )

    n_processed = [
        c.kwargs["n_to_process"]
        for c in model.language_model.call_args_list
        if "n_to_process" in c.kwargs
    ]
    assert n_processed == [4], f"expected one 4-token prefill chunk, got {n_processed}"


def test_paligemma_opts_out_of_chunked_prefill_when_bidirectional():
    from mlx_vlm.models.paligemma.paligemma import Model as PaliGemmaModel

    bidirectional = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(use_bidirectional_attention=True)
        )
    )
    causal = SimpleNamespace(
        config=SimpleNamespace(
            text_config=SimpleNamespace(use_bidirectional_attention=False)
        )
    )
    policy = PaliGemmaModel.chunked_prefill_policy
    assert policy(bidirectional) is False
    assert policy(causal) is True


# Fork: full-cap preallocation must survive the unified speculative batch route.
def test_unified_batch_cache_floor_is_threaded_to_every_cache_builder():
    import ast
    from pathlib import Path

    source = Path(__file__).parents[1] / "generate" / "ar.py"
    tree = ast.parse(source.read_text())
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    for name in ("BatchGenerator", "PromptProcessingBatch"):
        cls = classes[name]
        init = next(
            node for node in cls.body if getattr(node, "name", None) == "__init__"
        )
        arguments = init.args.args + init.args.kwonlyargs
        assert "kv_prealloc_tokens" in {arg.arg for arg in arguments}, name
        builders = [
            node
            for node in ast.walk(cls)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("_make_cache", "prompt_batch_cls")
        ]
        assert len(builders) >= 2, name
        for call in builders:
            assert "kv_prealloc_tokens" in {kw.arg for kw in call.keywords}, (
                name,
                call.lineno,
            )


# Fork: new auxiliary-state caches cannot be replaced by generic prealloc caches.
def test_auxiliary_cache_preallocation_requires_native_support():
    entry = SimpleNamespace(preserve_auxiliary_kv_state=True, index_keys=object())
    entries = [entry]
    with pytest.raises(NotImplementedError, match="preallocation"):
        common_module.maybe_preallocate_kv_cache(entries, 262144)
    assert entries[0] is entry


def test_auxiliary_cache_native_preallocation_preserves_state():
    entry = SimpleNamespace(
        preserve_auxiliary_kv_state=True, prealloc_tokens=0, index_keys=object()
    )
    entries = [entry]
    common_module.maybe_preallocate_kv_cache(entries, 262144)
    assert entries[0] is entry
    assert entry.prealloc_tokens == 262144


# Fork: custom batch conversion must preserve its state and explicit capacity.
@pytest.mark.parametrize("native_floor", [False, True])
def test_custom_batch_cache_preallocation(native_floor):
    converted = SimpleNamespace(index_keys=object())
    if native_floor:
        converted.prealloc_tokens = 0
    entry = SimpleNamespace(to_batch=lambda left_padding: converted)
    model = SimpleNamespace(make_cache=lambda: [entry])
    if native_floor:
        result = ar_module._make_cache(model, [0], kv_prealloc_tokens=262144)
        assert result[0] is converted
        assert converted.prealloc_tokens == 262144
    else:
        with pytest.raises(NotImplementedError, match="preallocation"):
            ar_module._make_cache(model, [0], kv_prealloc_tokens=262144)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# Ported from upstream ece7a9dd (#2271, 2026-09-27 sync): single-request decoding
# evaluates the cache state every DEFAULT_CACHE_EVAL_INTERVAL tokens so unused
# cache graphs stay bounded. The fork's generate_step issues extra evals of its
# own (anchor capture, y at n == 0), so count the periodic cache evals directly
# instead of asserting the total call count.
@pytest.mark.parametrize(("max_tokens", "cache_evals"), [(49, 0), (50, 1), (100, 2)])
def test_generate_step_evaluates_cache_periodically(max_tokens, cache_evals):
    from mlx_vlm.models.base import InputEmbeddingsFeatures, LanguageModelOutput

    model = MagicMock()
    model.language_model.return_value = LanguageModelOutput(logits=mx.zeros((1, 1, 4)))
    model.get_input_embeddings.return_value = InputEmbeddingsFeatures(
        inputs_embeds=mx.zeros((1, 1, 4))
    )
    cache_state = mx.array([1])

    with patch.object(ar_module.mx, "eval", wraps=mx.eval) as eval_mock:
        list(
            generate_module.generate_step(
                mx.array([[1]]),
                model,
                pixel_values=None,
                mask=None,
                prompt_cache=[SimpleNamespace(state=cache_state)],
                max_tokens=max_tokens,
                temperature=0,
            )
        )

    periodic = [
        c
        for c in eval_mock.call_args_list
        if len(c.args) == 1 and c.args[0] == [cache_state]
    ]
    assert len(periodic) == cache_evals


# Ported from upstream a8715d52 (2026-09-27 sync): logits_to_keep is requested
# unconditionally; the batch path asks only for the trailing logits it needs.


@pytest.mark.parametrize("honors_hint", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("right_padded", [False, True])
@pytest.mark.parametrize(
    "prefill_step_size,chunks", [(None, 0), (2, 0), (2, 1), (2, None)]
)
def test_prompt_processing_requests_only_required_trailing_logits(
    right_padded, batch_size, prefill_step_size, chunks, honors_hint
):
    import mlx.nn as nn

    calls = []

    class Model(nn.Module):
        def make_cache(self):
            return [KVCache()]

        def __call__(self, input_ids, cache=None, **kwargs):
            calls.append((input_ids.shape[1], kwargs))
            kv = mx.zeros((input_ids.shape[0], 1, input_ids.shape[1], 4))
            cache[0].update_and_fetch(kv, kv)
            logits = (input_ids[..., None] == mx.arange(16)).astype(mx.float32)
            if honors_hint:
                logits = logits[:, -kwargs.get("logits_to_keep", input_ids.shape[1]) :]
            return SimpleNamespace(logits=logits)

    input_ids = [[1, 2, 3, 4, 5], [6, 7, 8]][:batch_size]
    right_padding = [0, 2][:batch_size] if right_padded else None
    batch = PromptProcessingBatch(
        model=Model(),
        uids=list(range(batch_size)),
        input_ids=input_ids,
        max_tokens=[1] * batch_size,
        inputs_embeds=mx.zeros((batch_size, 5, 4)),
        prompt_kwargs={},
        prefill_step_size=prefill_step_size,
        right_pad_per_row=right_padding,
        greedy_sampling=True,
    )

    if chunks is None:
        while batch.needs_processing():
            assert batch.prompt_step() > 0
    else:
        for _ in range(chunks):
            assert batch.prompt_step() > 0

    expected_input_width = 1 if chunks is None else 5 - 2 * chunks
    assert batch._input_ids.shape[1] == expected_input_width

    gen_batch = batch.generate(
        sampler=lambda logits: mx.argmax(logits, axis=-1),
        stop_criteria=[lambda _: False] * batch_size,
        compute_logprobs=False,
    )

    final_input_width, final_kwargs = calls[-1]
    assert final_input_width == expected_input_width
    assert all(kwargs["logits_to_keep"] == 1 for _, kwargs in calls[:-1])
    expected_keep = 1 if not right_padded or batch_size == 1 or chunks is None else 3
    assert final_kwargs["logits_to_keep"] == expected_keep
    assert gen_batch._next_tokens.tolist() == [row[-1] for row in input_ids]


def test_generate_audio_prepares_inputs_once_and_saves_wav(monkeypatch, tmp_path):
    audio_module = __import__("mlx_vlm.generate.audio", fromlist=[""])
    result = audio_module.AudioGenerationResult(
        text="hi", audio=mx.zeros(240), audio_tokens=mx.zeros((12, 1))
    )
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="lfm3_audio"),
        joint_audio_text_generation=True,
        generate_audio=MagicMock(return_value=result),
    )
    features = mx.ones((1, 128, 8))
    prepare = MagicMock(
        return_value=dict(
            input_ids=mx.array([[1, 2]]),
            attention_mask=mx.ones((1, 2)),
            input_features=features,
        )
    )
    monkeypatch.setattr(audio_module, "prepare_inputs", prepare)
    monkeypatch.setattr(
        audio_module, "wired_limit", lambda *a: contextlib.nullcontext()
    )
    processor = SimpleNamespace(tokenizer=object())
    out = audio_module.generate_audio(
        model,
        processor,
        "prompt",
        audio=["input.wav"],
        output_audio_path=tmp_path / "out.wav",
        temperature=0.0,
        generation_mode="audio",
    )
    assert prepare.call_count == 1
    assert prepare.call_args.kwargs["audio"] == ["input.wav"]
    call = model.generate_audio.call_args.kwargs
    assert call["input_ids"].tolist() == [[1, 2]]
    assert call["tokenizer"] is processor.tokenizer
    assert call["input_features"] is features
    assert "attention_mask" not in call
    assert call["temperature"] == 0.0
    assert call["generation_mode"] == "audio"
    assert out.text == "hi"
    assert out.path.is_file()
    with pytest.raises(ValueError, match=r"\.wav"):
        audio_module.generate_audio(
            model, processor, "prompt", output_audio_path="out.mp3"
        )
    with pytest.raises(ValueError, match="does not support audio generation"):
        audio_module.generate_audio(SimpleNamespace(), processor, "prompt")


@pytest.mark.parametrize("cold", [False, True])
def test_apc_admission_separates_long_suffix_and_keeps_fifo_priority(cold):
    bg = object.__new__(BatchGenerator)
    bg._wire_stack = None
    bg.prefill_step_size = 2048
    bg.apc = SimpleNamespace(prepare_prefill=lambda *a, **kw: True)
    bg.apc_manager = MagicMock()
    sequences = [(i, list(range(32768)), 4, {}, [], None) for i in range(8)]

    def pick(s, **kw):
        if s[0] == 7 and cold:
            return None
        return dict(prefix_len=32767 if s[0] != 7 else 16000, matched_blocks=[])

    bg._apc_pick_for = pick
    admitted, picks = bg._admit_prefill(sequences)
    assert [s[0] for s in admitted] == list(range(7))
    assert all(p["prefix_len"] == 32767 for p in picks)
    # A new warm arrival cannot continually displace the older long suffix.
    admitted, _ = bg._admit_prefill([sequences[7], sequences[0]])
    assert [s[0] for s in admitted] == [7]


def test_apc_admission_shrinks_batch_and_releases_excluded_leases():
    bg = object.__new__(BatchGenerator)
    bg._wire_stack = None
    bg.prefill_step_size = 2048
    bg.apc = SimpleNamespace(
        prepare_prefill=lambda lengths, **kw: isinstance(lengths, int)
        or len(lengths) <= 2
    )
    bg.apc_manager = MagicMock()
    bg._apc_pick_for = lambda s, **kw: dict(prefix_len=31, matched_blocks=[s[0]])
    sequences = [(i, list(range(32)), 4, {}, [], None) for i in range(4)]
    admitted, picks = bg._admit_prefill(sequences)
    assert [s[0] for s in admitted] == [0, 1]
    assert [c.args[0] for c in bg.apc_manager.release.call_args_list] == [[3], [2]]
    assert [p["matched_blocks"] for p in picks] == [[0], [1]]


def test_apc_refused_restore_stays_queued_while_peer_decodes(
    mock_model, mock_processor
):
    with patch.object(ar_module, "wired_limit", return_value=contextlib.nullcontext()):
        gen = BatchGenerator(mock_model, mock_processor, completion_batch_size=2)
    gen.apc = SimpleNamespace(
        prepare_prefill=lambda *a, **kw: True, finish_prefill=lambda: None
    )
    gen.apc_manager = MagicMock()
    gen._apc_pick_for = MagicMock(side_effect=apc_module.APCAdmissionError())
    uid = gen.insert([[1, 2, 3]])[0]
    gen._generation_batch = MagicMock()
    gen._generation_batch.__len__.return_value = 1
    gen._generation_batch.uids = [99]
    gen._generation_batch.prompt_cache = []
    gen._generation_batch.is_speculative = False
    gen._generation_batch.can_extend = False
    gen._generation_batch.logits_processors = []
    gen._generation_batch.next.return_value = [SimpleNamespace(uid=99)]
    for _ in range(3):
        _, responses = gen.next()
        assert [r.uid for r in responses] == [99]
        assert gen.unprocessed_prompts[0][0] == uid
        assert gen._prompt_batch is None
    assert gen._apc_pick_for.call_count == 1
    gen._generation_batch.__len__.return_value = 0
    gen._generation_batch.uids = []
    with pytest.raises(apc_module.APCAdmissionError) as error:
        gen.next()
    assert error.value.uid == uid


@pytest.mark.parametrize("family", ["z1t", "unlimited_ocr"])
def test_apc_native_checkpoint_reuses_repeated_request(
    family, mock_processor, monkeypatch
):
    monkeypatch.setenv("APC_CHECKPOINT_ENTRIES", "4")
    mx.random.seed(1234)
    if family == "z1t":
        from mlx_vlm.models.z1t import Model, ModelConfig

        model = Model(
            ModelConfig(
                vocab_size=32,
                hidden_size=8,
                num_hidden_layers=2,
                aft_heads=2,
                aft_ksize=4,
            )
        ).language_model
    else:
        from mlx_vlm.models.unlimited_ocr.config import TextConfig
        from mlx_vlm.models.unlimited_ocr.language import LanguageModel

        model = LanguageModel(
            TextConfig(
                vocab_size=32,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                n_routed_experts=None,
                n_shared_experts=None,
                sliding_window_size=2,
                sliding_window=2,
            )
        )
    model.eval()
    tokens = list(range(1, 21))
    embeds = model.model.embed_tokens(mx.array([tokens]))
    mock_processor.tokenizer.stopping_criteria.eos_token_ids = []
    manager = apc_module.APCManager(num_blocks=16, block_size=8, disk=None)
    results = []
    try:
        for enabled in (False, True):
            engine = BatchGenerator(
                model,
                mock_processor,
                max_tokens=6,
                completion_batch_size=1,
                prefill_batch_size=1,
                prefill_step_size=8,
                apc_manager=manager if enabled else None,
                manage_wired_limit=False,
            )
            try:
                for _ in range(2 if enabled else 1):
                    if family == "unlimited_ocr":
                        # The production embedding path provides the full
                        # prompt boundary before any prefill chunks run.
                        model._prompt_ids = mx.array(tokens)
                    engine.insert([tokens], prompt_kwargs=[{"inputs_embeds": embeds}])
                    output = []
                    for _ in range(20):
                        _, generated = engine.next()
                        output.extend(r.token for r in generated)
                        if len(output) == 6:
                            break
                    assert len(output) == 6
                    results.append(output)
            finally:
                engine.close()
        assert results[0] == results[1] == results[2]
        assert manager.stats.exact_hits == 1
        assert manager.stats.restored_tokens == len(tokens) - 1
        assert manager.stats.memory_skips == 0
    finally:
        manager.close()


def test_prefill_chunk_bounds_work_with_decoding_peers():
    gen = object.__new__(BatchGenerator)
    gen._wire_stack = None
    gen._prompt_time_counter = 0
    gen.prefill_step_size = 2048
    gen._generation_batch = [99]
    gen._prompt_batch = SimpleNamespace(
        uids=[0, 1],
        prefill_step_size=2048,
        needs_processing=lambda: True,
        prompt_step=lambda: 1,
    )
    gen._advance_prompt_batch()
    assert gen._prompt_batch.prefill_step_size == 128
    gen._generation_batch = []
    gen._advance_prompt_batch()
    assert gen._prompt_batch.prefill_step_size == 1024


def test_prefill_chunk_limit_respects_model_disabling_chunking():
    gen = object.__new__(BatchGenerator)
    gen._wire_stack = None
    gen._prompt_time_counter = 0
    gen.prefill_step_size = 2048
    gen._generation_batch = [99]
    gen._prompt_batch = SimpleNamespace(
        uids=[0],
        prefill_step_size=None,
        needs_processing=lambda: True,
        prompt_step=lambda: 1,
    )
    assert gen._advance_prompt_batch() == []
    assert gen._prompt_batch.prefill_step_size is None


@pytest.mark.parametrize("phased", [False, True])
def test_oldest_prompt_is_admitted_before_new_short_arrivals(
    mock_model, mock_processor, phased
):
    with contextlib.closing(
        BatchGenerator(
            mock_model.language_model,
            mock_processor,
            completion_batch_size=3,
            prefill_batch_size=3,
            prefill_step_size=16,
        )
    ) as gen:

        def insert(prompts):
            return gen.insert(
                prompts,
                prompt_kwargs=[
                    {"inputs_embeds": mx.zeros((1, len(p), 4))} for p in prompts
                ],
            )

        first, peer, short = insert([[1] * 1024, [1] * 900, [1] * 4])
        if phased:
            gen.prefill_step()
        else:
            gen.next()
        assert gen._prompt_batch.uids == [first, peer]
        insert([[1] * 4] * 8)
        gen.remove(first)
        gen.remove(peer)
        gen.prefill_step()
        assert gen._prompt_batch.uids[0] == short


@pytest.mark.parametrize("phased", [False, True])
def test_prefill_failure_releases_reservation_after_delivering_last_decode(
    mock_processor, phased
):
    with contextlib.closing(BatchGenerator(FixedLogitModel(), mock_processor)) as gen:
        gen._generation_batch = _generation_batch(
            FixedLogitModel(), inputs=(1,), max_tokens=[1]
        )
        gen._resume_inputs[0] = object()
        gen.uid_count = 1
        refused = gen.insert([[1, 2, 3]])[0]
        gen.apc = SimpleNamespace(finish_prefill=MagicMock())
        gen._admit_prefill = lambda sequences: ([], [])
        if phased:
            responses = gen.decode_step()
        else:
            _, responses = gen.next()
        assert [r.uid for r in responses] == [0]
        assert responses[0].finish_reason == "length"
        assert not gen._resume_inputs
        with pytest.raises(apc_module.APCAdmissionError) as error:
            gen.prefill_step() if phased else gen.next()
        assert error.value.uid == refused
        assert gen.apc.finish_prefill.called
        assert gen.unprocessed_prompts[0][0] == refused


def test_ernie55_continuous_batch_matches_single_with_late_arrival():
    from mlx_vlm.tests.test_models import make_ernie55_model

    model = make_ernie55_model()
    prompts = [list(range(3)), list(range(11)), list(range(7))]
    limits = [8, 8, 5]
    expected = [
        [
            int(token)
            for token, _ in ar_module.generate_step(
                mx.array([prompt]),
                model,
                None,
                None,
                max_tokens=limit,
                temperature=0,
                prefill_step_size=3,
            )
        ]
        for prompt, limit in zip(prompts, limits)
    ]
    processor = MockProcessor()
    processor.tokenizer.stopping_criteria.eos_token_ids = []
    generator = BatchGenerator(model, processor, stop_tokens=set(), prefill_step_size=3)

    def insert(indices):
        return generator.insert(
            [prompts[i] for i in indices],
            max_tokens=[limits[i] for i in indices],
            prompt_kwargs=[
                {
                    "inputs_embeds": model.get_input_embeddings(
                        mx.array([prompts[i]])
                    ).inputs_embeds
                }
                for i in indices
            ],
        )

    uids = insert([0, 1])
    actual = {uid: [] for uid in uids}
    try:
        for _ in range(100):
            _, responses = generator.next()
            for response in responses:
                actual[response.uid].append(response.token)
            if len(uids) == 2 and responses:
                late_uid = insert([2])[0]
                uids.append(late_uid)
                actual[late_uid] = []
                cancelled = insert([2])[0]
                assert generator.remove(cancelled)
            if len(uids) == 3 and all(
                len(actual[uid]) == limit for uid, limit in zip(uids, limits)
            ):
                break
        assert [actual[uid] for uid in uids] == expected
    finally:
        generator.close()


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_ernie_echo_batch_padding_completion_and_late_arrival(batch_size):
    from mlx_vlm.tests.test_speculative import ernie_echo_case

    target, draft = ernie_echo_case()
    prompts = [list(range(5 + i * 3)) for i in range(batch_size + 1)]
    limits = [8 + i * 3 for i in range(batch_size + 1)]
    expected = [
        [
            int(t)
            for t, _ in ar_module.generate_step(
                mx.array([prompt]), target, None, None, max_tokens=limit, temperature=0
            )
        ]
        for prompt, limit in zip(prompts, limits)
    ]
    processor = MockProcessor()
    processor.tokenizer.stopping_criteria.eos_token_ids = []
    gen = BatchGenerator(
        target.language_model,
        processor,
        draft_model=draft,
        draft_kind="mtp",
        draft_block_size=3,
        prefill_step_size=3,
        prefill_batch_size=batch_size,
        completion_batch_size=batch_size,
        compute_logprobs=False,
    )

    def insert(indices):
        return gen.insert(
            [prompts[i] for i in indices],
            [limits[i] for i in indices],
            prompt_kwargs=[
                {
                    "inputs_embeds": target.get_input_embeddings(
                        mx.array([prompts[i]])
                    ).inputs_embeds
                }
                for i in indices
            ],
        )

    uids = insert(range(batch_size))
    actual = {uid: [] for uid in uids}
    try:
        for step in range(200):
            _, responses = gen.next()
            for r in responses:
                actual[r.uid].append(r.token)
            if responses and len(uids) == batch_size:
                uids += insert([batch_size])
                actual[uids[-1]] = []
                cancelled = insert([batch_size])[0]
                assert gen.remove(cancelled)
            if not gen.has_work:
                break
        assert [actual[uid] for uid in uids] == expected
    finally:
        gen.close()


class TestApplyMinPZeroThreshold:
    def test_zero_threshold_keeps_every_token(self):
        logprobs = mx.array([[-0.1, -2.5, -8.0, -20.0]], dtype=mx.float32)
        result = sampling.apply_min_p(logprobs, 0.0)
        assert mx.array_equal(result, logprobs).item()

    def test_positive_threshold_still_filters(self):
        logprobs = mx.array([[-0.1, -2.5, -8.0, -20.0]], dtype=mx.float32)
        filtered = sampling.apply_min_p(logprobs, 0.5)
        assert filtered[0, 0] == logprobs[0, 0]
        assert mx.isinf(filtered[0, 1:]).all().item()
