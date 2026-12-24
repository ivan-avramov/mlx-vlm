"""One request's failure ends that request only; the rows it shares a batch with go on.

A row can fail in its grammar, in its sampling penalties or while its text is made.
"""

from types import SimpleNamespace as NS

import mlx.core as mx
import pytest

from mlx_vlm.generate import ar
from mlx_vlm.server import generation
from mlx_vlm.server.generation import GenerationArguments as Args
from mlx_vlm.tests.test_batch_settings_fork import (  # noqa: F401
    Engine,
    drain,
    enqueue,
    lm,
    real_worker,
    running,
    tokens_of,
    worker,
)


class Fails:
    """A logits processor that raises on call ``at`` (the prompt's own call is 1)."""

    def __init__(self, at, result=None):
        self.at, self.result, self.calls = at, result, 0

    def __call__(self, tokens, logits):
        self.calls += 1
        if self.calls != self.at:
            return logits
        if self.result is not None:
            return self.result
        raise ValueError("matcher error")


class FailsOnToken(Fails):
    """The other call form, which gets only the last token."""

    def process_last_token(self, token, logits):
        return self(None, logits)


def outcome(queue):
    """(tokens, error) of one finished request."""
    tokens = []
    while (item := queue.get(timeout=60)) is not None:
        if isinstance(item, BaseException):
            return tokens, item
        if getattr(item, "token_count", 0):
            tokens.append(int(item.token))
    return tokens, None


PROMPTS = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]


@pytest.mark.parametrize("heat", [0.0, 0.8])
@pytest.mark.parametrize("kind", [Fails, FailsOnToken])
@pytest.mark.parametrize("at", [1, 2, 7])
def test_a_failed_processor_ends_its_own_request(real_worker, heat, kind, at):
    def answers(processors):
        gen = real_worker(PROMPTS)
        queues = [
            enqueue(gen, i, tokens=20, temperature=heat, seed=i, logits_processors=p)
            for i, p in processors
        ]
        with running(gen):
            return [outcome(queue) for queue in queues]

    alone = [answers([(i, None)])[0][0] for i in range(3)]
    first, failed, last = answers([(0, None), (1, [kind(at)]), (2, None)])
    assert first == (alone[0], None) and last == (alone[2], None)
    assert "matcher error" in str(failed[1])
    assert failed[0] == alone[1][: at - 1]  # Every token before the failure is valid.


def test_a_processor_that_returns_another_shape_ends_its_own_request(real_worker):
    gen = real_worker(PROMPTS)
    bad = enqueue(
        gen, 0, temperature=0.0, logits_processors=[Fails(2, mx.zeros((1, 3)))]
    )
    good = enqueue(gen, 1, temperature=0.0)
    with running(gen):
        assert "shape" in str(outcome(bad)[1])
        assert len(tokens_of(good)) == 3


def test_a_failure_after_the_last_token_does_not_matter(real_worker):
    """The batch prepares one token more than a request publishes."""
    gen = real_worker(PROMPTS)
    processor = Fails(4)
    queue = enqueue(gen, 0, tokens=3, temperature=0.0, logits_processors=[processor])
    with running(gen):
        assert len(tokens_of(queue)) == 3
    assert processor.calls == 4


def test_text_that_cannot_be_made_ends_its_own_request(worker, monkeypatch):
    gen, engines = worker
    stream = gen._stream_text

    def fail(info, token, finish_reason):
        if info["rqueue"] is bad and engines[0].active[0] == 2:
            raise ValueError("bad bytes")
        return stream(info, token, finish_reason)

    gen._stream_text = fail
    bad = enqueue(gen, 1, temperature=0.0)
    good = enqueue(gen, 2, temperature=0.0)
    with running(gen):
        tokens, error = drain(bad)
        assert tokens == 1 and "bad bytes" in str(error)
        assert drain(good) == (3, None)
    (engine,) = engines
    assert engine.shared[-1] == [2]  # The failed row is not decoded any more.


def test_ranks_fail_together(worker, monkeypatch):
    """A rank that ended a row alone would step another batch than its peers."""
    gen, _ = worker
    gen._initialize_model()
    monkeypatch.setattr(gen, "_make_sampler", lambda args: None)
    assert gen._new_batch(Args()).isolate_row_errors
    monkeypatch.setattr(generation.runtime, "distributed_worker", object())
    assert not gen._new_batch(Args()).isolate_row_errors


@pytest.mark.parametrize("at", [1, 2])
def test_a_batch_that_does_not_isolate_raises(real_worker, monkeypatch, at):
    """Other callers of the engine, and distributed ranks, see the exception."""
    new_batch = generation.ResponseGenerator._new_batch

    def shared(gen, args):
        engine = new_batch(gen, args)
        engine.isolate_row_errors = False
        return engine

    monkeypatch.setattr(generation.ResponseGenerator, "_new_batch", shared)
    gen = real_worker(PROMPTS)
    bad = enqueue(gen, 0, temperature=0.0, logits_processors=[Fails(at)])
    good = enqueue(gen, 1, temperature=0.0)
    with running(gen):
        for queue in (bad, good):
            assert "matcher error" in str(outcome(queue)[1])


@pytest.mark.parametrize("at", [1, 2])
def test_a_backend_error_in_a_processor_ends_the_batch(real_worker, at):
    """MLX can report there that an evaluation for every row failed."""

    class OutOfMemory(Fails):
        def __call__(self, tokens, logits):
            self.calls += 1
            if self.calls == self.at:
                raise RuntimeError("[METAL] Command buffer execution failed")
            return logits

    gen = real_worker(PROMPTS)
    bad = enqueue(gen, 0, temperature=0.0, logits_processors=[OutOfMemory(at)])
    good = enqueue(gen, 1, temperature=0.0)
    with running(gen):
        for queue in (bad, good):
            assert "Command buffer" in str(outcome(queue)[1])


class Mask:
    """The processor form that a model's fused greedy decode uses."""

    def __init__(self, at):
        self.at, self.calls = at, 0

    def prepare_next_token_mask(self, token):
        self.calls += 1
        if self.calls == self.at:
            raise ValueError("matcher error")
        return mx.full((1, 2), 0b1000, mx.int32)


@pytest.mark.parametrize("failing", [(0,), (1,), (0, 1)])
def test_a_failed_mask_in_a_fused_decode_ends_its_own_row(failing):
    masks = []

    class Model:
        def supports_fused_greedy_logits_processors(self, processors):
            return True

        def fused_greedy_decode(self, inputs, cache, logits_processors):
            made = [p[0].prepare_next_token_mask(None) for p in logits_processors]
            masks.append(mx.concatenate(made).tolist())
            return mx.full((inputs.shape[0],), 3)

    batch = ar.GenerationBatch(
        Model(),
        [7, 8],
        mx.array([1, 2]),
        [],
        None,
        lambda token: False,
        [9, 9],
        greedy_sampling=True,
        logits_processors=[[Mask(2 if i in failing else 0)] for i in range(2)],
    )
    batch.compute_logprobs, batch.isolate_row_errors = False, True
    steps = [
        [(r.uid, r.token, r.finish_reason) for r in batch.next()] for _ in range(3)
    ]
    assert steps[0] == [(7, 1, None), (8, 2, None)]
    # The token before the failure is published first, then the error.
    assert [r for r in steps[1] if r[2] is None] == [(7, 3, None), (8, 3, None)]
    assert [r for r in steps[1] if r[2]] == [(7 + i, None, "error") for i in failing]
    assert steps[2] == [(7 + i, 3, None) for i in range(2) if i not in failing]
    if len(failing) == 1:
        assert masks[1][1 - failing[0]] == [8, 8]  # Its peer keeps its own grammar.


def test_a_declined_fused_decode_advances_each_grammar_once():
    """A model can accept the processors and still decline, as Qwen4-Exp does for some
    output heads. The plain step then runs the same grammars."""

    class Grammar(Mask):
        def process_last_token(self, token, logits):
            self.calls += 1
            return logits

    class Model:
        def supports_fused_greedy_logits_processors(self, processors):
            return True

        def fused_greedy_decode(self, inputs, **kwargs):
            return None

        def __call__(self, inputs, cache=None):
            return mx.zeros((*inputs.shape, 4))

    grammars = [Grammar(0), Grammar(0)]
    batch = ar.GenerationBatch(
        Model(),
        [7, 8],
        mx.array([1, 2]),
        [],
        None,
        lambda token: False,
        [9, 9],
        greedy_sampling=True,
        logits_processors=[[grammar] for grammar in grammars],
    )
    batch.compute_logprobs = False
    batch.next()
    assert [grammar.calls for grammar in grammars] == [1, 1]


def test_a_backend_error_while_publishing_ends_the_batch(worker):
    gen, _ = worker
    stream = gen._stream_text

    def fail(info, token, finish_reason):
        if info["rqueue"] is queues[0]:
            raise RuntimeError("[METAL] Command buffer execution failed")
        return stream(info, token, finish_reason)

    gen._stream_text = fail
    queues = [enqueue(gen, i, temperature=0.0) for i in range(2)]
    with running(gen):
        assert ["Command buffer" in str(drain(queue)[1]) for queue in queues] == [
            True
        ] * 2


def fused_batch(mask, max_tokens):
    model = NS(
        supports_fused_greedy_logits_processors=lambda processors: True,
        fused_greedy_decode=lambda inputs, cache, logits_processors: (
            logits_processors[0][0].prepare_next_token_mask(None)[0, :1]
        ),
    )
    batch = ar.GenerationBatch(
        model,
        [7],
        mx.array([1]),
        [],
        None,
        lambda token: False,
        [max_tokens],
        greedy_sampling=True,
        logits_processors=[[mask]],
    )
    batch.compute_logprobs, batch.isolate_row_errors = False, True
    return batch


@pytest.mark.parametrize("limit,reasons", [(1, ["length"]), (2, [None, "error"])])
def test_a_row_ends_once(limit, reasons):
    batch = fused_batch(Mask(1), limit)
    assert [r.finish_reason for r in batch.next()] == reasons
    assert len(batch) == 0 and batch.next() == []


def test_the_engine_does_not_take_a_backend_error_for_a_row_error():
    def fail(*_):
        raise RuntimeError(message)

    for message in ("[metal::malloc] Unable to allocate", "[conv] Unable to allocate"):
        with pytest.raises(RuntimeError, match="Unable to allocate"):
            ar._process_rows(mx.zeros((2, 3)), [[fail], None], fail, isolate=True)
    mask = Mask(0)
    mask.prepare_next_token_mask = fail
    with pytest.raises(RuntimeError, match="Unable to allocate"):
        fused_batch(mask, 9).next()


@pytest.mark.parametrize("moved", ["extend", "extract"])
def test_an_error_moves_with_its_row(moved):
    def batch(uid):
        made = ar.GenerationBatch(
            NS(), [uid], mx.array([uid]), [], None, lambda token: False, [9]
        )
        made.compute_logprobs = False
        return made

    first, second = batch(1), batch(2)
    second._row_errors = {2: ValueError("matcher error")}
    first.extend(second)
    if moved == "extract":
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ar._apc, "snapshot_prompt_cache_row", lambda *_: [])
            row = first.extract(2)
        assert first._row_errors == {}
        first = row
    (response,) = first._end_failed_rows()
    assert response.uid == 2 and "matcher error" in str(response.error)
    assert 2 not in first.uids and first._row_errors == {}


FILTERS = [{"top_n_sigma": 1.5}, {"p_less": True}, {"typical_p": 0.8}]


@pytest.mark.parametrize("filters", [*FILTERS, {"p_less": True, "typical_p": 0.8}])
def test_a_seed_repeats_an_answer_with_every_filter(real_worker, filters):
    def answer(seed, noise, filters=filters):
        gen = real_worker(PROMPTS)
        mx.random.seed(noise)
        queue = enqueue(gen, 0, tokens=30, temperature=1.0, seed=seed, **filters)
        with running(gen):
            return tokens_of(queue)

    assert answer(5, 1) == answer(5, 2) != answer(6, 1)
    assert answer(5, 1) != answer(5, 1, {})  # The filter itself still counts.


@pytest.mark.parametrize("filters", [*FILTERS, {"p_less": True, "typical_p": 0.8}])
def test_the_single_chat_route_repeats_an_answer_with_every_filter(lm, filters):
    model = NS(
        language_model=lm,
        config=NS(model_type="qwen3_5", eos_token_id=None),
        get_input_embeddings=lambda ids, pixels=None, **_: NS(
            to_dict=lambda: {"inputs_embeds": lm.model.embed_tokens(ids)},
            inputs_embeds=lm.model.embed_tokens(ids),
        ),
    )

    def answer(seed, noise, filters=filters):
        mx.random.seed(noise)
        steps = ar.generate_step(
            mx.array([PROMPTS[0]]),
            model,
            None,
            None,
            max_tokens=30,
            temperature=1.0,
            seed=seed,
            **filters,
        )
        return [int(token) for token, _ in steps]

    assert answer(5, 1) == answer(5, 2) != answer(6, 1)
    assert answer(5, 1) != answer(5, 1, {})  # The filter itself still counts.


MODES = [
    *FILTERS,
    {"p_less": True, "typical_p": 0.3},
    {"top_n_sigma": 1.5, "p_less": True, "typical_p": 0.3},
    {"typical_p": 0.9, "top_p": 0.6},
    {"p_less": True, "top_k": 1},
    {"top_n_sigma": 1.5, "min_p": 0.7},
]


@pytest.mark.parametrize("filters", MODES)
def test_filters_combine_as_in_make_sampler(monkeypatch, filters):
    """The unseeded sampler is the reference: same filters, same order, all of them."""
    from mlx_vlm import sample_utils

    logprobs = mx.log(mx.array([[0.40, 0.30, 0.15, 0.10, 0.05]]))
    monkeypatch.setattr(sample_utils, "categorical_sampling", lambda kept, _: kept)
    names = {"top_p": 1.0} | filters
    expected = sample_utils.make_sampler(temp=1.0, **names)(logprobs)
    sampler = generation.ResponseGenerator.__new__(
        generation.ResponseGenerator
    )._make_sampler(Args(temperature=1.0, **names))
    assert mx.array_equal(sampler._filter(logprobs), expected)
    assert not mx.array_equal(expected, logprobs)


def test_a_failed_row_does_not_change_the_dtype_of_its_batch():
    def cast(_, processor, row):
        return processor(row)

    def fail(row):
        raise ValueError("matcher error")

    half = lambda row: row.astype(mx.bfloat16)  # noqa: E731
    rows, errors = ar._process_rows(
        mx.zeros((3, 4)), [[half], [fail], [half]], cast, isolate=True
    )
    assert list(errors) == [1]
    assert mx.concatenate(rows).dtype == mx.bfloat16


def test_an_error_is_not_counted_as_a_token():
    batch = fused_batch(Mask(1), 9)
    engine = ar.BatchGenerator.__new__(ar.BatchGenerator)
    engine._generation_batch, engine._zero_budget_uids = batch, []
    engine._gen_tokens_counter = engine._steps_counter = 0
    engine._cache_eval_interval = 0
    engine.close = lambda: None
    assert len(engine._decode_step()) == 2
    assert engine._gen_tokens_counter == 1
