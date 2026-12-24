"""Ordinary requests share a batch only with requests of the same sampling settings (C485).

The seed is not one of them: the engine keeps a seed for each row, so chats that differ
only in their seed still share one batch.
"""

import functools
import logging
from contextlib import contextmanager
from queue import Queue
from threading import Thread
from types import SimpleNamespace as NS

import mlx.core as mx
import pytest

from mlx_vlm.generate import ar
from mlx_vlm.server import generation, sessions
from mlx_vlm.server.generation import GenerationArguments as Args
from mlx_vlm.server.generation import GenerationContext, KeepAlive
from mlx_vlm.tests.test_server import _Detokenizer, _generator


class Engine:
    """A batch engine that records its settings, its rows and who shared a step."""

    unprocessed_prompts = ()
    has_pending_prompts = False
    uid_count = 0

    def __init__(self, steps, kwargs):
        self.steps, self.kwargs = steps, kwargs
        self.active, self.rows, self.shared, self.closed = {}, {}, [], False

    @property
    def has_work(self):
        return bool(self.active)

    def insert(self, prompts, **kwargs):
        uid, self.uid_count = self.uid_count, self.uid_count + 1
        self.active[uid] = 0
        self.rows[uid] = {"request": prompts[0][0], "seed": kwargs["seeds"][0]}
        return (uid,)

    def remove(self, uid):
        return self.active.pop(uid, None) is not None

    def decode_step(self):
        self.shared.append(sorted(self.rows[uid]["request"] for uid in self.active))
        responses = []
        for uid in sorted(self.active):
            self.active[uid] += 1
            done = self.active[uid] == self.steps
            reason = "length" if done else None
            responses.append(
                NS(uid=uid, token=1, token_logprob=0.0, finish_reason=reason)
            )
            if done:
                del self.active[uid]
        return responses

    def prefill_step(self):
        return []

    def close(self):
        self.closed = True


@pytest.fixture
def worker(monkeypatch):
    engines = []

    def build(*args, **kwargs):
        engines.append(Engine(3, kwargs))
        return engines[-1]

    monkeypatch.setattr(generation, "BatchGenerator", build)
    monkeypatch.setattr(
        generation, "make_streaming_detokenizer", lambda _: _Detokenizer()
    )
    gen = _generator()

    def initialize():
        gen.model = NS(language_model=object())
        gen.processor, gen.config, gen.tokenizer = NS(), NS(), NS()

    gen._initialize_model = initialize
    gen._gpu_embed = lambda raw, images=None, apc_semantic_hash=None: (
        mx.array([[raw["request_id"]]], dtype=mx.int32),
        {},
    )
    return gen, engines


def enqueue(gen, request_id, *, session=None, cache=None, tokens=3, **settings):
    queue = Queue()
    gen.requests.put(
        generation.QueuedGenerationRequest(
            rqueue=queue,
            raw_inputs={"request_id": request_id},
            prompt_tokens=1,
            args=Args(max_tokens=tokens, **settings),
            session=session,
            prompt_cache_state=cache,
        )
    )
    return queue


@contextmanager
def running(gen):
    thread = Thread(target=gen._run, daemon=True)
    thread.start()
    try:
        yield thread
    finally:
        gen._stop = True
        gen.requests.put(None)
        thread.join(timeout=5)
        assert not thread.is_alive()


def drain(queue):
    """(token count, error) of one finished request."""
    tokens, error = 0, None
    while (item := queue.get(timeout=5)) is not None:
        if isinstance(item, BaseException):
            error = item
        elif not isinstance(item, (GenerationContext, KeepAlive)):
            tokens += 1
    return tokens, error


def temperature(engine):
    return getattr(engine.kwargs["sampler"], "temperature", 0)


def is_greedy(engine):
    return engine.kwargs["sampler"] is None


@pytest.mark.parametrize(
    "first,second",
    [
        ({"temperature": 0.7}, {"temperature": 0.0}),
        ({"temperature": 0.0}, {"temperature": 0.7}),
        ({"temperature": 0.7, "top_p": 0.9}, {"temperature": 0.7, "top_p": 0.5}),
        ({"temperature": 0.7, "top_k": 5}, {"temperature": 0.7, "top_k": 0}),
        ({"temperature": 0.7, "min_p": 0.1}, {"temperature": 0.7}),
        ({"temperature": 0.7, "typical_p": 0.5}, {"temperature": 0.7}),
        ({"temperature": 0.0, "logprobs": True}, {"temperature": 0.0}),
    ],
)
def test_overlapping_requests_with_other_settings_keep_their_own(worker, first, second):
    gen, engines = worker
    queues = enqueue(gen, 1, **first), enqueue(gen, 2, **second)
    with running(gen):
        assert [drain(queue) for queue in queues] == [(3, None)] * 2
    assert len(engines) == 2
    for engine, settings in zip(engines, (first, second)):
        assert is_greedy(engine) == (settings["temperature"] == 0)
        assert temperature(engine) == settings["temperature"]
        assert engine.kwargs["greedy_sampling"] == (settings["temperature"] == 0)
        assert engine.kwargs["compute_logprobs"] == settings.get("logprobs", False)
        assert len(engine.rows) == 1 and engine.closed


@pytest.mark.parametrize("seeds", [(None, None), (7, 7), (7, 8), (None, 8)])
@pytest.mark.parametrize("heat", [0.0, 0.7])
def test_equal_settings_share_one_batch_and_keep_their_seeds(worker, heat, seeds):
    gen, engines = worker
    queues = [
        enqueue(gen, i, temperature=heat, seed=seed) for i, seed in enumerate(seeds)
    ]
    with running(gen):
        assert [drain(queue) for queue in queues] == [(3, None)] * 2
    (engine,) = engines
    assert engine.shared == [[0, 1]] * 3  # Every step decodes both rows together.
    assert [row["seed"] for row in engine.rows.values()] == [
        generation.DEFAULT_SEED if seed is None else seed for seed in seeds
    ]


def test_max_num_seqs_counts_every_batch(worker, monkeypatch):
    monkeypatch.setenv("MLX_VLM_MAX_NUM_SEQS", "2")
    gen, engines = worker
    live = []
    step = gen._step

    def watch(*args, **kwargs):
        live.append(sum(len(engine.active) for engine in engines))
        return step(*args, **kwargs)

    gen._step = watch
    queues = [enqueue(gen, i, temperature=i / 10) for i in range(4)]
    with running(gen):
        assert [drain(queue) for queue in queues] == [(3, None)] * 4
    assert len(engines) == 4 and max(live) == 2


def test_a_failed_batch_leaves_other_settings_running(worker, monkeypatch):
    gen, engines = worker
    decode = Engine.decode_step

    def fail(engine):
        if temperature(engine):
            raise RuntimeError("[METAL] Insufficient Memory")
        return decode(engine)

    monkeypatch.setattr(Engine, "decode_step", fail)
    sampled = enqueue(gen, 1, temperature=0.7)
    greedy = enqueue(gen, 2, temperature=0.0)
    with running(gen):
        assert "Insufficient Memory" in str(drain(sampled)[1])
        assert drain(greedy) == (3, None)


def test_a_request_that_cannot_start_leaves_its_peers_running(worker):
    gen, engines = worker
    embed = gen._gpu_embed

    def fail(raw, images=None, apc_semantic_hash=None):
        if raw["request_id"] == 2:
            raise ValueError("bad image")
        return embed(raw, images, apc_semantic_hash)

    gen._gpu_embed = fail
    queues = [enqueue(gen, i, temperature=0.7) for i in (1, 2, 3)]
    with running(gen):
        results = [drain(queue) for queue in queues]
    assert results[0] == results[2] == (3, None)
    assert "bad image" in str(results[1][1])
    assert len(engines) == 1 and engines[0].closed


def test_a_failed_drain_before_an_image_ends_only_that_batch(worker, monkeypatch):
    """The image request waits for the text prompts of its own batch only."""
    gen, engines = worker

    def embed(raw, images=None, apc_semantic_hash=None):
        extra = {"inputs_embeds": mx.zeros((1, 1, 1))} if raw["request_id"] == 2 else {}
        return mx.array([[raw["request_id"]]], dtype=mx.int32), extra

    def flush(engine, active):
        raise RuntimeError("prefill failed")

    gen._gpu_embed, gen._flush = embed, flush
    monkeypatch.setattr(
        Engine,
        "unprocessed_prompts",
        property(lambda self: [(0, 0, 0, None)] if self.active else []),
    )
    decode = Engine.decode_step
    late = []

    def arrive(engine):
        if not late:  # The unrelated batch is in its first step.
            late.extend(enqueue(gen, i, temperature=0.7) for i in (1, 2))
        return decode(engine)

    monkeypatch.setattr(Engine, "decode_step", arrive)
    other = enqueue(gen, 3, temperature=0.0)
    with running(gen):
        assert drain(other) == (3, None)
        for queue in late:
            assert "prefill failed" in str(drain(queue)[1])


def test_a_cached_request_error_leaves_an_unrelated_batch_running(worker):
    gen, engines = worker

    def fail(**kwargs):
        raise RuntimeError("cleanup failed")

    gen._process_cached_request = fail
    ordinary = enqueue(gen, 1, temperature=0.7)
    cached = enqueue(gen, 2, temperature=0.7, cache=object())
    with running(gen):
        assert drain(ordinary) == (3, None)
        assert "cleanup failed" in str(drain(cached)[1])


@pytest.mark.parametrize("resumable", [False, True])
def test_a_row_that_fails_after_insertion_does_not_stay(worker, monkeypatch, resumable):
    gen, engines = worker
    emit = gen._emit_prompt_progress
    calls = []

    def fail(info, *args, **kwargs):
        calls.append(info)
        if len(calls) == 2:
            raise RuntimeError("progress failed")
        return emit(info, *args, **kwargs)

    monkeypatch.setattr(gen, "_emit_prompt_progress", fail)
    made = [sessions.InferenceSession() if resumable else None for _ in range(2)]
    queues = [
        enqueue(gen, i, temperature=0.7, seed=1, session=session)
        for i, session in enumerate(made)
    ]
    with running(gen):
        if resumable:
            assert len(list(made[0].reader(timeout=5))) == 3
            with pytest.raises(ValueError, match="progress failed"):
                list(made[1].reader(timeout=5))
        else:
            assert drain(queues[0]) == (3, None)
            assert "progress failed" in str(drain(queues[1])[1])
    (engine,) = engines
    assert engine.shared == [[0]] * 3  # The failed row is never decoded.


@pytest.mark.parametrize("value", ["1GiB", ""])
def test_a_malformed_continuation_budget_does_not_stop_the_worker(
    worker, monkeypatch, caplog, value
):
    generation._parse_continuation_cache_bytes.cache_clear()
    monkeypatch.setenv("MLX_VLM_CONTINUATION_CACHE_BYTES", value)
    gen, engines = worker
    session = sessions.InferenceSession()
    enqueue(gen, 1, temperature=0.7, session=session)
    ordinary = enqueue(gen, 2, temperature=0.0)
    with caplog.at_level(logging.WARNING), running(gen):
        assert len(list(session.reader(timeout=5))) == 3
        assert drain(ordinary) == (3, None)
    warnings = [r for r in caplog.records if "CONTINUATION_CACHE_BYTES" in r.message]
    assert len(warnings) == 1
    assert generation.get_continuation_cache_bytes() == 1024**3


class NeverStop:
    def add_eos_token_ids(self, tokens):
        pass

    def __call__(self, token):
        return False


@pytest.fixture(scope="module")
def lm():
    from test_mtp_exactness import hybrid_lm

    return hybrid_lm(logit_scale=4.0)


@pytest.fixture
def real_worker(monkeypatch, lm):
    """A worker with a small real model; ``answer`` serves prompts of token ids."""
    monkeypatch.setattr(
        generation, "make_streaming_detokenizer", lambda _: _Detokenizer()
    )

    def make(prompts):
        gen = _generator()

        def initialize():
            gen.model, gen.config = NS(language_model=lm), NS()
            gen.tokenizer = NS(stopping_criteria=NeverStop())
            gen.processor = NS(tokenizer=gen.tokenizer)

        def embed(raw, images=None, apc_semantic_hash=None):
            ids = mx.array([prompts[raw["request_id"]]], dtype=mx.int32)
            return ids, {"inputs_embeds": lm.model.embed_tokens(ids)}

        gen._initialize_model, gen._gpu_embed = initialize, embed
        return gen

    return make


def during_decode(monkeypatch, arrivals):
    """Run ``arrivals[n]()`` on the worker right before decode step ``n``, so that a
    late request always meets a batch that is running."""
    steps = []
    decode = ar.GenerationBatch.next

    def decoded(batch):
        if len(batch):
            steps.append(batch.uids[0])
            if len(steps) in arrivals:
                arrivals.pop(len(steps))()
        return decode(batch)

    monkeypatch.setattr(ar.GenerationBatch, "next", decoded)


def tokens_of(queue):
    found = []
    while (item := queue.get(timeout=60)) is not None:
        assert not isinstance(item, BaseException), item
        if getattr(item, "token_count", 0):
            found.append(int(item.token))
    return found


SETTINGS = [
    {"temperature": 0.0},
    {"temperature": 0.8, "seed": 1},
    {"temperature": 0.8, "seed": 2},
    {"temperature": 0.8, "top_k": 3, "seed": 1},
    {"temperature": 0.0, "logprobs": True},
]


@pytest.mark.parametrize("late", [False, True])
def test_a_real_model_answers_as_if_each_request_were_alone(
    real_worker, monkeypatch, late
):
    """Mixed settings and chunked prompts; ``late`` ones arrive during a decode."""
    monkeypatch.setenv("PREFILL_STEP_SIZE", "4")
    prompts = [[(i * 5 + j * 3) % 13 + 1 for j in range(11 + i)] for i in range(5)]
    prompts[2] = prompts[1]  # Only the seed tells these two apart.

    def answers(indices):
        gen = real_worker(prompts)
        indices, queues = list(indices), []

        def send(i):
            queues.append(enqueue(gen, i, tokens=60, **SETTINGS[i]))

        send(indices[0])
        with monkeypatch.context() as patch:
            if late:
                arrivals = {
                    3 * n: functools.partial(send, i)
                    for n, i in enumerate(indices[1:], 1)
                }
                during_decode(patch, arrivals)
            else:
                for i in indices[1:]:
                    send(i)
            with running(gen):
                found = [tokens_of(queues[0])]
                assert len(queues) == len(indices)  # All arrived while it ran.
                return found + [tokens_of(queue) for queue in queues[1:]]

    alone = [answers([i])[0] for i in range(5)]
    assert all(len(tokens) == 60 for tokens in alone) and alone[1] != alone[2]
    assert answers(range(5)) == alone
    assert answers(reversed(range(5))) == alone[::-1]


def test_batches_share_the_prefill_limits_of_one_engine(real_worker, monkeypatch):
    """One prompt is read at a time, in small chunks while any batch decodes, and
    reading it never stops the others."""
    monkeypatch.setenv("PREFILL_STEP_SIZE", "600")
    prompts = [[1, 2, 3], [j % 13 + 1 for j in range(900)], [5] * 900]
    events, others = [], []
    advance = ar.BatchGenerator._advance_prompt_batch

    def advanced(engine):
        batch = engine._prompt_batch
        uid = batch.uids[0]
        result = advance(engine)
        events.append(("read", uid, batch.prefill_step_size))
        return result

    def arrive():
        others.extend(enqueue(gen, i, tokens=2, temperature=i / 2) for i in (1, 2))

    monkeypatch.setattr(ar.BatchGenerator, "_advance_prompt_batch", advanced)
    during_decode(monkeypatch, {2: arrive})
    decode = ar.GenerationBatch.next

    def decoded(batch):
        if len(batch):
            events.append(("decode", batch.uids[0], None))
        return decode(batch)

    monkeypatch.setattr(ar.GenerationBatch, "next", decoded)
    gen = real_worker(prompts)
    first = enqueue(gen, 0, tokens=40, temperature=0.0)
    with running(gen):
        assert len(tokens_of(first)) == 40
        assert [len(tokens_of(queue)) for queue in others] == [2, 2]
    reads = [(uid, size) for kind, uid, size in events if kind == "read" and uid]
    assert reads == sorted(reads) and len({uid for uid, _ in reads}) == 2
    assert {size for _, size in reads} == {256}
    second = [i for i, event in enumerate(events) if event[:2] == ("read", 1)]
    between = events[second[0] : second[-1]]
    assert between.count(("decode", 0, None)) >= len(second) - 1


def engine_with(batch=(), prompt=None, peers=()):
    engine = ar.BatchGenerator.__new__(ar.BatchGenerator)
    engine._generation_batch, engine._prompt_batch = batch, prompt
    engine.peers, engine.prefill_step_size = peers, 600
    engine._unprocessed_sequences = []
    engine.close = lambda: None  # There is nothing to release.
    return engine


class Decoding(list):
    def __init__(self, speculative, can_extend=False):
        super().__init__([1])
        self.uids = [1]
        self.is_speculative, self.can_extend = speculative, can_extend


@pytest.mark.parametrize(
    "peer,blocked,speculates,chunk",
    [
        (engine_with(), False, True, 600),
        (engine_with(prompt=object()), True, True, 600),
        (engine_with(Decoding(False)), False, False, 256),
        # DFlash and Eagle3 rounds keep state on the drafter or the model.
        (engine_with(Decoding(True)), True, True, 256),
        (engine_with(Decoding(True, can_extend=True)), False, True, 256),
    ],
)
def test_an_engine_follows_the_rules_of_the_batches_beside_it(
    peer, blocked, speculates, chunk
):
    engine = engine_with(peers=(peer,))
    assert engine._prefill_blocked() is blocked
    assert engine._speculation_allowed() is speculates
    assert engine._prefill_chunk_size(1) == chunk
    # A batch that is decoding decides for its own rows, which must stay mergeable.
    for speculative in (False, True):
        own = engine_with(Decoding(speculative, can_extend=True), peers=(peer,))
        assert own._speculation_allowed() is speculative


def test_a_prompt_waits_for_memory_that_another_batch_holds(real_worker, monkeypatch):
    """Only a prompt that does not fit alone is refused."""
    refused = []

    def admit(engine, sequences):
        if engine._peer_batches():
            refused.append(sequences[0][0])
            return [], None
        return sequences, None

    monkeypatch.setattr(ar.BatchGenerator, "_admit_prefill", admit)
    gen = real_worker([[1, 2, 3], [4, 5, 6]])
    second = []
    during_decode(
        monkeypatch,
        {2: lambda: second.append(enqueue(gen, 1, tokens=5, temperature=0.5))},
    )
    first = enqueue(gen, 0, tokens=40, temperature=0.0)
    with running(gen):
        assert len(tokens_of(first)) == 40 and len(tokens_of(second[0])) == 5
    assert refused  # Asked again when the rows beside it change, not on every step.
    assert len(refused) <= 2


def test_prompts_start_in_arrival_order_across_batches(real_worker, monkeypatch):
    """A steady flow into the first batch cannot overtake another batch's prompt."""
    held, order, late = [False], [], []
    blocked = ar.BatchGenerator._prefill_blocked
    monkeypatch.setattr(
        ar.BatchGenerator, "_prefill_blocked", lambda e: held[0] or blocked(e)
    )
    advance = ar.BatchGenerator._advance_prompt_batch

    def advanced(engine):
        order.extend(engine._prompt_batch.uids)
        return advance(engine)

    monkeypatch.setattr(ar.BatchGenerator, "_advance_prompt_batch", advanced)
    gen = real_worker([[1, 2, 3]] * 4)

    def arrive():
        held[0] = True  # As while a batch speculates, until all of them wait.
        for i, heat in ((1, 0.5), (2, 0.0), (3, 0.7)):
            late.append(enqueue(gen, i, tokens=3, temperature=heat))

    during_decode(monkeypatch, {2: arrive})
    collect = gen._collect_pending_requests

    def release(**kwargs):
        held[0] = held[0] and gen._next_request_uid < 4
        return collect(**kwargs)

    gen._collect_pending_requests = release
    first = enqueue(gen, 0, tokens=30, temperature=0.0)
    with running(gen):
        assert len(tokens_of(first)) == 30
        assert [len(tokens_of(queue)) for queue in late] == [3] * 3
    assert list(dict.fromkeys(order)) == [0, 1, 2, 3]


def test_the_decode_limit_counts_every_batch():
    peers = (engine_with(Decoding(False)), engine_with(Decoding(False)))
    engine = engine_with(peers=peers)
    engine._unprocessed_sequences = [(9, [1], 1, None, None, None, None)]
    engine.completion_batch_size = 2
    assert engine._prefill_step() == [] and engine._unprocessed_sequences


def test_a_prompt_that_waits_for_memory_does_not_let_younger_ones_pass(monkeypatch):
    """The oldest prompt here does not fit yet. The younger ones may start only if they
    are older than the prompt that waits beside this engine."""
    asked = []

    def admit(engine, sequences):
        asked.append([s[0] for s in sequences])
        return [], None

    monkeypatch.setattr(ar.BatchGenerator, "_admit_prefill", admit)

    def prompts(*uids):
        return [(uid, [1], 1, None, None, None, None) for uid in uids]

    peer = engine_with(Decoding(False))
    engine = engine_with(peers=(peer,))
    engine.completion_batch_size = engine.prefill_batch_size = 8
    engine._unprocessed_sequences = prompts(3, 4, 6, 7)
    peer._unprocessed_sequences = prompts(5)
    assert engine._prefill_step() == [] and asked == [[3, 4]]
    engine._unprocessed_sequences += prompts(8)  # More of the steady flow.
    assert engine._prefill_step() == [] and asked == [[3, 4]]
    peer._unprocessed_sequences = []
    assert engine._prefill_step() == [] and asked[1:] == [[3, 4, 6, 7, 8]]


def test_ordinary_batches_are_not_searched_for_paused_rows(worker, monkeypatch):
    gen, _ = worker
    calls = []
    schedule = gen._schedule_continuations
    gen._schedule_continuations = lambda *args: (calls.append(1), schedule(*args))[1]
    queue = enqueue(gen, 1, temperature=0.0)
    with running(gen):
        assert drain(queue) == (3, None)
        assert not calls
        session = sessions.InferenceSession()
        enqueue(gen, 2, temperature=0.0, session=session)
        assert len(list(session.reader(timeout=5))) == 3
    assert calls


@pytest.mark.parametrize("order", [("session", "ordinary"), ("ordinary", "session")])
def test_ordinary_batches_step_before_continuations(worker, order):
    gen, engines = worker
    stepped = []
    step = gen._step
    gen._step = lambda engine, *args: (stepped.append(engine), step(engine, *args))[1]
    session = sessions.InferenceSession()
    for kind in order:
        if kind == "session":
            enqueue(gen, 0, temperature=0.3, session=session)
        else:
            queue = enqueue(gen, 1, temperature=0.3)
    with running(gen):
        assert drain(queue) == (3, None)
        assert len(list(session.reader(timeout=5))) == 3
    ordinary = engines[order.index("ordinary")]
    assert stepped[0] is ordinary


def test_a_row_is_complete_for_the_scheduler_from_its_insertion(worker, monkeypatch):
    """A distributed pass reads the request id before it reports a failed start."""
    gen, _ = worker
    gen._initialize_model()

    def fail(_):
        raise RuntimeError("no detokenizer")

    monkeypatch.setattr(generation, "make_streaming_detokenizer", fail)
    enqueue(gen, 1, temperature=0.0)
    active = {}
    with pytest.raises(RuntimeError, match="no detokenizer"):
        gen._start_batch_request(gen.requests.get(), None, active)
    (info,) = active.values()
    assert info["request_id"]


def test_only_ordinary_batches_limit_each_other_and_only_for_a_step(worker):
    gen, engines = worker
    seen = []
    step = gen._step

    def watch(engine, active, *args):
        seen.append((engine, engine.peers))
        return step(engine, active, *args)

    gen._step = watch
    session = sessions.InferenceSession()
    enqueue(gen, 0, temperature=0.3, session=session)
    queues = [enqueue(gen, i, temperature=i / 2) for i in (1, 2)]
    with running(gen):
        assert [drain(queue) for queue in queues] == [(3, None)] * 2
        assert len(list(session.reader(timeout=5))) == 3
    resumable, *ordinary = engines
    peers = {id(engine): set() for engine in engines}
    for engine, others in seen:
        peers[id(engine)].update(map(id, others))
    assert peers[id(resumable)] == set()
    assert peers[id(ordinary[0])] == {id(ordinary[1])}
    assert all(engine.peers == () for engine in engines)


def test_continuation_budget_values(monkeypatch):
    for value, expected in (("0", 0), ("-5", 0), ("4096", 4096)):
        monkeypatch.setenv("MLX_VLM_CONTINUATION_CACHE_BYTES", value)
        assert generation.get_continuation_cache_bytes() == expected
    monkeypatch.delenv("MLX_VLM_CONTINUATION_CACHE_BYTES")
    assert generation.get_continuation_cache_bytes() == 1024**3
