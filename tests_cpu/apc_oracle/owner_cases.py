"""Directed serial-worker ownership tests with a deterministic token transition."""

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event, current_thread
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_vlm import apc, apc_adapters
from mlx_vlm.generate import dispatch
from mlx_vlm.models import cache
from mlx_vlm.server import generation, session_manager

OWNER = "local-owner"
BASE = tuple(range(11, 28))


def checksum(tokens):
    value = 0
    for token in tokens:
        value = (value * 31 + token) % 997
    return value


def sample(tokens):
    return 1000 + checksum(tokens)


@dataclass
class Forward:
    prefix: tuple
    recurrent: tuple
    suffix: tuple
    writable: object


class Detokenizer:
    last_segment = ""

    def add_token(self, token, **kwargs):
        self.last_segment = str(token)

    def finalize(self):
        self.last_segment = ""


class Worker:
    """Only tokenization, model loading and the token transition are synthetic."""

    def __init__(self, patch):
        for name, value in {
            "APC_ENABLED": "1",
            "MLX_VLM_SERIAL_TEXT_APC": "1",
            "APC_DEFAULT_TENANT": OWNER,
            "APC_EXACT_MIN_TOKENS": "2",
            "APC_CHECKPOINT_ENTRIES": "2",
            "APC_CHECKPOINT_INTERVAL_TOKENS": "8",
            "APC_CHECKPOINT_GUARD_TOKENS": "1",
            "KV_PREALLOC_TOKENS": "0",
            "MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER": "0",
        }.items():
            patch.setenv(name, value)
        self.manager = apc.APCManager(num_blocks=8, block_size=2)
        patch.setattr(self.manager, "_memory_headroom", lambda: 8 << 30)
        self.forwards = []
        self.pause_prompt = None
        self.unconsumed_final = False
        self.paused = Event()
        self.release = Event()
        self.closed = []
        self.floor = 32
        model = SimpleNamespace(
            config=SimpleNamespace(model_type="oracle", image_token_id=444),
            language_model=SimpleNamespace(
                make_cache=lambda: [
                    cache.PreallocKVCache(prealloc_tokens=self.floor),
                    cache.ArraysCache(1),
                ]
            ),
        )
        processor = SimpleNamespace(stopping_criteria=lambda token: False)

        def prepare(processor, images=None, prompts="", **kwargs):
            inputs = {"input_ids": mx.array([[int(i) for i in prompts.split()]])}
            if images:
                inputs["pixel_values"] = mx.array([[int(images[0])]])
            return inputs

        patch.setattr(
            generation,
            "load_model_resources",
            lambda *a, **kw: (model, processor, model.config),
        )
        patch.setattr(generation, "resolve_eos_token_ids", lambda *a: ())
        patch.setattr(
            generation, "prewarm_special_token_encodes", lambda tokenizer: None
        )
        patch.setattr(
            generation, "_apply_attention_policy_from_env", lambda model: None
        )
        patch.setattr(generation, "prepare_inputs", prepare)
        patch.setattr(dispatch, "prepare_inputs", prepare)
        patch.setattr(dispatch, "should_add_special_tokens", lambda *a: False)
        patch.setattr(dispatch, "make_streaming_detokenizer", lambda _: Detokenizer())
        patch.setattr(generation, "get_token_queue_timeout", lambda: 5.0)
        patch.setattr(generation, "clamp_temperature", lambda x: x)
        patch.setattr(generation, "_apply_generation_budget", lambda *a: None)
        patch.setattr(dispatch, "generate_step", self.forward)
        # Configure and restore the session-count policy just as the server CLI does.
        patch.setattr(session_manager, "_session_cache_max", 8)
        session_manager.clear_session_caches()
        self.server = generation.ResponseGenerator(
            "synthetic", apc_manager=self.manager, draft_loader=None
        )
        self.server.wait_until_ready(timeout=5)

    def close(self):
        self.release.set()
        self.server.stop_and_join()
        session_manager.clear_session_caches()
        assert not self.server._thread.is_alive()

    def forward(self, ids, model, pixels, mask, *, prompt_cache, max_tokens, **kwargs):
        kv, recurrent = prompt_cache
        prefix = tuple(kv.state[0].reshape(-1).tolist()) if kv.offset else ()
        recurrent_start = (
            tuple(recurrent[0].reshape(-1).tolist()) if recurrent[0] is not None else ()
        )
        suffix = tuple(ids.reshape(-1).tolist())
        self.forwards.append(Forward(prefix, recurrent_start, suffix, kv))
        # The recurrent layer records every transition's checksum. Replacing its
        # array (as MLX does) makes an offset and a state corruption distinguishable.
        history = list(recurrent_start)

        def consume(token):
            arr = mx.array([[[[token]]]], dtype=mx.int32)
            kv.update_and_fetch(arr, arr)
            previous = history[-1] if history else 0
            history.append((previous * 31 + token) % 997)
            recurrent[0] = mx.array([history], dtype=mx.int32)

        for count, token in enumerate(suffix, 1):
            consume(token)
            if count in (kwargs.get("prompt_cache_checkpoint_lengths") or ()):
                kwargs["prompt_cache_checkpoint"](count, prompt_cache)
        produced = []
        try:
            for n in range(max_tokens):
                token = 1000 + history[-1]
                if not self.unconsumed_final or n + 1 < max_tokens:
                    consume(token)  # legacy AR computes next logits before yielding
                produced.append(token)
                if n == 1 and prefix + suffix == self.pause_prompt:
                    self.paused.set()
                    assert self.release.wait(5), "caller did not release serial worker"
                yield token, None
        finally:
            self.closed.append((prefix + suffix, tuple(produced), current_thread()))

    def submit(self, tokens, chat, tenant=OWNER, count=1, images=None, server=None):
        prompt = " ".join(map(str, tokens))
        raw = SimpleNamespace(headers={"x-apc-tenant": tenant} if tenant else {})
        parsed = SimpleNamespace(
            chat_id=chat, messages=[{"role": "user", "content": prompt}]
        )
        _, state, _ = session_manager._resolve_session(raw, parsed)
        args = generation.GenerationArguments(max_tokens=count, tenant_id=tenant)
        return (server or self.server).generate(
            prompt, images=images, args=args, prompt_cache_state=state
        )

    def send(self, tokens, chat, *, boundary=None, **kwargs):
        _, output = self.submit(tokens, chat, **kwargs)
        chunks = list(output)
        call = self.forwards[-1]
        assert chunks[-1].finish_reason == "length"
        # Verify the content and boundary of both real layer objects BEFORE replay.
        length = len(call.prefix)
        assert call.prefix == tuple(tokens[:length])
        assert call.recurrent == tuple(
            checksum(tokens[:i]) for i in range(1, length + 1)
        )
        assert call.suffix == tuple(tokens[length:])
        assert chunks[-1].cached_tokens == length
        assert chunks[0].token == sample(tokens)
        if boundary is not None:
            assert length == boundary, f"restored {length}, expected {boundary}"
        return call


@pytest.fixture
def worker(monkeypatch):
    host = Worker(monkeypatch)
    try:
        yield host
    finally:
        host.close()


def test_cold_then_cross_id_guard_replay_and_disjoint_miss(worker):
    worker.send(BASE, None, boundary=0)
    for chat in ("explicit-A", "explicit-B", None):
        worker.send(BASE, chat, boundary=16)
    worker.send(tuple(range(90, 107)), "explicit-B", boundary=0)


def test_longer_apc_wins_over_positive_live(worker):
    short = BASE[:7]
    live_tokens = short + (sample(short),)
    target = live_tokens + BASE[8:]
    worker.send(target, "publisher", boundary=0)
    worker.send(short, "continuing", boundary=0)
    worker.send(target[:16] + (201,), "continuing", boundary=16)


@pytest.mark.parametrize("tie", [False, True], ids=["live-longer", "tie"])
def test_exclusive_live_wins_without_restore_or_eviction(worker, monkeypatch, tie):
    short = BASE[:7]
    live_tokens = short + (sample(short),)
    published = live_tokens + (501,) if tie else live_tokens[:5] + (501,)
    worker.send(published, "publisher", boundary=0)
    live = worker.send(short, "continuing")
    before = worker.manager.stats_snapshot()
    # Watch physical tensor creation/copy until the first forward. Input
    # tokenization itself creates a small array and is outside this measurement.
    allocated = []
    prior_calls = len(worker.forwards)

    def observe(name, operation):
        def traced(*args, **kwargs):
            if len(worker.forwards) == prior_calls:
                allocated.append(name)
            return operation(*args, **kwargs)

        return traced

    for name in ("zeros", "take", "contiguous", "concatenate"):
        monkeypatch.setattr(mx, name, observe(name, getattr(mx, name)))
    call = worker.send(live_tokens + (330,), "continuing", boundary=8)
    assert call.writable is live.writable
    assert allocated == []
    after = worker.manager.stats_snapshot()
    assert after["memory_evictions"] == before["memory_evictions"]
    assert after["restored_tokens"] == before["restored_tokens"]


def test_warm_extension_publishes_for_other_id_after_live_retirement(worker):
    worker.send(BASE, "first", boundary=0)
    extension = BASE + (71, 72, 73, 74)
    worker.send(extension, "second", boundary=16)
    # Disjoint replacement retires this ID's live state; keep it below storage floor.
    worker.send((880,), "second", boundary=0)
    worker.send(extension[:20] + (75,), "third", boundary=20)


@pytest.mark.parametrize("affordable", [8, 0], ids=["shorter", "cold"])
def test_restore_pressure_tries_affordable_boundary(worker, monkeypatch, affordable):
    worker.send(BASE, "publisher", boundary=0)
    target = BASE + (773,)
    # The recorded two-layer geometry at this request length needs 4416
    # bytes for the 16-token restore, 4256 for 8, and 4240 for cold.
    if hasattr(worker.manager.memory_plan, "serial_bytes"):
        ceiling = 4256 if affordable else 4240
    else:
        # The old allocator charges a detached restore with a smaller staging
        # allowance. Calibrate its budget against the actual stored layer rows.
        costs = {
            len(e.token_ids): worker.manager.memory_plan.restore_bytes(
                e.prompt_cache, len(e.token_ids), len(target)
            )
            for e in worker.manager._exact_cache.values()
        }
        assert costs[8] < costs[16]
        ceiling = costs[8] if affordable else costs[8] - 1
    print(
        f"restore pressure: required boundary={affordable} headroom above reserve={ceiling}"
    )
    attempts = []
    clone = apc_adapters.clone_cache_entry

    def observe_clone(source, **kwargs):
        if (
            isinstance(source, cache.PreallocKVCache)
            and kwargs.get("min_capacity_tokens") is not None
        ):
            attempts.append(source.offset)
        return clone(source, **kwargs)

    monkeypatch.setattr(apc_adapters, "clone_cache_entry", observe_clone)
    monkeypatch.setattr(
        worker.manager,
        "_memory_headroom",
        lambda: worker.manager.memory_reserve_bytes + ceiling,
    )
    worker.send(target, "new-owner", boundary=affordable)
    assert 16 not in attempts, "allocated the over-budget restore"


def test_edit_restores_actual_recurrent_offset_and_replays_gap(worker):
    worker.send(BASE, "same-id", boundary=0)
    # LCP is 13, but layer 2 has complete restorable checkpoints only at 8 and 16.
    edit = BASE[:13] + (919, 920)
    worker.send(edit, "same-id", boundary=8)


@pytest.mark.parametrize(
    "scenario", ["foreign-tenant", "unscoped", "media", "kv-policy"]
)
def test_incompatible_requests_cannot_reuse_same_id_state(
    worker, monkeypatch, scenario
):
    tokens = ((444,) + BASE[1:]) if scenario == "media" else BASE
    first = {"images": ["11"]} if scenario == "media" else {}
    worker.send(tokens, "same-id", boundary=0, **first)
    second = {}
    if scenario == "foreign-tenant":
        second["tenant"] = "other-principal"
    elif scenario == "unscoped":
        monkeypatch.delenv("APC_DEFAULT_TENANT")
        second["tenant"] = None
    elif scenario == "media":
        second["images"] = ["22"]
    else:
        worker.server.kv_bits = 4
    worker.send(tokens + (sample(tokens), 305), "same-id", boundary=0, **second)


def test_snapshot_publication_is_bounded_at_each_request(worker):
    # Two entries, KV K/V each int32, one int32 recurrent element per position.
    # Resident checkpoints should retain only logical rows even though live KV
    # preallocates 32 entries. Changing the first token excludes every prior row.
    for base in (50, 100, 150, 200):
        tokens = tuple(range(base, base + 25))
        before = worker.manager.stats_snapshot()["exact_stores"]
        worker.send(tokens, str(base), boundary=0)
        stats = worker.manager.stats_snapshot()
        assert 1 <= stats["exact_stores"] - before <= 2
        assert 0 < stats["exact_resident_bytes"] <= 2 * len(tokens) * 12


def test_alternating_divergent_children_keep_independent_state(worker):
    worker.send(BASE, "root", boundary=0)
    left, right = BASE[:16] + (251,), BASE[:16] + (252,)
    left_call = worker.send(left, "left", boundary=16)
    left_contents = left_call.writable.state[0].reshape(-1).tolist()
    right_call = worker.send(right, "right", boundary=16)
    assert left_call.writable is not right_call.writable
    assert left_call.writable.state[0].reshape(-1).tolist() == left_contents
    survivor = worker.send(right + (sample(right), 777), "right", boundary=18)
    assert survivor.writable is right_call.writable
    replay = worker.send(left + (sample(left), 779), "left")
    assert len(replay.prefix) >= 16


@pytest.mark.parametrize(
    "sibling_chat", ["right", "left"], ids=["distinct-id", "overlapping-id"]
)
def test_serial_cancel_is_consumed_before_queued_sibling_runs(worker, sibling_chat):

    worker.send(BASE, "root", boundary=0)
    left, right = BASE[:16] + (251,), BASE[:16] + (252,)
    worker.pause_prompt = left
    ctx, output = worker.submit(left, "left", count=5)
    assert next(output).token == sample(left)
    assert worker.paused.wait(5)
    # A visible queued arrival before cancellation, without sleep/poll races.
    arrived = Event()
    put = worker.server.requests.put

    def record_arrival(item, *args, **kwargs):
        put(item, *args, **kwargs)
        arrived.set()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(worker.server.requests, "put", record_arrival)
        with ThreadPoolExecutor(max_workers=1) as pool:
            sibling = pool.submit(worker.send, right, sibling_chat, boundary=16)
            try:
                assert arrived.wait(5)
                output.close()
            finally:
                worker.release.set()
            # The same request's output queue receives the worker's termination
            # sentinel. Closing _TokenIterator alone cannot satisfy these checks.
            assert list(output) == []
            survived = sibling.result(timeout=5)
    assert ctx.uid == output._uid
    assert any(
        p == left and len(produced) == 2 and thread is worker.server._thread
        for p, produced, thread in worker.closed
    )
    continued = worker.send(right + (sample(right), 730), sibling_chat, boundary=18)
    assert continued.writable is survived.writable
    visible = left + (sample(left), 620)
    worker.send(visible, "resubmitted")


def test_full_prefill_control_with_apc_disabled(worker, monkeypatch):
    monkeypatch.setenv("MLX_VLM_SERIAL_TEXT_APC", "0")
    worker.send(BASE, "one", boundary=0)
    worker.send(BASE, "two", boundary=0)
    assert worker.manager.stats_snapshot()["exact_stores"] == 0


def test_sampled_but_unconsumed_token_is_replayed(worker):
    worker.unconsumed_final = True
    worker.send(BASE, "chat", boundary=0)
    visible = BASE + (sample(BASE),)
    worker.send(visible + (732,), "chat", boundary=len(BASE))


def test_rejected_longer_apc_preserves_affordable_live(worker, monkeypatch):
    short = BASE[:7]
    live_tokens = short + (sample(short),)
    target = live_tokens + BASE[8:]
    worker.send(target, "publisher", boundary=0)
    live = worker.send(short, "continuing", boundary=0)
    monkeypatch.setattr(
        worker.manager,
        "_memory_headroom",
        lambda: worker.manager.memory_reserve_bytes + 2080,
    )
    continued = worker.send(target + (305,), "continuing", boundary=8)
    assert continued.writable is live.writable


def test_foreign_request_cannot_publish_to_trusted_fresh_id(worker):
    worker.send(BASE, "foreign", tenant="other-principal", boundary=0)
    worker.send(BASE, "trusted", boundary=0)


def test_apc_beats_longer_lexical_live_match_with_earlier_recurrent_anchor(worker):
    worker.manager.checkpoint_interval_tokens = 0
    worker.manager._exact_cache_max = 4
    short = BASE[:7]
    initial_live = short + (sample(short),)
    previous = initial_live + tuple(range(30, 43))
    worker.send(previous[:16] + (900,), "publisher", boundary=0)
    worker.send(short, "live", boundary=0)
    worker.send(previous, "live")
    # Eighteen tokens match the live transcript, but its earlier completed
    # turn ended at 8. The separate publisher checkpoint at 16 is restorable.
    worker.send(previous[:18] + (901,), "live", boundary=16)


def test_evicted_recurrent_history_cannot_be_revived_by_old_chat_id(
    worker, monkeypatch
):
    short = BASE[:7]
    history = short + (sample(short),)
    worker.send(short, "owner", boundary=0)
    worker.send(history + tuple(range(50, 62)), "owner", boundary=8)
    # The live recurrent accumulator is now past 8 and cannot be sliced.
    # Replace both APC entries using disjoint content. Deny publication for
    # the control probe so it cannot warm the subsequent same-ID probe.
    worker.send(tuple(range(100, 117)), "evict", boundary=0)
    edit = history + (404,)
    with monkeypatch.context() as control:
        control.setattr(worker.manager, "store_exact_cache", lambda *a, **kw: False)
        worker.send(edit, "stranger", boundary=0)
    worker.send(edit, "owner", boundary=0)


@pytest.mark.parametrize("next_token", [BASE[-1], 390], ids=["repeat", "sibling"])
def test_guard_survives_warm_retirement_then_extension_is_published(worker, next_token):
    worker.send(BASE, "seed", boundary=0)
    worker.send(BASE, "repeat-one", boundary=16)
    branch = BASE[:16] + (next_token,)
    worker.send(branch, "repeat-or-sibling", boundary=16)
    extended = branch + (503, 504, 505, 506)
    # The live path may also have consumed the matching response token.
    resumed = worker.send(extended, "extend")
    assert len(resumed.prefix) >= 16
    worker.send((901,), "extend", boundary=0)
    worker.send(extended[:-1] + (802,), "after-retirement", boundary=20)


def test_post_release_credit_keeps_affordable_exclusive_live(worker, monkeypatch):
    short = BASE[:7]
    target = short + (sample(short),) + BASE[8:]
    worker.send(target, "publisher", boundary=0)
    live = worker.send(short, "active", boundary=0)
    # Frozen two-layer trace: live requires 2080, longer restore 4416,
    # estimated outgoing credit 2080; synchronized headroom does not rise
    # when a reference drops (the forward recorder retains the writable KV).
    monkeypatch.setattr(
        worker.manager,
        "_memory_headroom",
        lambda: worker.manager.memory_reserve_bytes + 2336,
    )
    continued = worker.send(target + (305,), "active", boundary=8)
    assert continued.writable is live.writable


@pytest.mark.parametrize("pinned", [False, True], ids=["idle", "pinned"])
def test_cold_admission_reclaims_only_idle_resident_storage(
    worker, monkeypatch, pinned
):
    manager = worker.manager
    keys = mx.ones((1, 1, 2, 1024), dtype=mx.float32)
    leases = manager.store_kv_blocks((500, 501), [keys], [keys + 1])
    assert len(leases) == 1
    del keys
    if not pinned:
        manager.release(leases)
    worker.send(BASE, "observe-layout", boundary=0)
    assert manager.memory_plan.components
    initial = manager.resident_bytes()
    # More than one entire warmed cold-prefill budget can be recovered here.
    # Sum footprint and chunk allowance independently from the selector.
    cold_bytes = sum(
        c.footprint(18, 17) + c.footprint(17) for c in manager.memory_plan.components
    )
    slab_bytes = leases[0].resident_bytes()
    assert initial >= slab_bytes
    assert 128 + (initial - slab_bytes) < cold_bytes <= 128 + slab_bytes
    print(
        f"cold pressure: resident={initial} slab={slab_bytes} required={cold_bytes} pinned={pinned}"
    )
    # Every actual eviction increases observed free bytes by exactly its
    # charged residency. An outstanding reference cannot supply this credit.
    monkeypatch.setattr(
        manager,
        "_memory_headroom",
        lambda: manager.memory_reserve_bytes + 128 + initial - manager.resident_bytes(),
    )
    target = tuple(range(71, 88))
    if pinned:
        before = len(worker.forwards)
        try:
            with pytest.raises(apc.APCAdmissionError):
                worker.send(target, "cold", boundary=0)
            assert len(worker.forwards) == before
            assert leases[0].ref_cnt == 1 and leases[0].token_ids == (500, 501)
            print(
                "Pinned cold request refused before forward; same leased block retained"
            )
        finally:
            manager.release(leases)
    worker.send(target, "cold", boundary=0)
    assert (
        manager.resident_bytes() < initial - 1024
    ), "cold prefilled without releasing the idle slab"


@pytest.mark.parametrize("room", [False, True], ids=["insufficient", "sufficient"])
def test_first_cold_full_capacity_respects_reserve_before_forward(
    worker, monkeypatch, room
):
    worker.floor = 65536
    monkeypatch.setenv("KV_PREALLOC_TOKENS", str(worker.floor))
    manager = worker.manager
    assert not manager.memory_plan.components and not worker.forwards
    # Even the first K/V pair alone needs 2 * floor * sizeof(int32).
    budget = 8 << 20 if room else 1024
    monkeypatch.setattr(
        manager, "_memory_headroom", lambda: manager.memory_reserve_bytes + budget
    )
    if room:
        call = worker.send(BASE, "first", boundary=0)
        assert call.writable.keys.shape[2] >= worker.floor
    else:
        try:
            call = worker.send(BASE, "first", boundary=0)
        except apc.APCAdmissionError:
            assert (
                not worker.forwards
            ), "admission must precede allocation and model prefill"
        else:
            pytest.fail(
                f"cold forward allocated {call.writable.nbytes} KV bytes with "
                f"{budget} bytes above reserve"
            )


@pytest.mark.parametrize("stage", ["queued", "running"])
def test_request_correlated_cancel_acknowledges_stage_and_preserves_survivor(
    worker, monkeypatch, capsys, stage
):
    worker.pause_prompt = BASE
    _, active = worker.submit(BASE, "active", count=4)
    first = next(active)
    assert first.token == sample(BASE) and worker.paused.wait(2)
    other = tuple(range(71, 88))
    arrived = Event()
    put = worker.server.requests.put

    def enqueue(item, *args, **kwargs):
        put(item, *args, **kwargs)
        arrived.set()

    monkeypatch.setattr(worker.server.requests, "put", enqueue)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(worker.submit, other, "other")
        try:
            assert arrived.wait(2)
            if stage == "queued":
                _, abandoned = waiting.result(timeout=1)
                abandoned.close()
            else:
                abandoned = active
                active.close()
        finally:
            worker.release.set()
        _, queued = waiting.result(timeout=2)
        assert list(abandoned) == []
        survivor = active if stage == "queued" else queued
        chunks = list(survivor)
        assert chunks and chunks[-1].finish_reason == "length"
        survivor_tokens = BASE if stage == "queued" else other
        emitted = ([first.token] if stage == "queued" else []) + [
            c.token for c in chunks if c.finish_reason is None
        ]
        original = worker.forwards[-1].writable
        assert len(worker.forwards) == (1 if stage == "queued" else 2)
        next_call = worker.send(
            survivor_tokens + tuple(emitted) + (990,),
            "active" if stage == "queued" else "other",
            boundary=len(survivor_tokens) + len(emitted),
        )
        assert next_call.writable is original
        ack = f"request={abandoned._uid:x} cancellation_consumed=1 stage={stage}"
        evidence = capsys.readouterr().err
        with capsys.disabled():
            print(evidence, file=sys.stderr, end="")
        assert ack in evidence


@pytest.fixture
def chat_app(worker, monkeypatch):
    from unittest.mock import Mock

    from fastapi import FastAPI

    from mlx_vlm.server import openai

    # Real FastAPI/Pydantic route, StreamingResponse, keepalives, disconnect
    # handling, iterator, worker queue and cancellation. Replace tokenizer,
    # media, thinking-format and accounting dependencies of the synthetic LM.
    async def preflight(**kwargs):
        return None

    model = worker.server.model

    def args(request, processor, tenant_id):
        return generation.GenerationArguments(
            max_tokens=request.max_tokens, tenant_id=tenant_id
        )

    monkeypatch.setattr(openai.runtime, "response_generator", worker.server)
    monkeypatch.setattr(openai.runtime, "metrics", Mock())
    monkeypatch.setattr(openai, "_preflight_stream_context_budget", preflight)
    monkeypatch.setattr(openai, "_build_gen_args", args)
    monkeypatch.setattr(openai, "_read_tenant_id", lambda req: OWNER)
    monkeypatch.setattr(
        openai,
        "get_cached_model",
        lambda *a: (model, worker.server.processor, model.config),
    )
    monkeypatch.setattr(
        openai,
        "resolve_video_inputs",
        lambda *a, **kw: SimpleNamespace(images=[], videos=[], used_fallback=False),
    )
    monkeypatch.setattr(
        openai, "_infer_tool_parser_from_processor", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        openai,
        "_prepare_chat_tool_choice",
        lambda msgs, tools, choice: (msgs, None, None),
    )
    monkeypatch.setattr(openai, "get_cache_alignment_kwargs", dict)
    monkeypatch.setattr(
        openai,
        "apply_chat_template",
        lambda proc, config, msgs, **kw: msgs[-1]["content"],
    )
    monkeypatch.setattr(openai, "_has_prefilled_opener", lambda *a: False)
    monkeypatch.setattr(openai, "_is_prompt_inside_thinking", lambda *a: False)
    monkeypatch.setattr(openai, "_is_template_thinking_asymmetric", lambda *a: False)
    monkeypatch.setattr(
        openai,
        "_resolve_streaming_thinking_format",
        lambda *a: SimpleNamespace(openers=(), closers=(), partial_buffers=()),
    )
    monkeypatch.setattr(openai, "_retention_boundary", lambda **kw: None)
    monkeypatch.setattr(
        openai,
        "_encode_retrying_on_borrow_error",
        lambda tk, text: list(map(int, text.split())),
    )
    monkeypatch.setattr(openai, "prompt_has_open_thinking", lambda *a: False)
    monkeypatch.setattr(
        openai,
        "make_response_stream_state",
        lambda *a, **kw: openai.ThinkingStreamState(False, None, None),
    )
    monkeypatch.setattr(openai, "_count_thinking_tag_tokens", lambda *a, **kw: 0)
    monkeypatch.setattr(openai, "_build_metrics_envelope", lambda **kw: {})
    app = FastAPI()
    app.post("/v1/chat/completions")(openai.chat_completions_endpoint)
    return app


def asgi_chat(app, tokens):
    """Drive a full streaming HTTP exchange without an HTTP client's body buffering."""
    import asyncio
    import json

    inbox = asyncio.Queue()
    events = []
    body = json.dumps(
        {
            "model": "synthetic",
            "stream": True,
            "max_tokens": 1,
            "chat_id": "queued",
            "messages": [{"role": "user", "content": " ".join(map(str, tokens))}],
        }
    ).encode()
    inbox.put_nowait({"type": "http.request", "body": body, "more_body": False})
    path = "/v1/chat/completions"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "http_version": "1.1",
        "server": ("localhost", 80),
        "client": ("127.0.0.1", 10000),
        "headers": [(b"content-type", b"application/json")],
    }

    async def send(event):
        events.append(event)

    return asyncio.create_task(app(scope, inbox.get, send)), inbox, events


def http_body(events):
    return b"".join(event.get("body", b"") for event in events)


def test_http_stream_reaches_serial_worker(chat_app, worker):
    import asyncio

    async def run():
        task, _, events = asgi_chat(chat_app, BASE)
        await asyncio.wait_for(task, 2)
        assert events[0]["status"] == 200
        body = http_body(events)
        assert b"[DONE]" in body and str(sample(BASE)).encode() in body, body
        assert worker.forwards[0].suffix == BASE

    asyncio.run(run())


@pytest.mark.parametrize(
    "disconnect,periods",
    [(False, 4), (True, 4), (True, 0)],
    ids=["wait-for-service", "disconnect-while-queued", "immediate-disconnect"],
)
def test_http_queue_wait_outlives_intertoken_timeout(
    chat_app, worker, monkeypatch, capsys, disconnect, periods
):
    import asyncio

    interval = 0.08
    monkeypatch.setattr(generation, "get_token_queue_timeout", lambda: interval)
    monkeypatch.setenv("MLX_VLM_STREAM_KEEPALIVE_INTERVAL", "0.02")
    worker.pause_prompt = BASE
    _, active = worker.submit(BASE, "active", count=3)
    first = next(active)
    assert worker.paused.wait(2)
    target = tuple(range(51, 68))
    arrived = Event()
    put = worker.server.requests.put

    def enqueue(item, *a, **kw):
        put(item, *a, **kw)
        arrived.set()

    monkeypatch.setattr(worker.server.requests, "put", enqueue)

    async def run():
        task, inbox, events = asgi_chat(chat_app, target)
        try:
            assert await asyncio.to_thread(arrived.wait, 2), http_body(events)
            await asyncio.sleep(periods * interval)
            pending_before_release = not task.done()
            if disconnect:
                await inbox.put({"type": "http.disconnect"})
                await asyncio.wait_for(asyncio.shield(task), 1)
        finally:
            worker.release.set()
            await asyncio.wait_for(task, 2)
        chunks = list(active)
        assert chunks[-1].finish_reason == "length"
        assert pending_before_release, http_body(events)
        assert events[0]["status"] == 200
        body = http_body(events)
        assert b'"error"' not in body, body
        if disconnect:
            # A subsequent FIFO call fences the worker's cancellation acknowledgement.
            visible = [first.token] + [
                t.token for t in chunks if t.finish_reason is None
            ]
            worker.send(
                BASE + tuple(visible) + (888,),
                "active",
                boundary=len(BASE) + len(visible),
            )
            assert (
                len(worker.forwards) == 2
                and worker.forwards[-1].writable is worker.forwards[0].writable
            )
            headers = dict(events[0]["headers"])
            assert b"x-request-id" in headers, "missing queued request identity"
            request_id = headers[b"x-request-id"].decode()
            evidence = capsys.readouterr().err
            with capsys.disabled():
                print(evidence, file=sys.stderr, end="")
            assert (
                f"request={request_id} cancellation_consumed=1 stage=queued emitted_tokens=0"
                in evidence
            )
        else:
            assert b"[DONE]" in body and str(sample(target)).encode() in body, body
            assert worker.forwards[-1].suffix == target

    asyncio.run(run())


def test_cold_disjoint_request_can_reclaim_idle_exact_checkpoints(worker, monkeypatch):
    manager = worker.manager
    worker.send(tuple(range(2000, 3025)), "publish", boundary=0)
    stats = manager.stats_snapshot()
    resident = manager.resident_bytes()
    assert resident == stats["exact_resident_bytes"] > 0
    cost = sum(
        c.footprint(18, 17) + c.footprint(17) for c in manager.memory_plan.components
    )
    assert 128 < cost <= 128 + resident
    print(f"cold exact: idle={resident} required={cost} above reserve=128")
    monkeypatch.setattr(
        manager,
        "_memory_headroom",
        lambda: manager.memory_reserve_bytes
        + 128
        + resident
        - manager.resident_bytes(),
    )
    worker.send(BASE, "disjoint", boundary=0)
    assert (
        manager.resident_bytes() < resident
    ), "cold prefilled without reclaiming idle exact state"


def test_cold_pressure_preserves_in_use_exact_restore(worker, monkeypatch):
    # A second serial request consumer shares this CPU-only manager and the
    # same synthetic model. Park the first consumer inside the real adapter
    # clone, after selection but before it can release the immutable source.
    manager = worker.manager
    manager.checkpoint_interval_tokens = 0
    source = tuple(range(2000, 3025))
    worker.send(source, "publish", boundary=0)
    assert manager.stats_snapshot()["exact_stores"] == 1
    charged = manager.resident_bytes()
    assert charged > 8192
    peer = generation.ResponseGenerator(
        "synthetic", apc_manager=manager, draft_loader=None
    )
    peer.wait_until_ready(timeout=2)
    entered, resume = Event(), Event()
    clone = apc_adapters.clone_cache_entry

    def hold_source(layer, **kwargs):
        if (
            current_thread() is worker.server._thread
            and isinstance(layer, cache.PreallocKVCache)
            and kwargs.get("min_capacity_tokens") is not None
        ):
            entered.set()
            assert resume.wait(3)
        return clone(layer, **kwargs)

    monkeypatch.setattr(apc_adapters, "clone_cache_entry", hold_source)
    try:
        _, active = worker.submit(source, "restore")
        assert entered.wait(2), "no actual exact restore entered the adapter"
        before = len(worker.forwards)
        try:
            with monkeypatch.context() as tight:
                tight.setattr(
                    manager,
                    "_memory_headroom",
                    lambda: manager.memory_reserve_bytes + 128,
                )
                with pytest.raises(apc.APCAdmissionError):
                    worker.send(BASE, "disjoint", server=peer)
                assert len(worker.forwards) == before
                assert (
                    manager.resident_bytes() == charged
                ), "an in-use checkpoint was evicted"
        finally:
            resume.set()
        chunks = list(active)
        assert chunks[-1].finish_reason == "length" and chunks[0].token == sample(
            source
        )
        resumed = worker.forwards[-1]
        assert resumed.prefix == source[:-1] and resumed.suffix == source[-1:]
        assert resumed.recurrent[-1] == checksum(source[:-1])
    finally:
        resume.set()
        peer.stop_and_join()
