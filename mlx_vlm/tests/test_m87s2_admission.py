"""M87 stage 2, scope 7: the memory limit covers every request of the worker.

Three layers, each the cheapest that can show its behaviour:

* the ledger (``WorkerAdmission``) over the synthetic records of
  ``test_m87s2_records``;
* the worker loop (``ResponseGenerator._run``) with a fake batch engine whose
  rows each hold ``ROW`` real bytes, a scripted resident reader (weights +
  records + rows + paused checkpoints) and a fake serial route that asks the
  pool for one floor;
* the tiny real CPU Qwen 3.5 worker behind the HTTP app (the capacity error's
  mapping, the memory line, the charge against the measured peak), and the tiny
  vision tower (its bound against the allocator's peak).
"""

import asyncio
import gc
import importlib
import json
import time
from queue import Queue
from threading import Event
from types import SimpleNamespace as NS

import httpx
import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_admission as admission
from mlx_vlm import apc_serial as serial
from mlx_vlm.models.base import ensure_fused_sdpa
from mlx_vlm.server import generation, sessions
from mlx_vlm.server.generation import GenerationArguments as Args
from mlx_vlm.server.generation import GenerationContext, KeepAlive
from mlx_vlm.tests.test_m87s2_records import SYS, _chat, _pool, _turn, _user
from mlx_vlm.tests.test_server import _Detokenizer, _generator


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    device = mx.default_device()  # the tiny worker's loader sets the CPU
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(apc, "_free_ram_bytes", lambda: 1 << 40)
    yield
    mx.set_default_device(device)
    mx.set_cache_limit(before)


def _idle_chats(pool, names):
    for i, name in enumerate(names):
        _turn(pool, SYS + _user(8, 300 + 20 * i), chat=name)


def _state(pool):
    return [(r.chat_id, r.hot, r.nbytes(), id(r.layers)) for r in pool.records]


# ===========================================================================
# The ledger
# ===========================================================================


class _Group:
    """A batch group's engine as ``engine_bytes`` reads it."""

    def __init__(self, *arrays):
        self.kv = list(arrays)

    @property
    def _generation_batch(self):
        return NS(prompt_cache=self.kv)


def _ledger(names=("a", "b", "c"), *, paused=0):
    """A pool with idle chats, its reader counting the ledger's groups and
    ``paused`` checkpoint bytes, and its admission."""
    pool = _pool(max_hot=3)
    _idle_chats(pool, names)
    ledger = admission.WorkerAdmission(pool, NS(config=None))
    extra = {"paused": paused}
    pool.reader = lambda: (
        sum(r.nbytes() for r in pool.records)
        + sum(admission.engine_bytes(g) for g, _ in ledger.groups.values())
        + extra["paused"]
    )
    return pool, ledger, extra


def test_a_batch_request_with_a_full_pool_fits_waits_or_is_refused():
    """Criterion 1: it fits after the LRU chat gives way; it waits while a
    running row holds the room its end would give; with paused state the
    only holder it is refused, and nothing is dropped or compacted for it."""
    pool, ledger, _ = _ledger()
    charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert charge.nbytes == pool.floor_bytes  # a lone row: one row
    pool.limit_bytes = pool.resident() + charge.nbytes - 1  # one byte short
    windows = serial.MemoryWindows("cmpl-1")
    assert ledger.decide(charge, windows) == "admit"
    assert not _chat(pool, "a").hot and _chat(pool, "b").hot  # LRU first
    assert [loss["chat_id"] for loss in windows.losses] in ([], ["a"])

    # A second row while a running one holds its whole charge and nothing is
    # left to give way: it waits (its end would make the room), and the pool
    # is not touched for it.
    pool, ledger, _ = _ledger(("a",))
    first = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    pool.limit_bytes = 1 << 40
    assert ledger.decide(first, None) == "admit"
    pool._compacted(_chat(pool, "a"), release=True)
    pool.limit_bytes = pool.resident() + first.nbytes + first.nbytes // 2
    before = _state(pool)
    second = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert ledger.decide(second, None) == "wait"
    assert _state(pool) == before and second not in ledger.charges

    # Paused continuations hold all of it: even an empty pool cannot fit.
    pool, ledger, extra = _ledger(("a",), paused=0)
    pool._compacted(_chat(pool, "a"), release=True)
    charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    extra["paused"] = 4 * charge.nbytes
    pool.limit_bytes = pool.resident() + charge.nbytes // 2
    assert _chat(pool, "a").nbytes() < charge.nbytes // 2  # its drop is not enough
    before, log = _state(pool), list(pool.log)
    assert ledger.decide(charge, serial.MemoryWindows("cmpl-2")) == "refuse"
    assert _state(pool) == before and pool.log == log and not ledger.charges


def test_the_serial_checks_count_what_running_rows_can_still_add():
    """``fits`` and ``make_room`` count each group's charges less what its
    engine holds; a lone row is charged one row, a joiner its row and the
    join's copy, a row wider than the floor the group after the join twice
    (the widening of the first included); a row that ended gives all of its
    charge back."""
    pool, ledger, _ = _ledger(("a",))
    for record in list(pool.records):
        pool._drop(record, "evicted")
    floor = pool.floor_bytes
    assert floor > 0
    pool.workspace = NS(capacity=256, load_bytes=lambda: 0)
    pool.prefill_workspace = pool.step_workspace = lambda *a, **k: 0
    first = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert first.nbytes == floor  # alone: one row
    pool.limit_bytes = 1 << 40
    assert ledger.decide(first, None) == "admit"
    assert pool.pending() == first.nbytes  # nothing allocated yet
    assert pool._saved_cache_limit is not None  # the reserve is in force
    row = mx.zeros((floor // 4,), mx.float32)
    ledger.groups["k"] = (_Group(row), {7: (info := {})})
    first.bind(7, info)
    assert pool.pending() == 0  # it holds all of its charge
    # A second row joins (capacity 256: a merged row of 16 tokens is one
    # floor, grown by a step two): the join's peak is the first's floor, its
    # own, the padded copy, the merged cache and two grown copies of it,
    # F + F + F + 2F + 2 * 2 * 2F = 13F; the first is raised to a merged
    # row's need (3 * 2F), and the joiner pays the rest (7F).
    second = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert [(peer, amount) for peer, amount in second.raises] == [(first, 5 * floor)]
    assert (second.kv, second.nbytes, second.alone) == (7 * floor, 12 * floor, floor)
    # A row twice the capacity (512 tokens: two floors, grown three): the peak
    # F + 2F + 2F + 2 * 2F + 2 * 2 * 3F = 21F, the first raised to 9F.
    wide = ledger.charge_for(prompt_tokens=8, max_tokens=504, key="k")
    assert ledger.row_bytes(512) == 2 * floor
    assert (wide.kv, wide.nbytes) == (12 * floor, 20 * floor)
    assert wide.alone == 9 * floor  # alone it leaves the floor: a merged row
    pool.limit_bytes = pool.resident() + 12 * floor
    assert ledger.decide(second, None) == "admit"
    # The raise is the first's own now: it outlives the joiner.
    assert (first.kv, first.nbytes, second.nbytes) == (6 * floor,) * 2 + (7 * floor,)
    assert pool.pending() == 12 * floor
    assert not pool.fits(1) and pool.fits(0)
    # The rows end: the charges go, the cache limit is restored.
    ledger.groups["k"][1].clear()
    assert set(ledger.settle()) == {first, second}
    assert pool.pending() == 0 and pool._saved_cache_limit is None


def test_the_running_record_and_its_restore_source_are_never_dropped():
    """A batch request is admitted between serial requests, but if one is
    routed (its lease held) the pool keeps its record and its source."""
    from mlx_vlm.tests.test_m87s2_records import _select

    pool, ledger, _ = _ledger(("a", "b"))
    source = _chat(pool, "a")
    _select(pool, SYS + _user(8, 300) + [1, 2], chat="a")  # continues a
    assert pool.lease is not None
    charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    pool.limit_bytes = charge.nbytes + 1  # needs every record gone
    ledger.decide(charge, None)
    assert source in pool.records and source.layers is not None
    pool.end_request(False)


def test_a_reset_for_one_request_never_hides_a_peak_from_another(monkeypatch):
    """The scheme: one MLX peak counter, reset at every edge of every
    request; each edge folds the peak it resets into every window open at
    the time, so a window's peak is at least the highest peak any edge read
    while it was open."""
    raw = iter([0, 0, 900, 50, 0, 0])
    monkeypatch.setattr(serial, "reset_window_peak", lambda: next(raw))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 10)
    a, b = serial.MemoryWindows("a"), serial.MemoryWindows("b")
    a.begin("decode")  # 0
    b.begin("admission")  # 0
    b.begin("prefill")  # 900: b's work (or a's) peaked; the counter is reset
    a.begin("retire")  # 50: a's own edge sees only what came after the reset
    b.close()
    a.close()
    assert a.windows[0].peak == 900  # folded in at b's edge
    assert b.windows[0].peak == 900 and b.windows[1].peak == 50
    assert not serial._OPEN_WINDOWS


# ===========================================================================
# The worker loop
# ===========================================================================


class _Rows:
    """A batch engine whose rows each hold ``ROW`` real bytes."""

    unprocessed_prompts = ()
    has_pending_prompts = False
    _prompt_batch = None

    def __init__(self, host):
        self.host, self.uid_count = host, 0
        self.active, self.kv, self.closed, self.peers = {}, {}, False, ()

    @property
    def has_work(self):
        return bool(self.active)

    @property
    def _generation_batch(self):
        return NS(prompt_cache=list(self.kv.values()))

    def insert(self, prompts, max_tokens=None, **kwargs):
        uid, self.uid_count = self.uid_count, self.uid_count + 1
        self.active[uid] = [0, int(max_tokens), prompts[0][0]]
        self.kv[uid] = mx.zeros((self.host.row // 4,), mx.float32)
        mx.eval(self.kv[uid])
        return (uid,)

    def remove(self, uid):
        self.kv.pop(uid, None)
        return self.active.pop(uid, None) is not None

    def decode_step(self):
        for hook in list(self.host.hooks):
            hook(self)
        self.host.sample()
        out = []
        for uid in sorted(self.active):
            row = self.active[uid]
            row[0] += 1
            done = row[0] >= min(row[1], self.host.steps.get(row[2], row[1]))
            reason = "length" if done else None
            out.append(NS(uid=uid, token=1, token_logprob=0.0, finish_reason=reason))
            if done:
                self.remove(uid)
        return out

    def prefill_step(self):
        return []

    def suspend(self, uid):
        checkpoint = NS(prompt_cache=[self.kv.pop(uid)], uid=uid)
        checkpoint.row = self.active.pop(uid)
        self.host.parked.append(checkpoint)
        return checkpoint

    def resume(self, checkpoint):
        self.host.parked.remove(checkpoint)
        self.active[checkpoint.uid] = checkpoint.row
        self.kv[checkpoint.uid] = checkpoint.prompt_cache[0]

    def close(self):
        self.closed = True


class _Host:
    """A worker under the serial policy: the pool, its scripted reader, the
    fake engines, a fake serial route, and the requests' outcomes."""

    def __init__(self, monkeypatch, chats=("a", "b", "c")):
        self.pool = _pool(max_hot=3)
        _idle_chats(self.pool, chats)
        self.row = self.pool.floor_bytes
        # A lone row's charge: one row (the fake engine has no workspace).
        self.charge = self.row
        self.base = 1 << 20
        self.engines, self.parked, self.hooks = [], [], []
        self.steps, self.log, self.over = {}, [], []
        self.serial_need = {}
        self._ledger = None
        self.pool.reader = self.resident

        def build(*args, **kwargs):
            self.engines.append(_Rows(self))
            return self.engines[-1]

        build.discard = lambda checkpoint: (
            self.parked.remove(checkpoint) if checkpoint in self.parked else None
        )
        monkeypatch.setattr(generation, "BatchGenerator", build)
        monkeypatch.setattr(
            generation, "make_streaming_detokenizer", lambda _: _Detokenizer()
        )
        gen = self.gen = _generator()
        gen.apc_manager = self.pool.manager

        def initialize():
            gen.model = NS(language_model=object(), config=None)
            gen.processor, gen.config, gen.tokenizer = NS(), NS(), NS()

        gen._initialize_model = initialize
        gen._build_serial_pool = lambda: self.pool
        gen.serial_prefix_policy = lambda: True
        gen._serial_text_apc = lambda request=None: self.pool.manager
        gen._gpu_embed = lambda raw, images=None, apc_semantic_hash=None: (
            mx.array([[raw["request_id"]]], dtype=mx.int32),
            {},
        )
        gen._process_serial_request = self.serial

    def resident(self):
        rows = sum(admission.engine_bytes(e) for e in self.engines if not e.closed)
        parked = sum(int(c.prompt_cache[0].nbytes) for c in self.parked)
        return self.base + sum(r.nbytes() for r in self.pool.records) + rows + parked

    def limit(self, nbytes):
        self.pool.limit_bytes = int(self.base + nbytes)

    def sample(self):
        resident = self.resident() + self.pool.reserve_bytes
        if resident > self.pool.limit_bytes:
            self.over.append(resident - self.pool.limit_bytes)

    @property
    def ledger(self):
        # Kept after the worker's teardown pops it.
        self._ledger = self.gen.__dict__.get("worker_admission") or self._ledger
        return self._ledger

    def serial(self, request):
        """The serial route as the pool sees it: one floor for the request."""
        pool, rid = self.pool, request.request_id
        windows = serial.MemoryWindows(rid)
        pool.begin_request(windows)
        try:
            running = len(self.ledger.charges)
            fits = pool.make_room(self.serial_need.get(rid, self.row))
            self.log.append(("serial", rid, pool.pending(), running, fits))
            script = self.serial_need.get(("script", rid))
            if script is not None:
                script(pool)
            request.rqueue.put(
                NS(text="x") if fits else apc.APCColdCapacityUnavailable()
            )
            request.rqueue.put(None)
        finally:
            pool.finish_request()

    def batch(self, rid, *, tokens=3, session=None, prompt=1):
        queue = Queue()
        self.gen.requests.put(
            generation.QueuedGenerationRequest(
                rqueue=queue,
                raw_inputs={"request_id": rid},
                prompt_tokens=prompt,
                args=Args(max_tokens=tokens),
                session=session,
                request_id=f"cmpl-{rid}",
            )
        )
        return queue

    def chat(self, rid, *, tokens=3):
        queue = Queue()
        self.gen.requests.put(
            generation.QueuedGenerationRequest(
                rqueue=queue,
                raw_inputs={"request_id": rid},
                prompt_tokens=4,
                args=Args(max_tokens=tokens),
                request_id=f"chatcmpl-{rid}",
                serial_cancel=Event(),
            )
        )
        return queue


@pytest.fixture
def host(monkeypatch):
    return _Host(monkeypatch)


class _Running:
    def __init__(self, host):
        self.host = host

    def __enter__(self):
        from threading import Thread

        self.thread = Thread(target=self.host.gen._run, daemon=True)
        self.thread.start()
        assert self.host.gen._ready.wait(5)
        assert self.host.ledger is not None
        return self

    def __exit__(self, *exc):
        gen = self.host.gen
        gen._stop = True
        gen.requests.put(None)
        self.thread.join(timeout=5)
        assert not self.thread.is_alive()


def drain(queue, *, timeout=5, limit=30):
    """(tokens, error, keep-alives, context uid) of one finished request.

    ``timeout`` bounds each item; ``limit`` the whole request, so a waiter
    kept alive by heartbeats but never served fails instead of hanging."""
    tokens, error, beats, uid = 0, None, 0, None
    deadline = time.monotonic() + limit
    while True:
        left = deadline - time.monotonic()
        assert left > 0, "the request did not end within its time limit"
        item = queue.get(timeout=min(timeout, left))
        if item is None:
            break
        if isinstance(item, BaseException):
            error = item
        elif isinstance(item, KeepAlive):
            beats += 1
        elif isinstance(item, GenerationContext):
            uid = item.uid
        else:
            tokens += 1
    return tokens, error, beats, uid


def _memory_lines(text):
    lines = {}
    for line in text.splitlines():
        if line.startswith("SABLE_APC request=") and " memory " in line:
            rid = line.split()[1].split("=", 1)[1]
            lines[rid] = json.loads(line.split(" memory ", 1)[1])
    return lines


def _when(predicate, timeout=5):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.002)


def test_the_success_trace(host, capsys):
    """Three idle chats close to the limit; a completions request is charged
    the most it can add before its first model work; the LRU chat gives way
    (compacted, in scope 4's order); the row runs inside the limit; a chat
    request arriving meanwhile is admitted against what the row can still
    add; when the row ends its charge is gone."""
    saving = host.pool.floor_bytes - host.pool._compact_plan(_chat(host.pool, "a"))[0]
    host.limit(sum(r.nbytes() for r in host.pool.records) + host.charge - saving // 2)
    host.steps[1] = 4
    chats = []

    def arrive(engine):
        if not chats and engine.active and engine.active[0][0] == 1:
            chats.append(host.chat(2))  # read on the loop's next pass

    host.hooks.append(arrive)
    with _Running(host):
        completions = host.batch(1, tokens=50)
        assert drain(completions)[:2] == (4, None)  # ends early: its rest goes
        assert drain(chats[0])[:2] == (1, None)
        assert not _chat(host.pool, "a").hot  # the LRU chat was compacted for it
        assert [r.chat_id for r in host.pool.records] == ["a", "b", "c"]
    assert not host.over  # inside the limit at every step
    (entry,) = host.log
    # Admitted while the row ran, against its rest (charge - what it holds).
    assert entry == ("serial", "chatcmpl-2", host.charge - host.row, 1, True)
    assert not host.ledger.charges and host.pool.pending() == 0
    line = _memory_lines(capsys.readouterr().err)["cmpl-1"]
    kinds = [w["kind"] for w in line["windows"]]
    # The compaction made for it is its own window, inside its admission.
    assert kinds == ["admission", "compact", "admission", "prefill", "decode", "retire"]
    assert [w["ordinal"] for w in line["windows"]] == list(range(len(kinds)))
    assert {"records", "kv_backings", "losses"} <= set(line)


def test_the_allocator_cache_is_held_down_in_every_window_of_a_request(host, capsys):
    """Session 45, the served capacity run: room was made for a completions
    request, and its row ended, with the allocator's cache allowed its normal
    size, so its windows could not be bounded by the limit.  Admitted at once,
    after a wait, or refused: the cache limit is the reserve from the first
    window to the last, and is restored when no request is left."""
    before = mx.set_cache_limit(1 << 40)
    host.limit(host.charge + host.charge // 2)
    host.steps[1] = 6
    host.hooks.append(lambda engine: time.sleep(0.005))
    with _Running(host):
        first = host.batch(1, tokens=6)
        _when(lambda: host.engines and host.engines[0].active)
        waiter = host.batch(2, tokens=2)
        assert drain(first)[:2] == (6, None) and drain(waiter)[:2] == (2, None)
        _when(lambda: not host.ledger.charges)
        host.limit(0)
        assert isinstance(
            drain(host.batch(3, tokens=2))[1], apc.APCColdCapacityUnavailable
        )
        _when(lambda: host.pool._saved_cache_limit is None)
        assert mx.set_cache_limit(before) == 1 << 40
    lines = _memory_lines(capsys.readouterr().err)
    for rid in ("cmpl-1", "cmpl-2", "cmpl-3"):
        limits = {w["kind"]: w["cache_limit"] for w in lines[rid]["windows"]}
        assert max(limits.values()) <= host.pool.reserve_bytes, (rid, limits)


def test_a_chat_that_waited_for_a_row_is_served_from_its_record(monkeypatch, capsys):
    """The real serial route after a wait (session 45): the chat goes through
    the pool as if it had not waited.  It reuses its own record, not the slot
    used last, another chat's record stays whole, and its work is in its
    memory windows."""
    import threading

    chats = {
        name: [{"role": "user", "content": " ".join(f"word{i}" for i in words)}]
        for name, words in (("one", range(1, 40)), ("two", range(20, 60)))
    }

    def turn(name):
        answer = _post(
            "/v1/chat/completions",
            dict(
                model="oracle-qwen", messages=chats[name], max_tokens=4, temperature=0
            ),
            headers={"x-apc-tenant": "oracle-owner", "x-mlx-vlm-chat-id": name},
        )
        assert answer.status_code == 200, answer.text
        return answer.json()

    with _long_worker(monkeypatch) as (worker, patch):
        pool, admission = worker.serial_pool, worker.worker_admission
        pool.limit_bytes = 1 << 40
        reply = turn("one")["choices"][0]["message"]["content"]
        turn("two")  # its slot is the last one used
        chats["one"] += [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "word41 word42"},
        ]
        size = {r.chat_id: r.boundary for r in pool.records}
        assert set(size) == {"one", "two"}
        waits, answers = [], []

        def may_start(worst):
            if admission.charges:
                waits.append(worst)
            return not admission.charges

        patch.setattr(admission, "serial_may_start", may_start)
        row = _Client(worker, "row", 400, [])
        _until(lambda: row.tokens >= 5, time.monotonic() + 30)
        capsys.readouterr()
        chat = threading.Thread(target=lambda: answers.append(turn("one")), daemon=True)
        chat.start()
        chat.join(60)
        row.thread.join(60)
        assert waits and row.tokens == 400 and row.error is None
        usage = answers[0]["usage"]["prompt_tokens_details"]
        assert usage["cached_tokens"] >= size["one"] - 4
        after = {r.chat_id: r.boundary for r in pool.records}
        assert after["two"] == size["two"] and after["one"] > size["one"]
        assert pool.lease is None and pool._saved_cache_limit is None
    lines = _memory_lines(capsys.readouterr().err)
    (line,) = [v for k, v in lines.items() if k.startswith("chatcmpl-")]
    kinds = [w["kind"] for w in line["windows"]]
    assert kinds[0] == "admission" and kinds[-3:] == ["prefill", "decode", "retire"]


def test_a_chat_cancelled_while_it_waits_leaves_nothing_behind(monkeypatch):
    """Cancelled at the serial gate: its admission is over, nothing runs."""
    with _long_worker(monkeypatch) as (worker, patch):
        pool, admission = worker.serial_pool, worker.worker_admission
        pool.limit_bytes = 1 << 40
        patch.setattr(
            admission, "serial_may_start", lambda worst: not admission.charges
        )
        row = _Client(worker, "row", 400, [])
        _until(lambda: row.tokens >= 5, time.monotonic() + 30)
        request = generation.QueuedGenerationRequest(
            rqueue=Queue(),
            raw_inputs={"input_ids": mx.array([[1, 2, 3, 4]])},
            prompt_tokens=4,
            args=Args(max_tokens=3),
            request_id="chatcmpl-gone",
            serial_cancel=Event(),
        )
        worker.requests.put(request)
        _until(
            lambda: getattr(request, "admission", None) is not None,
            time.monotonic() + 30,
        )
        request.serial_cancel.set()
        row.thread.join(60)
        assert row.tokens == 400 and row.error is None
        _until(
            lambda: request.admission.report.published and not admission.charges,
            time.monotonic() + 30,
        )
        _until(lambda: pool._saved_cache_limit is None, time.monotonic() + 5)
        assert pool.records == [] and pool.lease is None


def test_the_failure_trace(host, capsys):
    """Paused continuations hold so much that the request cannot fit even
    with an empty pool: it gets stage 1's capacity error at once, nothing is
    compacted or dropped for it, the thread goes on with the next request,
    and the paused row is untouched (and goes on later)."""
    for name in ("b", "c"):
        host.pool._drop(_chat(host.pool, name), "evicted")
    session = sessions.InferenceSession()
    host.steps[1] = 6
    host.hooks.append(
        lambda engine: (
            session.pause(session.lease) if engine.active.get(0, [0])[0] == 2 else None
        )
    )
    host.limit(1 << 30)
    with _Running(host):
        host.batch(1, tokens=6, session=session)
        _when(lambda: host.parked)
        held = host.parked[0].prompt_cache[0]
        # The idle chat and the paused row are resident; a charge cannot fit
        # beside the paused row even with the chat gone.
        idle = _chat(host.pool, "a").nbytes()
        host.limit(host.resident() - host.base - idle + host.charge // 4)
        assert host.charge > host.charge // 4  # short even with the chat gone
        before, log = _state(host.pool), list(host.pool.log)
        refused = host.batch(2, tokens=3)
        tokens, error, _, _ = drain(refused)
        assert tokens == 0 and isinstance(error, apc.APCColdCapacityUnavailable)
        assert _state(host.pool) == before and host.pool.log == log
        host.serial_need["chatcmpl-3"] = 0
        assert drain(host.chat(3))[:2] == (1, None)  # the thread goes on
        assert host.parked and host.parked[0].prompt_cache[0] is held
        assert session.error is None
        host.limit(1 << 30)
        lease = session.claim()
        assert len(list(session.reader(2, lease, timeout=5))) == 4
    line = _memory_lines(capsys.readouterr().err)["cmpl-2"]
    assert line["windows"][-1]["outcome"] == "refused"
    assert [w["kind"] for w in line["windows"]] == ["admission"]


def test_two_batch_requests_together_the_second_against_the_firsts_rest(host):
    """Admitted in one pass: the first is inserted, the second is charged
    against the first's rest (what its row has not allocated) and waits; the
    first's early end gives its rest back and the second goes on."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    host.limit(host.row + host.charge + host.charge // 4)  # < row + rest + charge
    host.steps[1] = 2
    decisions = []
    decide = admission.WorkerAdmission.decide

    def spy(self, charge, windows=None):
        rest = self.outstanding()
        decisions.append((decide(self, charge, windows), rest))
        return decisions[-1][0]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(admission.WorkerAdmission, "decide", spy)
        first = host.batch(1, tokens=40)
        second = host.batch(2, tokens=3)
        with _Running(host):
            assert drain(first)[:2] == (2, None)
            assert drain(second)[:2] == (3, None)
    assert decisions[0] == ("admit", 0)
    assert decisions[1] == ("wait", host.charge - host.row)
    assert decisions[-1][0] == "admit" and not host.over


@pytest.mark.parametrize("end", ["cancelled", "start_failed", "engine_failed"])
def test_a_row_that_ends_otherwise_gives_its_charge_back(host, end, capsys):
    """Cancelled, failed at its start, or its engine failed: the charge is
    released and a request waiting for it is served (an engine failure while
    something waits)."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    host.limit(host.charge + host.charge // 2)
    host.steps[1] = 50
    host.hooks.append(lambda engine: time.sleep(0.002))

    if end == "start_failed":
        embed = host.gen._gpu_embed

        def failing(raw, images=None, apc_semantic_hash=None):
            if raw["request_id"] == 1:
                raise RuntimeError("cannot start")
            return embed(raw, images, apc_semantic_hash)

        host.gen._gpu_embed = failing
    if end == "engine_failed":

        def fail(engine):
            if engine.active.get(0, [0])[0] == 2:
                raise RuntimeError("engine failed")

        host.hooks.append(fail)
    with _Running(host):
        first = host.batch(1, tokens=50)
        waiter = host.batch(2, tokens=3)
        if end == "cancelled":
            _when(lambda: host.engines and host.engines[0].active)
            host.gen._cancel(0)
        tokens, error, _, _ = drain(first)
        assert drain(waiter)[:2] == (3, None)
    if end == "cancelled":
        assert error is None and tokens < 50
    else:
        assert error is not None
    assert not host.ledger.charges and host.pool.pending() == 0
    outcome = _memory_lines(capsys.readouterr().err)["cmpl-1"]["windows"][-1]
    assert outcome["outcome"] == ("cancelled" if end == "cancelled" else "failed")


def test_a_serial_request_waits_for_a_running_row_and_gets_its_turn(host):
    """A chat request that cannot fit beside a running row's charge, even
    with every chat compacted or dropped, but will fit once the row ends,
    waits (its stream kept alive) and is not refused; arrival order holds,
    so a batch request behind it waits for it."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    host.limit(host.charge + host.row // 2)
    host.steps[1] = 12
    order = []
    host.hooks.append(lambda engine: time.sleep(0.02))
    batch_start = host.gen._start_batch_request

    def started(request, *args, **kwargs):
        order.append(request.request_id)
        return batch_start(request, *args, **kwargs)

    host.gen._start_batch_request = started
    serial_route = host.serial
    host.gen._process_serial_request = lambda request: (
        order.append(request.request_id),
        serial_route(request),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generation, "CACHED_PATH_HEARTBEAT_INTERVAL_SECS", 0.05)
        with _Running(host):
            first = host.batch(1, tokens=12)
            _when(lambda: host.engines and host.engines[0].active)
            chat = host.chat(2)
            behind = host.batch(3, tokens=2)
            assert drain(first)[:2] == (12, None)
            tokens, error, beats, _ = drain(chat)
            assert (tokens, error) == (1, None) and beats >= 1
            assert drain(behind)[:2] == (2, None)
    assert order == ["cmpl-1", "chatcmpl-2", "cmpl-3"]
    assert host.log[0][3] == 0  # it ran once the row had ended


def test_a_waiter_is_not_passed_by_a_stream_of_small_serial_requests(host):
    """A batch request waits for a running row; small serial requests that
    arrive after it run after it, and one that arrived before it ran first."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    host.limit(host.charge + host.charge // 2)
    host.steps[1] = 6
    host.hooks.append(lambda engine: time.sleep(0.01))
    order = []
    serial_route = host.serial

    def route(request):
        order.append(request.request_id)
        host.serial_need[request.request_id] = 0
        serial_route(request)

    host.gen._process_serial_request = route
    batch_start = host.gen._start_batch_request
    host.gen._start_batch_request = lambda request, *a, **kw: (
        order.append(request.request_id),
        batch_start(request, *a, **kw),
    )[1]
    with _Running(host):
        first = host.batch(1, tokens=6)
        _when(lambda: host.engines and host.engines[0].active)
        before = host.chat(10)
        waiter = host.batch(2, tokens=2)
        smalls = [host.chat(11 + i) for i in range(5)]
        for queue in (first, before, waiter, *smalls):
            assert drain(queue)[1] is None
    assert order.index("chatcmpl-10") < order.index("cmpl-2")
    assert all(
        order.index(f"chatcmpl-{11 + i}") > order.index("cmpl-2") for i in range(5)
    )


def test_a_cancelled_waiter_goes_at_once_and_unload_ends_a_waiter(host, capsys):
    """A waiting batch request has its context (so its client can cancel it):
    cancelled, it ends at once without running; at unload a waiter fails with
    the worker's stop error, and the cache limit is restored."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    host.limit(host.charge + host.charge // 2)
    host.steps[1] = 40
    host.hooks.append(lambda engine: time.sleep(0.005))
    limit_before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(limit_before)
    running = _Running(host).__enter__()
    first = host.batch(1, tokens=40)
    _when(lambda: host.engines and host.engines[0].active)
    cancelled = host.batch(2, tokens=3)
    context = cancelled.get(timeout=5)
    assert isinstance(context, GenerationContext)
    host.gen._cancel(context.uid)
    assert drain(cancelled)[:2] == (0, None)
    assert host.engines[0].active and len(host.ledger.charges) == 1  # row runs on
    waiter = host.batch(3, tokens=3)
    _when(lambda: not waiter.empty())
    running.__exit__(None, None, None)  # unload while it waits
    assert drain(first)[:2] == (40, None)
    tokens, error, _, _ = drain(waiter)
    assert tokens == 0 and generation._WORKER_STOPPED in str(error)
    assert host.pool._saved_cache_limit is None
    assert mx.set_cache_limit(limit_before) == limit_before
    lines = _memory_lines(capsys.readouterr().err)
    assert lines["cmpl-2"]["windows"][-1]["outcome"] == "cancelled"
    assert lines["cmpl-3"]["windows"][-1]["outcome"] == "failed"


def test_a_paused_continuation_resumes_like_new_work_after_the_pool_filled(host):
    """Paused, its charge ends (paused state is resident and the pool never
    drops it); a chat request fills the pool; the resume is admitted like new
    work, so the pool makes room for it in scope 4's order."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    session = sessions.InferenceSession()
    host.steps[1] = 6
    host.hooks.append(
        lambda engine: (
            session.pause(session.lease) if engine.active.get(0, [0])[0] == 2 else None
        )
    )
    host.limit(1 << 30)
    host.serial_need["chatcmpl-2"] = 0
    host.serial_need[("script", "chatcmpl-2")] = lambda pool: _idle_chats(pool, "f")
    with _Running(host):
        host.batch(1, tokens=6, session=session)
        _when(lambda: host.parked)
        assert not host.ledger.charges and session in host.ledger.paused
        assert drain(host.chat(2))[:2] == (1, None)  # fills the pool
        fill = _chat(host.pool, "f")
        assert fill.hot
        saving = host.pool.floor_bytes - host.pool._compact_plan(fill)[0]
        # The checkpoint is resident: the resume adds its decode workspace
        # only (here one row's worth), and room is made for that.
        host.pool.step_workspace = lambda *a, **k: host.row
        host.limit(host.resident() - host.base + host.row - saving // 2)
        lease = session.claim()
        assert len(list(session.reader(2, lease, timeout=5))) == 4
    assert not fill.hot or fill not in host.pool.records  # room was made
    assert not host.over and not host.ledger.charges and not host.ledger.paused


def test_a_zero_budget_batch_request_is_reported_and_never_charged(host, capsys):
    host.limit(0)  # nothing would fit
    with _Running(host):
        tokens, error, _, _ = drain(host.batch(1, tokens=0))
    assert (tokens, error) == (1, None) and not host.engines
    (window,) = _memory_lines(capsys.readouterr().err)["cmpl-1"]["windows"]
    assert (window["kind"], window["reason"]) == ("admission", "zero_budget")


# ===========================================================================
# The tiny real worker
# ===========================================================================


def _post(path, body, *, headers=None):
    from mlx_vlm.tests.test_native_retention_capacity import app

    async def request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(path, json=body, headers=headers or {})

    return asyncio.run(request())


def _stream_error(response):
    for line in response.text.splitlines():
        payload = line[6:] if line.startswith("data: ") else None
        if payload and payload != "[DONE]":
            item = json.loads(payload)
            error = item.get("error") or (item.get("response") or {}).get("error")
            if error:
                return error
    return None


_BODIES = {
    "/v1/completions": dict(prompt="word1 word2 word3", max_tokens=3),
    "/v1/responses": dict(input="word1 word2 word3", max_output_tokens=3),
    "/v1/messages": dict(
        messages=[{"role": "user", "content": "word1 word2"}], max_tokens=3
    ),
    "/v1/chat/completions": dict(
        messages=[{"role": "user", "content": "word1 word2"}], max_tokens=3
    ),
}


def _tiny_worker(serial_on):
    from mlx_vlm.tests.test_native_retention_capacity import (
        tiny_model,
        tokenizer,
        worker,
    )

    return worker(tokenizer(), tiny_model, serial_on, False, 512)


def test_the_capacity_refusal_maps_like_the_chat_endpoints(monkeypatch):
    """With no room even after every chat gave way, each batch-route endpoint
    answers stage 1's retryable capacity error, streamed and not, as the chat
    endpoint does: 503 / ``serial_apc_capacity_unavailable`` (``/v1/messages``:
    503 / ``overloaded_error``)."""
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    # With a chat id the chat endpoint takes the serial route.
    headers = {"x-apc-tenant": "oracle-owner", "x-mlx-vlm-chat-id": "refused"}
    seen = {}
    anthropic = importlib.import_module("mlx_vlm.server.anthropic")
    with _tiny_worker(True) as (worker, patch):
        # /v1/messages resolves the model through the app's loader: this one.
        loaded = (worker.model, worker.processor, worker.model.config)
        patch.setattr(anthropic, "get_cached_model", lambda *a, **kw: loaded)
        pool = worker.serial_pool
        pool.limit_bytes = pool.resident()  # nothing fits, nothing to free
        # The chat endpoint's serial route refuses with the same error (stage 1).
        worker._process_serial_request = lambda request: request.fail(
            apc.APCColdCapacityUnavailable()
        )
        for path, body in _BODIES.items():
            for stream in (False, True):
                body = dict(body, model="oracle-qwen", temperature=0, stream=stream)
                response = _post(path, body, headers=headers)
                if stream and response.status_code == 200:
                    error = _stream_error(response)
                    seen[path, stream] = ("stream", error and error.get("code"))
                    if path == "/v1/messages":
                        seen[path, stream] = ("stream", error and error.get("type"))
                else:
                    detail = response.json()
                    error = detail.get("error") or detail.get("detail") or detail
                    key = "type" if path == "/v1/messages" else "code"
                    code = error.get(key) if isinstance(error, dict) else str(error)
                    seen[path, stream] = (response.status_code, code)
        assert not worker.worker_admission.charges
    chat = (seen["/v1/chat/completions", False], seen["/v1/chat/completions", True])
    capacity = "serial_apc_capacity_unavailable"
    assert chat == ((503, capacity), ("stream", capacity)), seen
    for path in ("/v1/completions", "/v1/responses"):
        assert (seen[path, False], seen[path, True]) == chat, seen
    overloaded = ((503, "overloaded_error"), ("stream", "overloaded_error"))
    assert (seen["/v1/messages", False], seen["/v1/messages", True]) == overloaded


def _array_bytes(obj, seen=None, depth=0):
    """Every array an object holds, each buffer once (a paused checkpoint)."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 10:
        return 0
    seen.add(id(obj))
    if isinstance(obj, mx.array):
        return int(obj.nbytes)
    if isinstance(obj, (list, tuple)):
        return sum(_array_bytes(x, seen, depth + 1) for x in obj)
    if isinstance(obj, dict):
        return sum(_array_bytes(x, seen, depth + 1) for x in obj.values())
    if hasattr(obj, "__dict__") and not isinstance(obj, type) and not callable(obj):
        return _array_bytes(vars(obj), seen, depth + 1)
    return 0


class _Meter:
    """The allocator's true peak per ledger interval, against what the ledger
    holds in it.

    An interval runs between two edges of the ledger (a decision, a settle, a
    release, a row's suspend or resume), so the charges in force are constant
    inside it.  Its bound is those charges, what resumed rows brought into
    their group, and the paused checkpoints resident beside them; its peak is
    the highest active memory above the base (the active memory before the
    first decision) seen in it.  Every peak reset anyone makes (the memory
    windows reset at each edge) is folded in first, so none is lost.
    """

    def __init__(self, worker, patch, active):
        self.ledger, self.active = worker.worker_admission, active
        self.base, self.peak, self.rows, self.paused = None, 0, [], {}
        self.decisions = []
        self._reset = mx.reset_peak_memory
        led = self.ledger
        decide, settle, release = led.decide, led.settle, led.release

        def reset():
            self._fold()
            self._reset()

        def on_decide(charge, windows=None):
            if self.base is None:
                gc.collect()  # what an earlier test left would hide in the base
                mx.synchronize()
                self.base, self.peak = active(), 0
                self._reset()
            self.close("decide")
            out = decide(charge, windows)
            self.decisions.append((out, charge.nbytes, charge.alone))
            return out

        def on_settle():
            self.close("settle")
            return settle()

        def on_release(charge):
            self.close("release")
            return release(charge)

        engine = generation.BatchGenerator
        suspend, resume = engine.suspend, engine.resume

        def on_suspend(this, uid):
            self.close("suspend")
            checkpoint = suspend(this, uid)
            self.paused[id(checkpoint)] = _array_bytes(checkpoint)
            return checkpoint

        def on_resume(this, checkpoint):
            self.close("resume")
            self.paused.pop(id(checkpoint), None)
            return resume(this, checkpoint)

        patch.setattr(mx, "reset_peak_memory", reset)
        patch.setattr(engine, "suspend", on_suspend)
        patch.setattr(engine, "resume", on_resume)
        led.decide, led.settle, led.release = on_decide, on_settle, on_release

    def _fold(self):
        self.peak = max(self.peak, int(mx.get_peak_memory()), int(self.active()))

    def close(self, edge):
        if self.base is None:
            return
        self._fold()
        bound = (
            sum(
                c.nbytes + (c.holds if c.uid is not None else 0)
                for c in self.ledger.charges
            )
            + sum(self.paused.values())
            + sum(e[1] for e in self.ledger.lingering)
        )
        rows = len(self.ledger.charges)
        self.rows.append((edge, self.peak - self.base, bound, rows))
        self.peak = 0
        self._reset()

    def check(self, floor, *, tight):
        """Every interval's peak within its bound, and one interval within
        ``tight`` of it (so a bound smaller by that much would fail)."""
        rows = [r for r in self.rows if r[2] > 0]
        over = [r for r in rows if r[1] > r[2]]
        assert not over, (over[:3], floor)
        slack = min(bound - peak for _, peak, bound, _ in rows)
        assert slack < tight, (slack, tight, floor)
        return slack

    def joined_slack(self):
        """The least slack of an interval in which rows were joined."""
        return min(b - p for _, p, b, n in self.rows if n > 1)


def test_rows_run_within_their_charges_and_report_under_their_ids(monkeypatch, capsys):
    """Two completions requests that join one batch, on the real engine with
    the real allocator: each prints one memory line under the id its response
    carries, its windows contiguous from ``admission`` to ``retire``, and the
    rows' true peak stays within the charges in force at every step, close
    enough that a charge too small by half would fail."""
    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    active, cached = mx.get_active_memory, mx.get_cache_memory
    charges = []
    with _tiny_worker(True) as (worker, patch):
        patch.setattr(mx, "get_active_memory", active)
        patch.setattr(mx, "get_cache_memory", cached)
        meter = _Meter(worker, patch, active)
        floor = worker.worker_admission.pool.floor_bytes
        decide = worker.worker_admission.decide

        def spy(charge, windows=None):
            charges.append(charge.nbytes)
            return decide(charge, windows)

        worker.worker_admission.decide = spy

        async def both():
            from mlx_vlm.tests.test_native_retention_capacity import app

            prompt = " ".join(f"word{i}" for i in range(200))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                body = dict(model="oracle-qwen", max_tokens=16, temperature=0)
                return await asyncio.gather(
                    *(
                        client.post("/v1/completions", json=dict(body, prompt=p))
                        for p in (prompt, prompt[: len(prompt) // 2])
                    )
                )

        capsys.readouterr()
        responses = asyncio.run(both())
    ids = [r.json()["id"] for r in responses]
    assert all(r.status_code == 200 for r in responses)
    lines = _memory_lines(capsys.readouterr().err)
    assert set(ids) <= set(lines)
    start = min(lines[i]["windows"][0]["start_active"] for i in ids)
    peak = 0
    for rid in ids:
        windows = lines[rid]["windows"]
        assert [w["kind"] for w in windows] == [
            "admission",
            "prefill",
            "decode",
            "retire",
        ]
        for left, right in zip(windows, windows[1:]):
            assert left["end_active"] == right["start_active"]  # one shared edge
        peak = max(peak, *(w["peak"] for w in windows))
        assert {"records", "kv_backings", "losses"} <= set(lines[rid])
    assert len(charges) == 2 and 0 < peak - start <= sum(charges)
    # Halving every charge would put some interval's peak above its bound.
    worst = max(peak / bound for _, peak, bound, _ in meter.rows if bound)
    assert worst > 0.5, meter.rows
    meter.check(floor, tight=float("inf"))


#: Each scenario's own time limit (seconds): a stuck request fails, not hangs.
_SCENARIO_SECONDS = 90
#: The tiny tokenizer's special tokens: never sampled, so rows end by length.
_NO_STOP = {i: -1e9 for i in range(6)}


class _Client:
    """One request on the real worker, read on its own thread."""

    def __init__(self, worker, name, budget, finished, session=None, pause_at=None):
        import threading

        self.name, self.budget, self.tokens, self.session = name, budget, 0, session
        self.error, self.paused = None, Event()
        self.pause_at = pause_at
        args = Args(max_tokens=budget, temperature=0, logit_bias=dict(_NO_STOP))
        _, self.reader = worker.generate(
            "word11 word12 word13 word14 word15 word16 word17 word18",
            None,
            None,
            args,
            session=session,
        )

        def read():
            try:
                for _ in self.reader:
                    self.tokens += 1
                    if self.pause_at is not None and self.tokens >= self.pause_at:
                        self.pause_at = None
                        self.session.pause(self.session.lease)
                        self.paused.set()
                        return
                finished.append(name)
            except Exception as error:  # reported by the test
                self.error = error

        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def resume(self, finished):
        import threading

        lease = self.session.claim()
        self.reader = self.session.reader(self.tokens, lease, timeout=30)

        def read():
            try:
                for _ in self.reader:
                    self.tokens += 1
                finished.append(self.name)
            except Exception as error:
                self.error = error

        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()


def _until(predicate, deadline):
    while not predicate():
        assert time.monotonic() < deadline, "the scenario ran out of time"
        time.sleep(0.001)


class _Gate:
    """Holds the worker where the next request must be queued: when the first
    row has produced ``starts[i]`` tokens the worker waits, there, until the
    request arrives.  Seen from a client's thread the row may be many tokens
    further on a busy machine, and the join would be another one."""

    def __init__(self, worker, starts, deadline):
        self.deadline = deadline
        self.reached = {s: Event() for s in starts if s is not None}
        waiting, publish, first, count = sorted(self.reached), worker._publish, [], [0]

        def held(responses, active, engine):
            publish(responses, active, engine)
            first.extend(r.uid for r in responses[:1] if not first)
            count[0] += sum(r.uid == first[0] for r in responses)
            while waiting and count[0] >= waiting[0]:
                self.reached[waiting.pop(0)].set()
                while worker.requests.empty() and time.monotonic() < deadline:
                    time.sleep(0.0005)

        worker._publish = held

    def wait(self, start):
        if start is not None:
            left = max(0.1, self.deadline - time.monotonic())
            assert self.reached[start].wait(left), "the scenario ran out of time"


def _long_worker(monkeypatch, capacity=4096, packed=False):
    from mlx_vlm.tests import test_native_retention_capacity as retention

    monkeypatch.setenv("MLX_VLM_APC_MAX_HOT", "3")
    monkeypatch.setattr(retention, "LIMIT", capacity)  # the context limit too
    return retention.worker(
        retention.tokenizer(), retention.tiny_model, True, packed, capacity
    )


# Per scenario: the floor (tokens); (budget, the first row's tokens when it
# starts) per row; the order the rows end in (by length); and whether the
# step of a join must be within a floor of its charges.  The first row's
# width (8 + budget) is a whole number of steps, so the two-row joins carry no
# rounding, and their floor (8192) makes the rows' fixed workspace charge
# (about 180 KB each on the tiny model) small beside a floor (about 1 MB).
# With three rows the padded copy is charged as if the group were the
# shorter side, which here it is not, so only safety is asserted.
_JOINS = {
    # B joins A close to the floor and leaves first; A runs on merged.
    "two, the joiner leaves first": (
        8192,
        [(7672, None), (40, 7600)],
        ["B", "A"],
        True,
    ),
    # A leaves first; B runs on alone, merged, close to the floor.
    "two, the first leaves first": (
        8192,
        [(7672, None), (500, 7630)],
        ["A", "B"],
        True,
    ),
    # C joins A and B and leaves first, then A, then B.
    "three, the last joiner leaves first": (
        4096,
        [(3832, None), (400, 3600), (100, 3650)],
        ["C", "A", "B"],
        False,
    ),
    # B and C join; A, C, B leave.
    "three, the first leaves first": (
        4096,
        [(3832, None), (700, 3450), (450, 3550)],
        ["A", "C", "B"],
        False,
    ),
}


@pytest.mark.parametrize("scenario", list(_JOINS))
def test_rows_joined_at_different_times_stay_within_their_charges(
    monkeypatch, scenario
):
    """Item 2 on the real engine and allocator: two and three rows of the
    tiny model joined at different times and leaving in different orders,
    each decoding close to its floor (8192 tokens for two rows, 4096 for
    three) so KV dominates.  At every step of the ledger the true peak is
    within the charges in force; in the two-row scenarios one step is within
    a floor of them, so a charge smaller by one floor fails."""
    capacity, rows, order, tight = _JOINS[scenario]
    active, cached = mx.get_active_memory, mx.get_cache_memory
    finished, clients = [], []
    deadline = time.monotonic() + _SCENARIO_SECONDS
    with _long_worker(monkeypatch, capacity) as (worker, patch):
        patch.setattr(mx, "get_active_memory", active)
        patch.setattr(mx, "get_cache_memory", cached)
        pool = worker.worker_admission.pool
        pool.limit_bytes = 1 << 40
        meter = _Meter(worker, patch, active)
        floor = pool.floor_bytes
        gate = _Gate(worker, [start for _, start in rows], deadline)
        for name, (budget, start) in zip("ABC", rows):
            gate.wait(start)
            clients.append(_Client(worker, name, budget, finished))
        for client in clients:
            client.thread.join(max(0.1, deadline - time.monotonic()))
            assert not client.thread.is_alive(), f"{client.name} did not end"
            assert client.error is None and client.tokens == client.budget
    assert finished == order
    assert [d[0] for d in meter.decisions] == ["admit"] * len(rows)
    meter.check(floor, tight=floor)
    if tight:  # a joiner charged one floor less would fail
        assert meter.joined_slack() < floor, (meter.joined_slack(), floor)


@pytest.mark.parametrize("joins", [False, True])
def test_a_resumed_continuation_stays_within_what_it_is_charged(monkeypatch, joins):
    """Item 3 on the real engine and allocator: a continuation pauses early
    (its checkpoint is resident), and resumes alone or into a row running
    close to the floor; it is charged what it adds, not the checkpoint, and
    at every step of the ledger the true peak is within the charges and the
    checkpoints held."""
    active, cached = mx.get_active_memory, mx.get_cache_memory
    finished = []
    deadline = time.monotonic() + _SCENARIO_SECONDS
    with _long_worker(monkeypatch) as (worker, patch):
        patch.setattr(mx, "get_active_memory", active)
        patch.setattr(mx, "get_cache_memory", cached)
        pool = worker.worker_admission.pool
        pool.limit_bytes = 1 << 40
        meter = _Meter(worker, patch, active)
        floor = pool.floor_bytes
        session = sessions.InferenceSession()
        session.owner = worker
        paused = _Client(worker, "A", 2000, finished, session=session, pause_at=120)
        _until(paused.paused.is_set, deadline)
        _until(lambda: worker.worker_admission.paused, deadline)
        assert not worker.worker_admission.charges
        other = None
        if joins:
            other = _Client(worker, "B", 3900, finished)
            _until(lambda: other.tokens >= 3000, deadline)
        paused.resume(finished)
        for client in (paused, other):
            if client is None:
                continue
            client.thread.join(max(0.1, deadline - time.monotonic()))
            assert not client.thread.is_alive(), f"{client.name} did not end"
            assert client.error is None and client.tokens == client.budget
    resumed = meter.decisions[-1] if not joins else meter.decisions[2]
    assert resumed[0] == "admit"
    meter.check(floor, tight=float("inf"))
    assert finished == (["B", "A"] if joins else ["A"])


# Fix round 2, item 1: per scenario the floor (tokens), (budget, the first
# row's tokens when it starts) per row, and whether one interval must be
# within a floor of its charges.  On the TurboQuant layout (``packed``) a
# batch keeps every row's whole floor; short rows at a large floor are where
# the old per-token price of a merged row fell short (4.0 floors at a filter
# against 2.1 charged).  At 8192 tokens a short row's host decode workspace
# (no Metal kernels here) is large beside the floor, so the joins there are
# asserted safe only; at 131072 the floor dominates and one interval is
# within a floor.
_LAYOUTS = {
    "lone, short": (8192, [(300, None)], False),
    "two short, the joiner leaves first": (8192, [(600, None), (100, 300)], False),
    "two short, the first leaves first": (8192, [(300, None), (500, 200)], False),
    "three short": (8192, [(700, None), (400, 200), (100, 300)], False),
    "two near the floor": (4096, [(3832, None), (40, 3760)], False),
    "three near the floor": (4096, [(3832, None), (400, 3600), (100, 3650)], False),
    "two short, a large floor": (131072, [(200, None), (300, 150)], True),
    "three short, a large floor": (
        131072,
        [(300, None), (400, 100), (300, 200)],
        True,
    ),
}


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("scenario", list(_LAYOUTS))
def test_rows_of_either_layout_stay_within_their_charges(monkeypatch, scenario, packed):
    """Item 1 (fix round 2) on the real engine and allocator, on both cache
    layouts: lone, two and three rows, short and near the floor.  At every
    step of the ledger the true peak is within the charges in force; where
    the scenario says so, one step is within a floor of them, so charges
    smaller by one floor would fail."""
    capacity, rows, tight = _LAYOUTS[scenario]
    active, cached = mx.get_active_memory, mx.get_cache_memory
    finished, clients = [], []
    deadline = time.monotonic() + _SCENARIO_SECONDS
    with _long_worker(monkeypatch, capacity, packed) as (worker, patch):
        patch.setattr(mx, "get_active_memory", active)
        patch.setattr(mx, "get_cache_memory", cached)
        pool = worker.worker_admission.pool
        pool.limit_bytes = 1 << 40
        meter = _Meter(worker, patch, active)
        floor = pool.floor_bytes
        gate = _Gate(worker, [start for _, start in rows], deadline)
        for name, (budget, start) in zip("ABC", rows):
            gate.wait(start)
            clients.append(_Client(worker, name, budget, finished))
        for client in clients:
            client.thread.join(max(0.1, deadline - time.monotonic()))
            assert not client.thread.is_alive(), f"{client.name} did not end"
            assert client.error is None and client.tokens == client.budget
    assert [d[0] for d in meter.decisions] == ["admit"] * len(rows)
    meter.check(floor, tight=floor if tight else float("inf"))
    # The layout is read from the cache the model makes, not its name.
    assert (pool.pinned_floor_bytes > 0) == packed


def test_a_continuation_paused_before_its_first_token_is_charged_like_new_work(
    monkeypatch,
):
    """Item 2 (fix round 2): paused before its first decode token, a
    continuation holds its prompt inputs, no KV (``suspend`` returns the
    queued sequence); resumed, it prefills again into a whole floor, so it is
    charged like new work and nothing it holds is taken off."""
    deadline = time.monotonic() + _SCENARIO_SECONDS
    with _long_worker(monkeypatch, 8192) as (worker, patch):
        admission = worker.worker_admission
        seen = []
        charge_for = admission.charge_for

        def spy(**kw):
            seen.append(charge_for(**kw))
            return seen[-1]

        admission.charge_for = spy
        session = sessions.InferenceSession()
        session.owner = worker
        engine = generation.BatchGenerator
        insert, hit = engine.insert, Event()

        def paused_insert(this, *a, **k):
            out = insert(this, *a, **k)
            session.pause(session.lease)  # before any decode step
            hit.set()
            return out

        patch.setattr(engine, "insert", paused_insert)
        args = Args(max_tokens=20, temperature=0, logit_bias=dict(_NO_STOP))
        worker.generate("word11 word12 word13", None, None, args, session=session)
        _until(lambda: hit.is_set() and admission.paused, deadline)
        patch.setattr(engine, "insert", insert)
        lease = session.claim()
        got = list(session.reader(0, lease, timeout=30))
        assert len(got) >= 1
        floor = admission.pool.floor_bytes
    first, resumed = seen[0], seen[-1]
    assert len(seen) >= 2
    assert resumed.holds == 0 and resumed.kv >= floor
    assert resumed.nbytes == first.nbytes  # like new work: the same charge


def test_without_the_serial_policy_nothing_changes(monkeypatch, capsys):
    """APC off: no ledger, no request named for a memory line, no memory
    line, and the batch engine still gets the APC manager (here none)."""
    with _tiny_worker(False) as (worker, _):
        assert worker.__dict__.get("worker_admission") is None
        args = Args(max_tokens=3)
        generation.name_request_for_policy(args, "cmpl-x")
        assert args.serial_request_id is None
        body = dict(model="oracle-qwen", prompt="word1 word2", max_tokens=3)
        assert _post("/v1/completions", body).status_code == 200
    assert not _memory_lines(capsys.readouterr().err)


def test_the_tower_charge_bounds_the_allocators_peak():
    """The tiny Qwen 3.5 vision tower (two layers kept, four heads): the bound
    from config and arrays against the allocator's peak, over patch counts
    whose score matrices dominate and ones whose activations do."""
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.models.qwen3_5.config import VisionConfig
    from mlx_vlm.tests.test_native_retention_capacity import tiny_model

    text = tiny_model().config.text_config
    vision = VisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        out_hidden_size=32,
        num_heads=4,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    model = Model(
        ModelConfig(
            text_config=text, vision_config=vision, model_type="qwen3_5", vocab_size=256
        )
    )
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    with mx.stream(mx.cpu):
        for grid in ((1, 8, 8), (1, 32, 32), (2, 16, 16)):
            n = grid[0] * grid[1] * grid[2]
            pixels = mx.random.normal((n, 3 * 2 * 14 * 14)).astype(mx.float16)
            grids = mx.array([list(grid)])
            mx.eval(pixels, grids)
            mx.synchronize()
            mx.clear_cache()
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            out = model.vision_tower(pixels, grids)
            mx.eval(out)
            peak = mx.get_peak_memory() - before
            del out
            bound = admission.media_bytes(
                model, {"pixel_values": pixels, "image_grid_thw": grids}
            )
            assert peak <= bound <= 8 * peak + (8 << 20), (grid, peak, bound)
    # A tower config naming no width or depth: a multiple of its input.
    blind = NS(config=NS(vision_config=NS(), text_config=text))
    pixels = mx.zeros((4, 3, 28, 28))
    assert admission.media_bytes(blind, {"pixel_values": pixels}) == (
        admission.UNBOUNDED_TOWER_FACTOR * pixels.nbytes + (4 << 20)
    )


# The served picture tower (width 1152, 27 layers, 16 heads of 72, bf16,
# MLP 4304): the allocator's peak above active (GB) per patch count, measured
# with the tower's 0.92 GB of weights resident before.
_SERVED_PEAKS = {
    256: 0.28,
    1024: 0.92,
    4096: 0.98,
    8160: 1.03,
    16000: 1.15,
    32640: 2.05,
    65536: 4.12,
}


class _FusedAttention(nn.Module):
    """A tower attention that calls the fused kernel (as the served one)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def __call__(self, q, k, v):
        return ensure_fused_sdpa(q, k, v, 1.0)


class _DirectAttention(_FusedAttention):
    def __call__(self, q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0)


class _ManualAttention(_FusedAttention):
    def __call__(self, q, k, v):
        return mx.softmax(q @ k.swapaxes(-1, -2), axis=-1) @ v


class _Tower(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attn = attention()


def _served(attention=_FusedAttention, dtype=mx.bfloat16):
    tower = _Tower(attention)
    tower.set_dtype(dtype)
    vision = NS(
        hidden_size=1152,
        depth=27,
        num_heads=16,
        head_dim=72,
        intermediate_size=4304,
        patch_size=14,
    )
    return NS(config=NS(vision_config=vision, text_config=NS()), vision_tower=tower)


def _picture(model, n):
    pixels = mx.zeros((n, 3 * 14 * 14), mx.bfloat16)
    inputs = {"pixel_values": pixels, "image_grid_thw": mx.array([[1, 1, n]])}
    return admission.media_bytes(model, inputs)


def test_the_tower_charge_follows_the_served_towers_measured_peak(monkeypatch):
    """Item 1: a tower that calls the fused kernel is not charged the score
    matrix; its activations count in its own dtype, with the work in flight
    (about 1 GB, never more than all its layers' work).  On the served
    tower's measured peaks the charge is never below the peak, and at most
    3.5 times it from 1024 patches on (in GB and in GiB alike)."""
    monkeypatch.setattr(admission, "_fused_device", lambda: True)
    model = _served()
    for n, peak in _SERVED_PEAKS.items():
        charge = _picture(model, n)
        assert charge >= peak * 2**30, (n, charge)
        if n >= 1024:
            assert charge <= 3.5 * peak * 1e9, (n, charge)
    # A tiny picture never reaches the in-flight constant.
    assert _picture(model, 16) < 64 << 20


def test_a_tower_that_holds_the_score_matrix_is_charged_it(monkeypatch):
    """Item 1: the score term stays for a tower whose attention is not fused:
    one that computes its softmax itself, one that calls the kernel directly
    at a head dimension it does not take (72), any tower on the CPU (the
    kernel falls back there), and a model whose tower module cannot be read
    (counted in fp32, the safe side)."""
    n = 16000
    scores = 2 * 16 * n * n * 2  # scores and probabilities, bf16
    monkeypatch.setattr(admission, "_fused_device", lambda: True)
    fused = _picture(_served(), n)
    assert _picture(_served(_ManualAttention), n) >= fused + scores
    assert _picture(_served(_DirectAttention), n) >= fused + scores
    monkeypatch.setattr(admission, "_fused_device", lambda: False)
    assert _picture(_served(), n) >= fused + scores
    blind = _served()
    del blind.vision_tower
    assert _picture(blind, n) >= fused + 2 * scores  # the scores in fp32
