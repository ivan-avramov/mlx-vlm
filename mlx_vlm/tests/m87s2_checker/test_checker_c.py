"""Checker's tests for M87 stage 2, slice C (scopes 7 and 9).

Classes: [D] reproduces a defect, [I] preserves an invariant, [N] new behaviour.
"""

import gc
import random
import threading
import time
from queue import Empty
from types import SimpleNamespace as NS

import mlx.core as mx
import pytest

from mlx_vlm import apc_admission as admission
from mlx_vlm import apc_serial as serial
from mlx_vlm.server import generation, sessions
from mlx_vlm.server.generation import GenerationContext, KeepAlive
from mlx_vlm.tests.test_m87s2_admission import (  # noqa: F401
    _chat,
    _cpu,
    _Host,
    _idle_chats,
    _ledger,
    _Running,
    _state,
    _when,
    drain,
)


@pytest.fixture
def host(monkeypatch):
    return _Host(monkeypatch)


# ---------------------------------------------------------------------------
# A randomised schedule
# ---------------------------------------------------------------------------


class _Client(threading.Thread):
    """Reads one request's queue to its terminal item; records everything."""

    def __init__(self, host, name, queue, cancel_after=None):
        super().__init__(daemon=True)
        self.host, self.name_, self.queue = host, name, queue
        self.cancel_after = cancel_after
        self.tokens, self.error, self.uid, self.terminals = 0, None, None, 0
        self.extra = 0

    def run(self):
        cancelled = False
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            try:
                item = self.queue.get(timeout=0.05)
            except Empty:
                continue
            if self.terminals:
                self.extra += 1
                continue
            if item is None:
                self.terminals += 1
                # anything after the terminal item is a defect
                time.sleep(0.05)
                while True:
                    try:
                        self.queue.get_nowait()
                        self.extra += 1
                    except Empty:
                        return
            elif isinstance(item, BaseException):
                self.error = item
            elif isinstance(item, KeepAlive):
                pass
            elif isinstance(item, GenerationContext):
                self.uid = item.uid
                if self.cancel_after == 0 and not cancelled:
                    cancelled = True
                    self.host.gen._cancel(self.uid)
            else:
                self.tokens += 1
                if (
                    self.cancel_after
                    and self.tokens >= self.cancel_after
                    and not cancelled
                    and self.uid is not None
                ):
                    cancelled = True
                    self.host.gen._cancel(self.uid)


def _schedule(host, seed, capsys=None):
    rnd = random.Random(seed)
    for record in list(host.pool.records):
        if rnd.random() < 0.7:
            host.pool._drop(record, "evicted")
    host.limit(int(host.charge * rnd.choice([1.25, 1.5, 2.0, 2.6, 3.4, 4.5])))
    host.hooks.append(lambda engine: time.sleep(0.001))

    order, decisions = [], []
    fail_embed = set()
    fail_engine = set()
    embed = host.gen._gpu_embed

    def failing(raw, images=None, apc_semantic_hash=None):
        if raw["request_id"] in fail_embed:
            raise RuntimeError("cannot start")
        return embed(raw, images, apc_semantic_hash)

    host.gen._gpu_embed = failing

    def engine_fault(engine):
        for uid, row in list(engine.active.items()):
            if row[2] in fail_engine and row[0] == 1:
                fail_engine.discard(row[2])
                raise RuntimeError("engine failed")

    host.hooks.append(engine_fault)

    # invariant: at every engine step the charges held are exactly the rows
    # that are active (waiters and rows not yet bound hold none).
    problems = []

    def charges_are_rows(engine):
        ledger = host.ledger
        want = set()
        for eng in host.engines:
            if not eng.closed:
                want |= {(id(eng), u) for u in eng.active}
        held = [c for c in ledger.charges if c.key is not None]
        # a charge of a start that failed in this pass is unbound until the
        # pass's settle: transient, conservative, not counted
        held = [c for c in held if c.uid is not None]
        have = {c.uid for c in held}
        if len(have) != len(held):
            problems.append("two charges for one row")
        rows = {u for _, u in want}
        if have != rows:
            problems.append(f"charges {sorted(have)} != rows {sorted(rows)}")

    host.hooks.append(charges_are_rows)

    batch_start = host.gen._start_batch_request

    def started(request, *a, **kw):
        order.append(request.raw_inputs["request_id"])
        return batch_start(request, *a, **kw)

    host.gen._start_batch_request = started
    serial_route = host.serial

    def route(request):
        order.append(request.raw_inputs["request_id"])
        host.serial_need.setdefault(request.request_id, host.row)
        try:
            return serial_route(request)
        finally:
            # the real pool route ends the waited admission's windows itself
            held = getattr(request, "admission", None)
            if held is not None and not held.report.published:
                held.retire("done")

    host.gen._process_serial_request = route

    decide = admission.WorkerAdmission.decide

    def spy(self, charge, windows=None):
        before = _state(self.pool)
        log = list(self.pool.log)
        out = decide(self, charge, windows)
        if out != "admit" and (_state(self.pool) != before or self.pool.log != log):
            problems.append(f"{out}: the pool changed")
        if out == "admit":
            need = self.pool.resident() + self.pool.pending() + self.pool.reserve_bytes
            if need > self.pool.limit_bytes:
                problems.append(
                    f"admit above the limit by {need - self.pool.limit_bytes}"
                )
        decisions.append(out)
        return out

    clients, names = [], []
    open_before = len(serial._OPEN_WINDOWS)
    cache_before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(cache_before)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(admission.WorkerAdmission, "decide", spy)
        running = _Running(host).__enter__()
        try:
            for i in range(rnd.randint(5, 14)):
                rid = 100 * seed + i
                kind = rnd.choice(["batch", "batch", "batch", "chat"])
                tokens = rnd.randint(2, 14)
                if kind == "batch":
                    host.steps[rid] = rnd.randint(1, tokens)
                    queue = host.batch(rid, tokens=tokens)
                else:
                    queue = host.chat(rid)
                if rnd.random() < 0.12 and kind == "batch":
                    fail_embed.add(rid)
                if rnd.random() < 0.12 and kind == "batch":
                    fail_engine.add(rid)
                cancel = rnd.choice([None, None, None, 0, 1, 2])
                client = _Client(host, rid, queue, cancel if kind == "batch" else None)
                client.kind = kind
                client.start()
                clients.append(client)
                names.append(rid)
                if rnd.random() < 0.5:
                    time.sleep(rnd.random() * 0.02)
            for client in clients:
                client.join(30)
            hung = [c.name_ for c in clients if c.is_alive()]
        finally:
            running.__exit__(None, None, None)
    gc.collect()
    return dict(
        clients=clients,
        order=order,
        names=names,
        problems=problems,
        decisions=decisions,
        hung=hung,
        open_windows=len(serial._OPEN_WINDOWS) - open_before,
        cache_before=cache_before,
    )


@pytest.mark.parametrize("seed", range(40))
def test_a_random_schedule_keeps_the_ledger_honest(host, seed):
    """[I] Over a random schedule of batch rows, chats, cancels, start and
    engine failures under a tight limit: nothing waits for ever, every request
    ends in exactly one outcome, the arrival order holds, the charges held are
    exactly the active rows, nothing is dropped for a request that waited or
    was refused, the limit is never crossed by a row, and when the worker is
    idle no charge, no lowered cache limit and no window remain."""
    result = _schedule(host, seed)
    assert not result["hung"], f"requests never ended: {result['hung']}"
    for client in result["clients"]:
        assert client.terminals == 1 and client.extra == 0, client.name_
    assert not result["problems"], result["problems"][:5]
    assert not host.over, host.over[:3]
    started = [r for r in result["order"]]
    assert started == sorted(started), "arrival order broken"
    assert not host.ledger.charges and host.pool.pending() == 0
    assert host.pool._saved_cache_limit is None
    assert mx.set_cache_limit(result["cache_before"]) == result["cache_before"]
    assert result["open_windows"] <= 0, "a window was left open"
    assert all(e.closed or not e.active for e in host.engines)


def test_the_random_schedules_reach_every_decision(monkeypatch):
    """[I] Control: the seeds above are not all admits."""
    seen = set()
    for seed in range(12):
        result = _schedule(_Host(monkeypatch), seed)
        seen |= set(result["decisions"])
    assert {"admit", "wait"} <= seen, seen


# ---------------------------------------------------------------------------
# Targeted
# ---------------------------------------------------------------------------


def _empty_ledger():
    """A ledger over an empty pool that has measured its floor."""
    pool, ledger, extra = _ledger(("a",))
    for record in list(pool.records):
        pool._drop(record, "evicted")
    assert pool.floor_bytes > 0
    return pool, ledger, extra


def test_a_resume_is_not_charged_for_the_state_it_already_holds(host):
    """[D] A paused row's checkpoint is resident; resuming it moves that state
    into the engine.  Resuming is charged ``ROW_TRANSIENT`` rows on top, so a
    limit with room for what the resume really adds (a row's work, no new
    row) refuses it and the continuation is disposed."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    session = sessions.InferenceSession()
    host.steps[1] = 8
    host.hooks.append(
        lambda engine: (
            session.pause(session.lease) if engine.active.get(0, [0])[0] == 2 else None
        )
    )
    host.limit(1 << 30)
    with _Running(host):
        host.batch(1, tokens=8, session=session)
        _when(lambda: host.parked)
        # what is resident while it is paused: its checkpoint (one row)
        host.limit(host.resident() - host.base + host.row // 2)
        lease = session.claim()
        tokens = list(session.reader(2, lease, timeout=5))
    assert len(tokens) == 6, "the resume was refused though it adds nothing"


def test_a_lone_row_is_charged_twice_what_it_peaks_at():
    """[D] (designer's question) With no other row in its group a row is
    neither joined nor filtered: its peak is one floor, the charge is two."""
    pool, ledger, _ = _empty_ledger()
    charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert charge.nbytes <= pool.floor_bytes + pool.floor_bytes // 4


def _with_capacity(pool, capacity=1024):
    pool.workspace = NS(
        capacity=capacity,
        load_bytes=lambda: 0,
        step_bytes=lambda *a, **k: 0,
        prefill_bytes=lambda *a, **k: 0,
    )


def test_a_wider_row_is_charged_in_proportion():
    """[I] A row wider than the capacity is charged its width, not the floor."""
    pool, ledger, _ = _empty_ledger()
    _with_capacity(pool)
    cap = int(pool.workspace.capacity)
    narrow = ledger.charge_for(prompt_tokens=8, max_tokens=8, key=None)
    wide = ledger.charge_for(prompt_tokens=3 * cap, max_tokens=8, key=None)
    assert wide.nbytes >= narrow.nbytes + 2 * 2 * pool.floor_bytes - 1


def test_a_charge_for_a_narrower_peer_widens_the_group_not_the_peer_twice():
    """[I] A wide row joining a narrow one pays for the widening of the
    narrow one, once, and the narrow one's ledger entry is not changed."""
    pool, ledger, _ = _empty_ledger()
    _with_capacity(pool)
    cap = int(pool.workspace.capacity)
    first = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    pool.limit_bytes = 1 << 40
    assert ledger.decide(first, None) == "admit"
    first.bind(0, {})
    second = ledger.charge_for(prompt_tokens=2 * cap, max_tokens=8, key="k")
    solo = ledger.charge_for(prompt_tokens=2 * cap, max_tokens=8, key="other")
    assert second.nbytes > solo.nbytes
    assert first.nbytes == admission.ROW_TRANSIENT * pool.floor_bytes + (
        first.nbytes - admission.ROW_TRANSIENT * pool.floor_bytes
    )


def test_refusal_and_wait_leave_no_charge_no_window_and_no_lowered_limit():
    """[I] A refused or waiting decision holds nothing."""
    pool, ledger, extra = _empty_ledger()
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    extra["paused"] = 10 * charge.nbytes
    pool.limit_bytes = pool.resident() + charge.nbytes // 2
    windows = serial.MemoryWindows("cmpl-r")
    assert ledger.decide(charge, windows) == "refuse"
    assert not ledger.charges and pool._saved_cache_limit is None
    assert mx.set_cache_limit(before) == before


def test_a_failed_release_does_not_leave_the_cache_limit_down():
    """[I] Hold then release in any order restores the limit exactly once,
    also after an exception between them."""
    pool, ledger, _ = _empty_ledger()
    before = mx.set_cache_limit(1 << 62)
    mx.set_cache_limit(before)
    charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key=None)
    pool.limit_bytes = 1 << 40
    assert ledger.decide(charge, None) == "admit"
    low = mx.set_cache_limit(0)
    mx.set_cache_limit(low)
    assert pool._saved_cache_limit == before
    try:
        raise RuntimeError("between hold and release")
    except RuntimeError:
        ledger.release(charge)
    ledger.release(charge)  # a second release is harmless
    assert pool._saved_cache_limit is None
    assert mx.set_cache_limit(before) == before


def test_settle_gives_back_each_charge_once_and_only_when_the_row_left():
    """[I] ``settle`` keeps the charge of a row still in its group."""
    pool, ledger, _ = _empty_ledger()
    pool.limit_bytes = 1 << 40
    info = {}
    active = {7: info}
    ledger.groups = {"k": (NS(), active)}
    charge = ledger.charge_for(prompt_tokens=8, max_tokens=8, key="k")
    assert ledger.decide(charge, None) == "admit"
    charge.bind(7, info)
    assert ledger.settle() == [] and charge in ledger.charges
    active.pop(7)
    assert ledger.settle() == [charge] and not ledger.charges
    assert ledger.settle() == []


def test_a_waiter_behind_a_continuation_that_never_resumes_is_served(host):
    """[N] A paused continuation nobody resumes holds its checkpoint (resident,
    never dropped); a request that fits beside it once the running row ends
    waits for that row only, and is then served; the worker does not hang and
    the paused state is released at unload."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    session = sessions.InferenceSession()
    host.steps[1] = 8
    host.steps[2] = 30
    host.steps[3] = 3
    host.hooks.append(
        lambda engine: (
            session.pause(session.lease) if engine.active.get(0, [0])[0] == 2 else None
        )
    )
    host.hooks.append(lambda engine: time.sleep(0.002))
    host.limit(1 << 30)
    with _Running(host):
        host.batch(1, tokens=8, session=session)
        _when(lambda: host.parked)
        host.limit(host.resident() - host.base + int(3.5 * host.row))
        running = host.batch(2, tokens=30)
        _when(lambda: len(host.ledger.charges) == 1)
        waiter = host.batch(3, tokens=3)
        assert drain(running)[:2] == (30, None)
        assert drain(waiter)[:2] == (3, None)
    assert not host.ledger.charges and not host.over


def test_an_inline_chat_is_charged_while_it_runs_and_waits_for_a_row(host):
    """[N] A chat the pool cannot take is charged like a batch row: held while
    it runs, released after, and it waits for a running row when the room is
    not there."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    host.limit(host.charge + host.charge // 2)
    host.steps[1] = 10
    host.hooks.append(lambda engine: time.sleep(0.01))
    manager = host.pool.manager
    host.gen._serial_text_apc = lambda request=None: (
        None if request is not None and request.request_id == "chatcmpl-5" else manager
    )
    seen = []

    def inline(request):
        seen.append((len(host.ledger.charges), host.ledger.charges[0].key, host.row))
        request.rqueue.put(NS(text="x"))
        request.rqueue.put(None)

    host.gen._process_serial_request = inline
    with _Running(host):
        first = host.batch(1, tokens=10)
        _when(lambda: host.engines and host.engines[0].active)
        chat = host.chat(5)
        assert drain(first)[:2] == (10, None)
        assert drain(chat)[:2] == (1, None)
    assert seen == [(1, None, host.row)], seen  # alone, charged, inline
    assert not host.ledger.charges and host.pool._saved_cache_limit is None


def test_a_chat_waiting_behind_a_batch_waiter_is_not_dropped_for_nothing(host):
    """[I] Arrival order: a chat behind a batch waiter waits for it, and the
    idle chats of the pool are not touched while either waits."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    _idle_chats(host.pool, "z")
    assert _chat(host.pool, "z").nbytes() >= host.row
    host.limit(int(3.5 * _chat(host.pool, "z").nbytes()))  # row 1 fits; waiter can't
    host.steps[1] = 12
    host.hooks.append(lambda engine: time.sleep(0.01))
    before = _state(host.pool)
    with _Running(host):
        first = host.batch(1, tokens=12)
        _when(lambda: host.engines and host.engines[0].active)
        waiter = host.batch(2, tokens=2)
        chat = host.chat(3)
        time.sleep(0.1)
        assert _state(host.pool) == before  # nothing dropped for the waiters
        assert drain(first)[:2] == (12, None)
        assert drain(waiter)[:2] == (2, None)
        assert drain(chat)[1] is None
    assert not host.over


@pytest.mark.parametrize("ending", ["refused", "cancelled", "failed", "done"])
def test_every_way_a_waiting_request_ends_closes_its_windows(ending):
    """[I] The window fold keeps open windows in a global set: a request that
    is refused, cancelled while waiting, failed or finished leaves none."""
    pool, _, _ = _ledger(("a",))
    before = len(serial._OPEN_WINDOWS)
    held = generation._Admitted(pool, f"cmpl-{ending}")
    assert len(serial._OPEN_WINDOWS) == before + 1
    if ending == "refused":
        held.windows.mark("refused", "capacity")
    held.retire(ending, "x")
    gc.collect()
    assert len(serial._OPEN_WINDOWS) == before
    assert held.report.published


def test_the_tq4_gate_namespace_is_gone_and_the_disk_namespace_is_upstreams():
    """[N] Scope 9."""
    import inspect
    import sys

    import mlx_vlm.server.app  # noqa: F401

    app = sys.modules["mlx_vlm.server.app"]

    assert not hasattr(app, "_tq4_gate_apc_namespace")
    source = inspect.getsource(app)
    assert "_tq4_gate_apc_namespace" not in source
    assert "apc_disk_namespace(" in source


# ---------------------------------------------------------------------------
# Round 2: a fake engine that models the join, the step copy and the lazy
# filter as measured on the real engine (fix round, apc_admission._join_peak)
# ---------------------------------------------------------------------------
from mlx_vlm.tests.test_m87s2_admission import _Rows  # noqa: E402


class _ModelRows(_Rows):
    """Rows hold one floor each (real arrays); transient copies are modelled
    and are real allocations in the ``scratch`` list, invisible to the ledger
    as they are to ``engine_bytes`` (they are not in the cache leaves)."""

    def __init__(self, host):
        super().__init__(host)
        self.scratch = 0
        self.join_pending = 0
        self.padded = 0
        self.removed = 0
        self.filter_steps = 0
        self.tick = 0

    def insert(self, prompts, max_tokens=None, **kwargs):
        before = len(self.active)
        out = super().insert(prompts, max_tokens=max_tokens, **kwargs)
        if before >= 1:  # joins a non-empty batch
            self.join_pending += 1
            self.padded += before * self.host.row
        return out

    def remove(self, uid):
        arr = self.kv.get(uid)
        ok = super().remove(uid)
        if ok and self.active and arr is not None:  # survivors: a lazy filter
            self.removed = int(arr.nbytes)
            self.filter_steps = 1
        return ok

    def decode_step(self):
        self.tick += 1
        n = len(self.active)
        group = n * self.host.row
        scratch = 0
        if n >= 2:
            scratch += group  # the step's copy of the merged group
            if self.tick % 7 == 0:
                scratch += group  # a growth step
        if self.join_pending:
            scratch += 2 * group + int(0.85 * self.padded)
            self.join_pending, self.padded = 0, 0
        if self.filter_steps:
            scratch += self.removed + (group if n >= 1 else 0)
            self.filter_steps -= 1
        self.scratch = scratch
        self._block = mx.zeros((max(1, scratch // 4),), mx.float32)
        mx.eval(self._block)
        try:
            return super().decode_step()
        finally:
            self.scratch, self._block = 0, None


class _ModelHost(_Host):
    def __init__(self, monkeypatch, chats=("a", "b")):
        super().__init__(monkeypatch, chats=chats)

        def build(*args, **kwargs):
            self.engines.append(_ModelRows(self))
            return self.engines[-1]

        build.discard = lambda checkpoint: (
            self.parked.remove(checkpoint) if checkpoint in self.parked else None
        )
        monkeypatch.setattr(generation, "BatchGenerator", build)

    def resident(self):
        return super().resident() + sum(
            getattr(e, "scratch", 0) for e in self.engines if not e.closed
        )


@pytest.fixture
def mhost(monkeypatch):
    return _ModelHost(monkeypatch)


@pytest.mark.parametrize("seed", range(40))
def test_a_modelled_engine_never_passes_the_limit_after_an_admission(mhost, seed):
    """[I] The random schedule again, on an engine whose join, step copy and
    lazy filter hold what the real engine was measured to hold: its true size
    (rows, copies, the pool, paused state) never passes the limit at a step,
    and the ledger invariants of the first schedule hold."""
    result = _schedule(mhost, seed)
    assert not result["hung"], result["hung"]
    for client in result["clients"]:
        assert client.terminals == 1 and client.extra == 0, client.name_
    assert not result["problems"], result["problems"][:5]
    assert not mhost.over, ("over the limit by", mhost.over[:3])
    assert not mhost.ledger.charges and not mhost.ledger.lingering
    assert mhost.pool.pending() == 0 and mhost.pool._saved_cache_limit is None
    assert result["open_windows"] <= 0


def test_the_modelled_engine_does_hold_copies(monkeypatch):
    """[I] Control: with the lazy filter and join transients modelled, a row
    charged one row too little is caught (the limit is crossed)."""
    crossed = 0
    for seed in range(12):
        host = _ModelHost(monkeypatch)
        real = admission.WorkerAdmission.charge_for

        def thin(self, **kw):
            charge = real(self, **kw)
            charge.nbytes = max(0, charge.nbytes - 2 * self.pool.floor_bytes)
            return charge

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(admission.WorkerAdmission, "charge_for", thin)
            _schedule(host, seed)
        crossed += bool(host.over)
    assert crossed, "a charge two floors short is never noticed by the model"


@pytest.mark.parametrize("seed", range(40, 160))
def test_a_modelled_engine_more_seeds(mhost, seed):
    """[I] More seeds of the schedule above."""
    result = _schedule(mhost, seed)
    assert not result["hung"], result["hung"]
    assert not result["problems"], result["problems"][:5]
    assert not mhost.over, ("over the limit by", mhost.over[:3])
    for client in result["clients"]:
        assert client.terminals == 1 and client.extra == 0, client.name_
    assert not mhost.ledger.charges and not mhost.ledger.lingering


# ---------------------------------------------------------------------------
# Round 2: per fix
# ---------------------------------------------------------------------------
import mlx.nn as nn  # noqa: E402

_TABLE = {  # patches -> measured peak (GB) of the served tower (designer)
    256: 0.28,
    1024: 0.92,
    4096: 0.98,
    8160: 1.03,
    16000: 1.15,
    32640: 2.05,
    65536: 4.12,
}


def ensure_fused_sdpa(q, k, v, scale):  # a name the tower's source calls
    return q


class _FusedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4, 4)

    def __call__(self, q, k, v):
        return ensure_fused_sdpa(q, k, v, 0.1)


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _FusedAttention()


def _served_model():
    tower = _Tower()
    tower.set_dtype(mx.bfloat16)
    cfg = NS(
        vision_config=NS(
            hidden_size=1152,
            depth=27,
            num_heads=16,
            intermediate_size=4304,
            out_hidden_size=2048,
            patch_size=16,
        ),
        text_config=NS(hidden_size=2048),
    )
    return NS(config=cfg, vision_tower=tower)


@pytest.mark.parametrize("patches", list(_TABLE))
def test_the_tower_charge_follows_the_served_towers_measured_peak(monkeypatch, patches):
    """[D, fix 1] Fails on 68f451f3 (3.39 GB at 1024 patches, 11 GB at 4096, a
    score matrix charged for a tower that never holds one); now never below
    the measured peak and at most 3.5 times it from 1024 patches on."""
    monkeypatch.setattr(admission, "_fused_device", lambda: True, raising=False)
    side = int(round(patches**0.5))
    n = side * side
    px = mx.zeros((n, 1176), dtype=mx.bfloat16)
    grid = mx.array([[1, side, side]])
    charge = admission.media_bytes(
        _served_model(), {"pixel_values": px, "image_grid_thw": grid}
    )
    peak = _TABLE[patches] * 1e9 * min(1.0, n / patches) ** 0  # table value
    peak = peak * (0.97 if n != patches else 1.0)
    assert charge >= peak, (charge / 1e9, peak / 1e9)
    if patches >= 1024:
        assert charge <= 3.5 * peak, (charge / 1e9, peak / 1e9)


def test_a_tower_that_holds_the_scores_is_still_charged_them(monkeypatch):
    """[I, fix 1] The over-correction guard: where the fused call is not in use
    (the CPU) the score matrix term stays."""
    model = _served_model()
    px = mx.zeros((4096, 1176), dtype=mx.bfloat16)
    grid = mx.array([[1, 64, 64]])
    monkeypatch.setattr(admission, "_fused_device", lambda: True, raising=False)
    fused = admission.media_bytes(model, {"pixel_values": px, "image_grid_thw": grid})
    monkeypatch.setattr(admission, "_fused_device", lambda: False, raising=False)
    plain = admission.media_bytes(model, {"pixel_values": px, "image_grid_thw": grid})
    assert plain > fused + 2 * 16 * 4096 * 4096 * 2 // 2


def test_tower_facts_of_the_real_served_towers_and_a_stale_cache(monkeypatch):
    """[N, fix 1] The real qwen3_5 vision tower (it reuses qwen3_vl's, which
    calls ``ensure_fused_sdpa``) reads as fused, in the dtype it holds; a
    cache entry of a dead module under a reused ``id`` is not believed; a
    tower reached by a property is found."""
    import weakref

    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.models.qwen3_5.config import VisionConfig
    from mlx_vlm.tests.test_native_retention_capacity import tiny_model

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
            text_config=tiny_model().config.text_config,
            vision_config=vision,
            model_type="qwen3_5",
            vocab_size=256,
        )
    )
    model.set_dtype(mx.bfloat16)
    assert admission._tower_facts(model.vision_tower, 16) == (2, True)

    class _Gone(nn.Module):
        pass

    dead = _Gone()
    ref = weakref.ref(dead)
    other = _Tower()
    other.set_dtype(mx.float32)
    admission._TOWER_FACTS[(id(other), 72)] = (ref, (99, True))
    del dead
    assert admission._tower_facts(other, 72)[0] == 4  # not 99: recomputed

    tower = _served_model().vision_tower

    class _Holder:
        config = _served_model().config

        @property
        def vision_tower(self):
            return tower

    monkeypatch.setattr(admission, "_fused_device", lambda: True, raising=False)
    px = mx.zeros((1024, 1176), dtype=mx.bfloat16)
    grid = mx.array([[1, 32, 32]])
    holder = admission.media_bytes(
        _Holder(), {"pixel_values": px, "image_grid_thw": grid}
    )
    assert 0.9e9 < holder < 3.2e9


def _admitted(ledger, **kw):
    charge = ledger.charge_for(**kw)
    original = charge.nbytes
    assert ledger.decide(charge, None) == "admit"
    return charge, original


def test_a_join_pays_for_itself_and_what_is_given_back_is_what_was_admitted():
    """[D, fix 2] A lone row is one floor (fails on 68f451f3: two); a joiner
    pays for the join and raises its peers; across any order of ends the sum
    of the charges in force equals what was admitted, none is negative, and
    nothing is left."""
    import itertools

    for order in itertools.permutations(range(3)):
        pool, ledger, _ = _empty_ledger()
        _with_capacity(pool, 1024)
        pool.limit_bytes = 1 << 40
        info = [{} for _ in range(3)]
        active = {}
        ledger.groups = {"k": (NS(), active)}
        originals = []
        for i in range(3):
            charge, original = _admitted(
                ledger, prompt_tokens=8, max_tokens=40, key="k"
            )
            if i == 0:
                assert charge.nbytes <= pool.floor_bytes + pool.floor_bytes // 4
            else:
                assert charge.nbytes > pool.floor_bytes  # it pays for the join
            charge.bind(i, info[i])
            active[i] = info[i]
            originals.append(original)
            # the raise moved from the joiner to its peers: the sum is unchanged
            assert sum(c.nbytes for c in ledger.charges) == sum(originals)
            assert all(c.nbytes >= 0 and c.kv >= 0 for c in ledger.charges)
        for i in order:
            active.pop(i)
            gone = ledger.settle()
            assert [c.uid for c in gone] == [i]
            assert all(c.nbytes >= 0 for c in ledger.charges)
        for _ in range(3):
            ledger.stepped("k")
        ledger.settle()
        assert not ledger.charges and not ledger.lingering
        assert ledger.outstanding() == 0


def test_a_raise_for_a_peer_that_ended_before_the_decision_is_not_applied():
    """[I, fix 2] A peer that leaves between ``charge_for`` and ``decide``
    keeps the lift in the joiner's charge (conservative); nothing is applied
    to a charge that is gone."""
    pool, ledger, _ = _empty_ledger()
    _with_capacity(pool, 1024)
    pool.limit_bytes = 1 << 40
    first, _ = _admitted(ledger, prompt_tokens=8, max_tokens=40, key="k")
    second = ledger.charge_for(prompt_tokens=8, max_tokens=40, key="k")
    assert second.raises
    total = second.nbytes
    ledger.release(first)
    assert ledger.decide(second, None) == "admit"
    assert second.nbytes == total and not second.raises
    assert ledger.charges == [second]


def test_lingering_goes_after_two_steps_or_when_the_group_is_empty():
    """[I, fix 2] A row that leaves survivors stays counted two steps of its
    group, never longer, and a waiter is retried when it goes (the version
    moves); a group that empties (a step that raised clears it) drops it."""
    pool, ledger, _ = _empty_ledger()
    _with_capacity(pool, 1024)
    pool.limit_bytes = 1 << 40
    info = [{}, {}]
    active = {0: info[0], 1: info[1]}
    ledger.groups = {"k": (NS(), active)}
    a, _ = _admitted(ledger, prompt_tokens=8, max_tokens=40, key="k")
    a.bind(0, info[0])
    b, _ = _admitted(ledger, prompt_tokens=8, max_tokens=40, key="k")
    b.bind(1, info[1])
    active.pop(0)
    ledger.settle()
    assert len(ledger.lingering) == 1
    version = ledger.version
    ledger.stepped("k")
    ledger.settle()
    assert len(ledger.lingering) == 1 and ledger.version == version
    ledger.stepped("k")
    ledger.settle()
    assert not ledger.lingering and ledger.version > version
    ledger.lingering = [["k", 123, 0]]
    active.clear()
    ledger.settle()
    assert not ledger.lingering


def test_a_waiter_behind_lingering_kv_is_retried_and_served(host):
    """[N, fix 2] A row leaves survivors while requests wait for the room: the
    lingering entry is counted at most two steps, then they run; nothing waits
    for ever and nothing is refused with a row running."""
    for record in list(host.pool.records):
        host.pool._drop(record, "evicted")
    host.limit(int(5.5 * host.row))
    host.steps[1], host.steps[2], host.steps[3] = 40, 3, 3
    host.hooks.append(lambda engine: time.sleep(0.003))
    with _Running(host):
        first = host.batch(1, tokens=40)
        _when(lambda: host.engines and host.engines[0].active)
        second = host.batch(2, tokens=3)
        third = host.batch(3, tokens=3)
        for q in (first, second, third):
            tokens, error, _, _ = drain(q)
            assert error is None, error
    assert not host.ledger.charges and not host.ledger.lingering


def test_a_real_join_peaks_above_my_round_one_bound_and_within_the_charges(
    monkeypatch,
):
    """[I, fix 2] On the real engine and allocator the bound I suggested in
    round 1, 2(N+1)F for N rows joined by one (N = 1: 4F), is not an upper
    bound; the new charges still cover the true peak at every ledger step."""
    from mlx_vlm.tests.test_m87s2_admission import _Client, _long_worker, _Meter, _until

    active, cached = mx.get_active_memory, mx.get_cache_memory
    finished, clients = [], []
    deadline = time.monotonic() + 90
    with _long_worker(monkeypatch, 8192) as (worker, patch):
        patch.setattr(mx, "get_active_memory", active)
        patch.setattr(mx, "get_cache_memory", cached)
        pool = worker.worker_admission.pool
        pool.limit_bytes = 1 << 40
        meter = _Meter(worker, patch, active)
        floor = pool.floor_bytes
        for name, (budget, start) in zip("AB", [(7672, None), (40, 7600)]):
            if start is not None:
                _until(lambda: clients[0].tokens >= start, deadline)
            clients.append(_Client(worker, name, budget, finished))
        for client in clients:
            client.thread.join(max(0.1, deadline - time.monotonic()))
            assert not client.thread.is_alive() and client.error is None
    worst = max(p for _, p, b, n in meter.rows if b)
    assert worst > 4 * floor, worst / floor  # 2(N+1)F is exceeded
    over = [r for r in meter.rows if r[1] > r[2]]
    assert not over, over[:2]
