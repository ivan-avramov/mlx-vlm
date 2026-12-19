"""Checker (M87 s1, delivery 7, fix round 5 follow-ups 2 and 3), written against the brief before
the final diff was applied and run on the delivery-6 candidate first.

 (1) W1 as behaviour: a speculative verify admission charges the recurrent states every
     gated-delta layer retains until the block commits (threshold sweep, API-neutral call).
 (2) The decode admission carries the request's generation budget (generate_step, a real tiny MTP
     request); the admitter sends verify rows and the drafter only for a speculating request.
 (3) The MTP drafter's cache charge: its reach, the capacity when the budget is unknown, the
     clamp, a live continuation, a refusal that changes nothing.
 (4) Served-path refusals: a gated-delta model without a layer pattern, an MTP drafter without
     its dimensions.

Tests that call an API the delivery-6 candidate lacks fail there with AttributeError / TypeError
(the report says which); the sweeps and the generate_step test fail by assertion.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm import apc_serial as serial
from mlx_vlm.generate import dispatch
from mlx_vlm.tests.m87s1_checker import test_checker_round5 as r5
from mlx_vlm.tests.m87s1_checker.test_checker_round5 import (  # noqa: F401  (autouse fixture)
    CHUNK,
    FLOOR,
    A,
    H,
    N,
    _cpu,
    _layers,
    _park,
    _state,
)

CAP = FLOOR * 2


# ---------------------------------------------------------------------------
# (1) W1 as behaviour
# ---------------------------------------------------------------------------

GDN = dict(
    hidden_size=8,
    num_hidden_layers=8,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=4,
    intermediate_size=8,
    vocab_size=64,
    linear_num_key_heads=2,
    linear_num_value_heads=8,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    full_attention_interval=4,
)
DELTA = 8 * 16 * 16 * 4  # one gated-delta layer's fp32 state
GDN_LAYERS = 8 - 8 // 4  # 6 of 8 layers recurrent


def _gdn_workspace():
    return serial.serial_step_workspace(
        SimpleNamespace(config=SimpleNamespace(**GDN)),
        CAP,
        CHUNK,
        attention_policy="fused_v1",
    )


def test_a_verify_admission_leaves_room_for_the_states_every_recurrent_layer_retains():
    """W1 / INVARIANT: for every threshold, admit_decode of a 5-row verify block either refuses or
    leaves resident + the floor growth + (rows - 1) fp32 states in each of the recurrent layers
    (a lower bound of what the speculative transaction retains) + the allowance <= the threshold.
    """
    rows = 5
    retained = GDN_LAYERS * (rows - 1) * DELTA
    probe, reader = r5._pool(max_hot=2)
    probe.workspace = _gdn_workspace()
    state = _state(A[:300])
    _park(probe, state)
    growth = probe.manager.memory_plan.serial_bytes(
        state.cache, 300, CAP, rows, live=True
    )
    centre = reader() + growth + r5.ALLOWANCE
    admitted, violations = 0, []
    for limit in range(centre, centre + 1_500_000, 4_000):
        pool, reader = r5._pool(max_hot=2, limit=limit)
        pool.workspace = _gdn_workspace()
        st = _state(A[:300])
        _park(pool, st)
        pool.begin_request(None)
        pool.lease = serial.SerialLease(slot=pool.slots[0], route="live", written=True)
        try:
            pool.admit_decode(st.cache, 300, CAP, rows)
        except apc.APCAdmissionError:
            pool.end_request(False)
            continue
        admitted += 1
        if reader() + growth + retained + pool.reserve_bytes > limit:
            violations.append(limit)
        pool.end_request(False)
    assert admitted, "never admitted: the scenario proves nothing"
    assert (
        not violations
    ), f"{len(violations)} admitted thresholds lack the retained states"


# ---------------------------------------------------------------------------
# (2) the admission's fourth argument, and the admitter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mtp", [False, True])
def test_generate_step_hands_the_requests_budget_to_the_decode_admission(mtp):
    """NEW (follow-up 3): the callback is called once with the request's max_tokens as its fourth
    argument, plain and MTP alike (the served path's resolved budget)."""
    from mlx_vlm.tests import test_m87s1_decode as decode

    seen = []

    def admission(prompt_cache, offset, rows, *extra):
        seen.append(extra)

    chunks = list(decode._stream(admission, mtp=mtp))
    assert chunks and chunks[-1].finish_reason
    assert seen == [(decode.N,)]


class _RecordingPool:
    def __init__(self):
        self.calls = []

    def admit_decode(self, prompt_cache, offset, capacity, rows, **kwargs):
        self.calls.append((offset, capacity, rows, kwargs))


def _mtp_model(block=3):
    return SimpleNamespace(config=SimpleNamespace(block_size=block))


def test_the_admitter_sends_verify_rows_and_the_drafter_only_for_a_speculating_request():
    pool = _RecordingPool()
    admit = dispatch._serial_decode_admitter(pool, CAP, _mtp_model(), "mtp", None)
    admit(
        "cache", 100, 32, 77
    )  # an MTP request stages 32 rows, verifies a 3-token block
    admit(
        "cache", 100, 1, 77
    )  # a request that decodes plainly although a drafter is loaded
    (_, _, rows, kw), (_, _, rows1, kw1) = pool.calls
    assert rows == 32 and kw == {"verify_rows": 3, "drafter": True, "budget": 77}
    assert rows1 == 1 and kw1 == {"verify_rows": 1, "drafter": False, "budget": 77}
    plain = _RecordingPool()
    dispatch._serial_decode_admitter(plain, CAP, None, None, None)("cache", 100, 1, 9)
    assert plain.calls[0][3] == {"verify_rows": 1, "drafter": False, "budget": 9}


def test_the_admitter_charges_no_drafter_for_other_speculation_kinds():
    pool = _RecordingPool()
    proposer = SimpleNamespace(max_draft=8)
    dispatch._serial_decode_admitter(pool, CAP, proposer, "suffix", None)("c", 10, 9, 5)
    dflash = SimpleNamespace(config=SimpleNamespace(block_size=4))
    dispatch._serial_decode_admitter(pool, CAP, dflash, "dflash", None)("c", 10, 5, 5)
    (_, _, _, suffix), (_, _, _, other) = pool.calls
    assert suffix["drafter"] is False and suffix["verify_rows"] == 9
    assert other["drafter"] is False and other["verify_rows"] == 5


# ---------------------------------------------------------------------------
# (3) the drafter's cache charge
# ---------------------------------------------------------------------------

DRAFTER = dict(
    layers=1,
    kv_heads=4,
    head_dim=64,
    hidden=8,
    intermediate=8,
    query_heads=2,
    vocab=64,
    prefill_step=CHUNK,
    dtype_bytes=2,
)
TOKEN = 1 * 2 * 4 * 64 * 2  # K and V, 4 heads x 64, bf16, one layer = 1024 B per token


def _min_limit(offset=300, budget=None, *, drafter=True, block=3, rows=3):
    """The smallest threshold at which a decode admission is granted (monotone: binary search)."""

    def admits(limit):
        pool, _ = r5._pool(max_hot=2, limit=limit)
        if drafter:
            pool.drafter = serial.SerialDrafterCache(**DRAFTER)
        st = _state(A[:300])
        _park(pool, st)
        pool.begin_request(None)
        pool.lease = serial.SerialLease(slot=pool.slots[0], route="live", written=True)
        options = {"verify_rows": block, "drafter": True, "budget": budget}
        try:
            pool.admit_decode(
                st.cache, offset, CAP, rows, **(options if drafter else {})
            )
        except apc.APCAdmissionError:
            return False
        finally:
            pool.end_request(False)
        return True

    low, high = 0, 1 << 28
    assert admits(high), "never admitted"
    while high - low > 256:
        mid = (low + high) // 2
        low, high = (low, mid) if admits(mid) else (mid, high)
    return high


def test_the_drafters_charge_is_at_least_what_it_must_hold_and_below_the_capacity():
    """INVARIANT (reach): the drafter holds the request's generated tokens, so its charge is at
    least budget x token bytes; a request with a small budget is charged its reach, not the
    capacity."""
    base = _min_limit(drafter=False)
    small = _min_limit(budget=64) - base
    assert small >= TOKEN * 64
    assert (
        small < TOKEN * CAP // 2
    ), "a 64-token budget was charged like the whole capacity"


def test_an_unknown_budget_charges_the_whole_capacity_and_a_huge_budget_is_clamped_to_it():
    """NEW (follow-up 3): None is never guessed; a budget beyond the capacity (the context left is
    never more than it) is charged as the capacity, not beyond."""
    base = _min_limit(drafter=False)
    unknown = _min_limit(budget=None) - base
    huge = _min_limit(budget=10**9) - base
    assert unknown >= TOKEN * CAP
    assert abs(huge - unknown) <= 512


def test_a_live_continuation_of_a_long_chat_is_charged_its_reach_not_its_offset():
    """NEW: the drafter's prompt part is the last prompt step, not the chat: a continuation at
    offset 2000 pays the same drafter charge as one at 300 for the same budget."""
    short = _min_limit(offset=300, budget=64) - _min_limit(offset=300, drafter=False)
    long = _min_limit(offset=2000, budget=64) - _min_limit(offset=2000, drafter=False)
    assert abs(long - short) <= 2 * TOKEN


def test_a_refused_drafter_charge_changes_nothing():
    """NEW: a charge that cannot fit (the whole capacity, a threshold below it) refuses before any
    allocation and leaves slots and warm entries as they were."""
    limit = _min_limit(budget=None) - TOKEN * 64
    pool, _ = r5._pool(max_hot=2, limit=limit)
    pool.drafter = serial.SerialDrafterCache(**DRAFTER)
    st = _state(A[:300])
    _park(pool, st)
    pool.begin_request(None)
    pool.lease = serial.SerialLease(slot=pool.slots[0], route="live", written=True)
    before = (len(pool.slots), len(pool.manager._exact_cache), st.cache is not None)
    with pytest.raises(apc.APCAdmissionError):
        pool.admit_decode(
            st.cache, 300, CAP, 3, verify_rows=3, drafter=True, budget=None
        )
    assert (
        len(pool.slots),
        len(pool.manager._exact_cache),
        st.cache is not None,
    ) == before


# ---------------------------------------------------------------------------
# (4) served-path refusals and the built pool
# ---------------------------------------------------------------------------


@pytest.fixture
def env(monkeypatch):
    from mlx_vlm.tests import test_m87s1_config as cfg

    for name in cfg.CAPACITY + (serial.MAX_HOT_ENV, serial.MEMORY_LIMIT_ENV):
        monkeypatch.delenv(name, raising=False)
    for name in ("MLX_VLM_TQ4_ATTENTION", "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"):
        monkeypatch.delenv(name, raising=False)
    for name, value in cfg.SERIAL_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        serial, "measure_floor_bytes", lambda model, capacity, **kw: 3 << 30
    )
    monkeypatch.setenv(serial.MEMORY_LIMIT_ENV, "45")
    monkeypatch.setattr(mx, "get_active_memory", lambda: 20 << 30)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    return monkeypatch


def _host(manager, model, draft_model=None, draft_kind=None):
    return SimpleNamespace(
        serial_prefix_policy=lambda: True,
        _serial_text_apc=lambda request=None: manager,
        model=model,
        kv_bits=None,
        draft_model=draft_model,
        draft_kind=draft_kind,
    )


def _build(model, **kw):
    from mlx_vlm.server import generation

    manager = apc.from_env()
    return manager, generation.ResponseGenerator._build_serial_pool(
        _host(manager, model, **kw)
    )


def _text(**override):
    config = {k: v for k, v in GDN.items() if k != "full_attention_interval"}
    config.update(override)
    return SimpleNamespace(config=SimpleNamespace(**config))


def _mtp_drafter(**override):
    config = dict(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=256,
        block_size=3,
        mtp_num_hidden_layers=1,
    )
    config.update(override)
    return SimpleNamespace(
        config=SimpleNamespace(**config),
        layers=[object()],
        norm=SimpleNamespace(weight=mx.zeros((4,), dtype=mx.bfloat16)),
    )


def test_a_gated_delta_model_without_a_layer_pattern_is_refused_at_load(env):
    manager = apc.from_env()
    from mlx_vlm.server import generation

    with pytest.raises(
        serial.APCSerialFeasibilityError, match="full_attention_interval"
    ):
        generation.ResponseGenerator._build_serial_pool(_host(manager, _text()))
    assert manager.serial_pool is None


def test_the_layer_pattern_decides_the_recurrent_layers_never_the_layer_count(env):
    interval = _text(full_attention_interval=4)
    _, pool = _build(interval)
    assert pool.workspace.recurrent_layers == 6
    types = ["linear_attention"] * 5 + ["full_attention"] * 3
    _, pool = _build(_text(layer_types=types))
    assert pool.workspace.recurrent_layers == 5
    attention_only = SimpleNamespace(
        config=SimpleNamespace(
            **{k: v for k, v in GDN.items() if not k.startswith("linear_")}
        )
    )
    _, pool = _build(attention_only)
    assert pool.workspace.recurrent_layers == 0


def test_an_mtp_drafter_without_its_dimensions_is_refused_and_a_complete_one_is_charged(
    env,
):
    from mlx_vlm.server import generation

    model = _text(full_attention_interval=4)
    manager = apc.from_env()
    for missing in ("hidden_size", "num_attention_heads"):
        broken = _mtp_drafter(**{missing: 0})
        with pytest.raises(serial.APCSerialFeasibilityError, match=missing):
            generation.ResponseGenerator._build_serial_pool(
                _host(manager, model, draft_model=broken, draft_kind="mtp")
            )
        assert manager.serial_pool is None
    _, pool = _build(model, draft_model=_mtp_drafter(), draft_kind="mtp")
    assert (
        pool.drafter is not None and pool.drafter.token_bytes == 4096
    )  # V: 4 x 256 bf16
    # No MTP drafter, no drafter charge; another kind's drafter is not refused for MTP's dimensions.
    _, pool = _build(model)
    assert pool.drafter is None
    _, pool = _build(
        model, draft_model=_mtp_drafter(hidden_size=0), draft_kind="dflash"
    )
    assert pool.drafter is None
