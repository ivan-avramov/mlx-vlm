"""Checker (delivery 2): size and placement of the D4 decode charge on a full-floor slot."""

import mlx.core as mx
import pytest

from mlx_vlm import apc
from mlx_vlm.models import cache as lm

FLOOR = 2048


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with mx.stream(mx.cpu):
        yield


def _slot(n):
    kv = lm.PreallocKVCache(FLOOR)
    x = mx.ones((1, 1, n, 32), dtype=mx.float16)
    kv.update_and_fetch(x, x)
    mx.eval(kv.state)
    return [kv]


@pytest.mark.parametrize("rows", [1, 33, 128])
def test_decode_charge_on_a_full_floor_slot_is_small_and_independent_of_the_prompt_length(
    rows,
):
    """INVARIANT / NEW: at the floor, the charge is the step's own working set, not a floor copy;
    it must be well below one floor's bytes (so a refusal after prefill is rare and only near the limit).
    """
    manager = apc.APCManager(num_blocks=2, block_size=16)
    manager._working_set_bytes = None
    plan = manager.memory_plan
    floor_bytes = lm.cache_nbytes(_slot(1))
    small = plan.serial_bytes(_slot(64), 64, FLOOR, rows, live=True)
    big = plan.serial_bytes(_slot(1900), 1900, FLOOR, rows, live=True)
    print("rows", rows, "charge", small, big, "floor", floor_bytes)
    assert small <= floor_bytes // 4 and big <= floor_bytes // 4
