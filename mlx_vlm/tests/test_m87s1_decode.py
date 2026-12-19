"""M87 stage 1, scope 5 (D4): the decode / verify working set is admitted first.

``generate_step`` calls the serial decode admission once, after the prompt is
in the cache and before the first decode step or MTP verify block writes
anything past it.  A refusal raises before any token is produced or written.
The tiny hybrid model and scripted MTP drafter are the MTP exactness fakes.
"""

import importlib

import mlx.core as mx
import pytest
from test_mtp_exactness import PICKS, PROMPT, deployed_sampling, mtp_drafter
from test_mtp_stop_state import BLOCK, N, Tokenizer, fake_model, hybrid_lm

from mlx_vlm import apc
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.generate.dispatch import stream_generate

ar = importlib.import_module("mlx_vlm.generate.ar")
spec_utils = importlib.import_module("mlx_vlm.speculative.utils")

_LM = hybrid_lm(logit_scale=4.0)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with mx.stream(mx.cpu):
        yield


def _kv_offsets(cache):
    return sorted({int(c.offset) for c in cache if type(c).__name__ == "KVCache"})


def _stream(admission, *, mtp, **extra):
    kwargs = dict(
        **extra,
        input_ids=mx.array([PROMPT], dtype=mx.int32),
        prompt_cache_state=PromptCacheState(),
        max_tokens=N,
        prefill_step_size=None,
        seed=5,
        _serial_decode_admission=admission,
        **deployed_sampling(PICKS[0]),
    )
    if mtp:
        kwargs.update(
            draft_model=mtp_drafter(_LM), draft_kind="mtp", draft_block_size=BLOCK
        )
    return stream_generate(fake_model(_LM), Tokenizer(()), "", **kwargs)


@pytest.mark.parametrize("mtp", [False, True])
def test_admission_runs_once_before_the_first_decode_or_verify_write(mtp, monkeypatch):
    events = []
    rounds = spec_utils.run_speculative_rounds

    def spy_rounds(*a, **kw):
        events.append("verify")
        yield from rounds(*a, **kw)

    monkeypatch.setattr(ar, "run_speculative_rounds", spy_rounds)

    def admission(prompt_cache, offset, rows, budget):
        events.append(("admit", offset, rows, budget, _kv_offsets(prompt_cache)))

    chunks = list(_stream(admission, mtp=mtp))
    assert chunks and chunks[-1].finish_reason
    want_rows = ar._serial_decode_rows(mtp_drafter(_LM), "mtp", BLOCK) if mtp else 1
    # Exactly one charge, at the prompt boundary, before any verify block; it
    # carries the resolved generation budget (C462 follow-up 3).
    assert events[0] == ("admit", len(PROMPT), want_rows, N, [len(PROMPT)])
    assert events[1:] == (["verify"] if mtp else [])


@pytest.mark.parametrize("mtp", [False, True])
def test_the_decode_window_opens_at_the_first_decode_or_verify_op(mtp, monkeypatch):
    """Sol 5: the decode window opens once the prompt step is done and before
    the decode admission and the first decode / MTP verify op (an MTP verify
    block before the first yield is decode, not prefill)."""
    events = []
    rounds = spec_utils.run_speculative_rounds

    def spy_rounds(*a, **kw):
        events.append("verify")
        yield from rounds(*a, **kw)

    monkeypatch.setattr(ar, "run_speculative_rounds", spy_rounds)

    def admission(prompt_cache, offset, rows, budget):
        events.append("admit")

    stream = _stream(
        admission, mtp=mtp, _serial_decode_begin=lambda: events.append("decode")
    )
    chunks = list(stream)
    assert chunks and chunks[-1].finish_reason
    # Opened exactly once, before the decode charge and the first verify block.
    assert events == ["decode", "admit"] + (["verify"] if mtp else [])


@pytest.mark.parametrize("mtp", [False, True])
def test_a_refused_decode_charge_writes_nothing_past_the_prompt(mtp):
    seen = {}

    def refuse(prompt_cache, offset, rows, budget):
        seen["cache"] = prompt_cache
        raise apc.APCAdmissionError("Insufficient memory for the serial decode")

    stream = _stream(refuse, mtp=mtp)
    with pytest.raises(apc.APCAdmissionError):
        next(stream)
    assert _kv_offsets(seen["cache"]) == [len(PROMPT)]


def test_mtp_verify_rows_cover_the_block_and_the_widened_rotating_buffer():
    drafter = mtp_drafter(_LM)
    configured = int(drafter.config.block_size)
    rows = ar._serial_decode_rows(drafter, "mtp", BLOCK)
    assert rows >= max(configured, BLOCK) + 1
    assert rows >= max(32, min(128, max(configured, BLOCK) * 8))
    assert ar._serial_decode_rows(None, None, None) == 1
