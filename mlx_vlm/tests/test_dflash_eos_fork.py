"""The server's speculative rounds give the DFlash loops no EOS set.

Upstream 7de942d0 made the direct DFlash rounds stop at the model's EOS. That
code has three defects (docs/upstream-bugs.md, item 27), and it runs only when
an EOS set is given. ``generate_step`` gives one; the server's rounds do not,
and stop through ``stop_check``. If this changes, item 27 reaches the server.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest

import mlx_vlm.speculative.utils as speculative_utils


@pytest.mark.parametrize("batch_size", [1, 2])
def test_server_rounds_give_dflash_no_eos_set(monkeypatch, batch_size):
    calls = []

    def single(*args, **kwargs):
        calls.append(kwargs)
        yield 11, None

    def batch(*args, **kwargs):
        calls.append(kwargs)
        yield [11] * batch_size, None

    monkeypatch.setattr(speculative_utils, "_dflash_rounds", single)
    monkeypatch.setattr(speculative_utils, "_dflash_rounds_batch", batch)
    steps = list(
        speculative_utils.run_speculative_server_rounds(
            SimpleNamespace(config=SimpleNamespace(eos_token_id=99)),
            SimpleNamespace(),
            [],
            mx.zeros((batch_size, 1, 1)),
            draft_kind="dflash",
            first_bonus=mx.full((batch_size,), 10, dtype=mx.int32),
            max_tokens=8,
            sampler=lambda logits: mx.argmax(logits, axis=-1),
            greedy_sampling=True,
            eos_token_ids={99},
            stop_check=lambda row, token: False,
        )
    )
    assert [tokens for tokens, _ in steps] == [[11] * batch_size]
    assert len(calls) == 1
    assert calls[0].get("eos_token_ids") is None
