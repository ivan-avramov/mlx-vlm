"""The DFlash round loops as the server runs them (docs/upstream-bugs.md, item 27).

Real loops, a stand-in verifier and drafter, a real cache. The server's wrapper
gives the loops no EOS set: it stops through ``stop_check``. The loops commit an
accepted block before they emit it, so a cache can hold tokens that were never
emitted. The server drops the cache of a batch that ended; a direct caller that
keeps its cache has those tokens in it.
"""

from types import SimpleNamespace

import mlx.core as mx
import pytest

import mlx_vlm.speculative.utils as speculative_utils
from mlx_vlm.generate.ar import SpeculativeGenerationBatch
from mlx_vlm.models.cache import KVCache

EOS = 99
PROMPT = 5  # tokens in the cache before the first round


class Verifier:
    """Appends what it is given to every cache, as a forward pass does."""

    def __call__(self, inputs, cache=None, **kwargs):
        rows, length = inputs.shape
        for entry in cache:
            zeros = mx.zeros((rows, 1, length, 4))
            entry.update_and_fetch(zeros, zeros)
        return SimpleNamespace(
            logits=mx.zeros((rows, length, 128)),
            hidden_states=[mx.zeros((rows, length, 1))],
            gdn_states=None,
        )

    def rollback_speculative_cache(self, caches, state, accepted, block, *rest):
        for entry in caches:
            entry.trim(block - 1 - int(accepted))


class Drafter:
    config = SimpleNamespace(target_layer_ids=[0], block_size=4)

    def reset(self, model):
        self.accept_lens = []
        self.draft_lens = []
        return []

    def make_cache(self):
        return []

    def draft_block(self, *args, **kwargs):
        return mx.array([[EOS, 21, 22]])


def accepts_the_whole_block(logits):
    """The target agrees with all three drafts and adds 23."""
    return mx.array([[EOS, 21, 22, 23]] * logits.shape[0])


def cache_of(rows=1):
    cache = KVCache()
    zeros = mx.zeros((rows, 1, PROMPT, 4))
    cache.update_and_fetch(zeros, zeros)
    return cache


def server_rounds(cache, stop_check, rows=1, eos_token_ids=None):
    model = SimpleNamespace(
        language_model=Verifier(), config=SimpleNamespace(eos_token_id=EOS)
    )
    return speculative_utils.run_speculative_server_rounds(
        model,
        Drafter(),
        [cache],
        mx.zeros((rows, 1, 1)),
        draft_kind="dflash",
        first_bonus=mx.full((rows,), 10, dtype=mx.int32),
        max_tokens=6,
        sampler=accepts_the_whole_block,
        greedy_sampling=True,
        stop_check=stop_check,
        # The server passes None (ar.SpeculativeGenerationBatch._start_rounds).
        eos_token_ids=eos_token_ids,
    )


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("given", [None, {EOS}], ids=["as-the-server", "a-set"])
def test_the_servers_rounds_stop_by_stop_check_alone(rows, given):
    """Neither the model's EOS nor a set given to the wrapper ends them: the
    EOS code of 7de942d0 is not run here."""
    rounds = server_rounds(cache_of(rows), lambda row, token: False, rows, given)
    steps = [tokens for tokens, _ in rounds]
    emitted = [step[0] for step in steps]
    assert emitted[:4] == [EOS, 21, 22, 23]
    assert len(emitted) == 5  # max_tokens, counting the first token
    assert all(len(set(step)) == 1 for step in steps)


def test_the_servers_round_has_committed_its_block_when_stop_check_ends_it():
    """Not a contract: item 27's first defect as the server's loop shows it.

    The round commits 10, EOS, 21, 22 and then emits EOS, where ``stop_check``
    ends it. When this fails the defect is gone: correct item 27.
    """
    cache = cache_of()
    rounds = server_rounds(cache, lambda row, token: token == EOS)
    assert [tokens[0] for tokens, _ in rounds] == [EOS]
    assert cache.offset - PROMPT == 4  # the first token, EOS and two more


def test_the_servers_batch_drops_that_cache_when_it_ends():
    """Why the committed block does no harm there: nothing reads the cache again."""
    cache = cache_of()
    batch = SpeculativeGenerationBatch(
        model=SimpleNamespace(
            language_model=Verifier(), config=SimpleNamespace(eos_token_id=EOS)
        ),
        draft_model=Drafter(),
        draft_kind="dflash",
        uids=[7],
        first_tokens=mx.array([10], dtype=mx.int32),
        prompt_cache=[cache],
        sampler=accepts_the_whole_block,
        stop_criteria=lambda token: token == EOS,
        max_tokens=[6],
        hidden=mx.zeros((1, 1, 1)),
        shared_kv_states=None,
        prompt_tokens=mx.array([[1]], dtype=mx.int32),
        greedy_sampling=True,
    )
    assert not batch.can_extend  # the round loop, not the continuous path
    responses = batch.next() + batch.next()
    assert [(r.token, r.finish_reason) for r in responses] == [
        (10, None),
        (EOS, "stop"),
    ]
    assert cache.offset - PROMPT == 4
    assert len(batch) == 0
    assert batch.prompt_cache == []
    assert batch.cache_states() == []
