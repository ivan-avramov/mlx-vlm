"""Target forward geometry and observable APC reuse, using the real serial AR route."""

import json
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
import pytest
from first_request_cases import Detokenizer, ServingFixture, digest

from mlx_vlm import prompt_utils, turboquant
from mlx_vlm.generate import PromptCacheState, ar, common, dispatch
from mlx_vlm.models import cache
from mlx_vlm.server import generation

USER = 97
USER_MARKER = "<|im_start|>user"


class TurboQuantKVCache(cache.KVCache):
    """CPU packed-storage double. Two synthetic 4-bit values occupy one byte.

    The adapter really clones and restores these rows and codec metadata.
    This double supplies no TurboQuant arithmetic or numerical parity oracle.
    """

    # Single-row TurboQuant uses its snapshot protocol. Only its batch
    # counterpart implements extract; KVCache supplies this double's storage.
    extract = None

    def __init__(self, bits=4, max_kv_size=None, prealloc_tokens=None, **kwargs):
        super().__init__()
        assert bits == 4
        self.bits = bits
        self.max_kv_size = max_kv_size
        self.prealloc_tokens = prealloc_tokens
        self.key_bits = self.value_bits = self.bits
        self.seed = 11
        self.codec = None

    @property
    def meta_state(self):
        return tuple(
            map(
                str,
                (
                    self.offset,
                    self.bits,
                    self.seed,
                    self.key_bits,
                    self.value_bits,
                    self.prealloc_tokens or 0,
                    self.max_kv_size or 0,
                ),
            )
        )

    def update_and_fetch(self, keys, values):
        def pack(a):
            q = a.astype(np.uint8) & 15
            return q[..., ::2] | (q[..., 1::2] << 4)

        coordinates = (self.seed, keys.shape[-1], values.shape[-1])
        if self.offset:
            assert self.codec == coordinates
        self.codec = coordinates
        super().update_and_fetch(pack(keys), pack(values))
        self.prefix_cache_reserve(self.offset)
        return self.state

    @classmethod
    def from_cache(cls, source, **kwargs):
        result = cls(**kwargs)
        result.update_and_fetch(*source.state)
        return result

    def prefix_cache_snapshot(self, *, compact=False):
        return {
            "rows": self.state,
            "codec": self.codec,
            "meta_state": self.meta_state,
            "compact": compact,
            "capacity": self.offset if compact else self.packed_capacity(),
        }

    def prefix_cache_restore(self, saved, *, min_capacity_tokens=None):
        self.state = saved["rows"]
        self.codec = tuple(saved["codec"]) if saved["codec"] is not None else None
        assert self.meta_state[:5] == saved["meta_state"][:5]
        self.prealloc_tokens = max(
            self.prealloc_tokens or 0, int(saved["meta_state"][5])
        )
        self.max_kv_size = (
            max(self.max_kv_size or 0, int(saved["meta_state"][6])) or None
        )
        if saved.get("compact") and min_capacity_tokens is None:
            return self.keys, self.values
        return self.prefix_cache_reserve(
            max(saved.get("capacity", self.offset), min_capacity_tokens or 0)
        )

    def prefix_cache_reserve(self, min_capacity_tokens):
        if self.keys is None or self.values is None:
            return ()
        needed = max(
            int(min_capacity_tokens), self.prealloc_tokens or 0, self.max_kv_size or 0
        )
        if self.packed_capacity() < needed:
            super().prefix_cache_reserve(needed)
        return self.keys, self.values

    def packed_capacity(self):
        if self.keys is None or self.values is None:
            return 0
        return min(self.keys.shape[2], self.values.shape[2])


class AssistantText(Detokenizer):
    text = ""

    def add_token(self, token, **kw):
        super().add_token(token, **kw)
        self.text += self.last_segment


def render(ids):
    return " ".join(USER_MARKER if i == USER else str(i) for i in ids)


def encode(text):
    return tuple(USER if word == USER_MARKER else int(word) for word in text.split())


@dataclass(frozen=True)
class Shape:
    anchor: int
    shared: int
    suffix: int
    step: int

    def prompts(self):
        # Two rendered turns diverge strictly after the user marker. Their
        # old and new final guards differ from the shared divergence point.
        rng = np.random.default_rng(self.anchor)
        prime = list(map(int, rng.integers(300, 1800, self.shared + 8)))
        prime[self.anchor] = USER
        target = prime[: self.shared] + list(
            map(int, rng.integers(2000, 3500, self.anchor + self.suffix - self.shared))
        )
        return tuple(prime), tuple(target)


RECORDED = Shape(anchor=7017, shared=7020, suffix=16, step=512)
OFF_GRID = Shape(anchor=83, shared=88, suffix=29, step=11)
ON_GRID = Shape(anchor=41, shared=49, suffix=22, step=8)
SAME_COUNT = Shape(anchor=57, shared=64, suffix=18, step=11)


@dataclass
class Forward:
    offset: int
    tokens: tuple
    recurrent: int
    keys: tuple
    values: tuple
    packed: bool


class Route:
    def __init__(self, patch, shape, packed):
        self.host = ServingFixture(patch, "typed", chunkable=True)
        self.worker = self.host.worker
        self.manager = self.worker.apc_manager
        self.worker.prefill_step_size = shape.step
        # Keep a guarded prime without an older matching APC root. The planner
        # then sees a learned divergence from real requests, with two slots.
        self.manager.checkpoint_interval_tokens = 16384
        self.manager.exact_cache_guard_tokens = 1
        self.packed = packed
        if packed:
            self.worker.kv_bits = 4
            self.worker.kv_quant_scheme = "turboquant"
            self.worker.quantized_kv_start = 0

            def resolve_bits(bits, key_bits=None, value_bits=None):
                assert bits == 4 and key_bits in (None, 4) and value_bits in (None, 4)
                return 4, 4, 4

            patch.setattr(turboquant, "resolve_kv_bits", resolve_bits, raising=False)
            for module in (turboquant, ar, common):
                patch.setattr(module, "TurboQuantKVCache", TurboQuantKVCache)
                patch.setattr(
                    module,
                    "turboquant_enabled",
                    lambda bits, scheme: bits == 4 and scheme == "turboquant",
                )

        def prepare(processor, prompts="", **kwargs):
            return {"input_ids": mx.array([encode(prompts)], dtype=mx.int32)}

        patch.setattr(generation, "prepare_inputs", prepare)
        patch.setattr(dispatch, "prepare_inputs", prepare)
        patch.setattr(
            prompt_utils,
            "_encode_retrying_on_borrow_error",
            lambda processor, text: encode(text),
        )
        patch.setattr(dispatch, "make_streaming_detokenizer", lambda _: AssistantText())
        self.prior_retention = common.session_retain_prompt_end()
        common.set_session_retain_prompt_end(True)
        self.forwards = []
        lm_type = type(self.worker.model.language_model)
        forward = lm_type.__call__

        def observe(lm, inputs, cache, **kwargs):
            recurrent, kv = cache
            k, v = kv.state
            packed_now = isinstance(kv, TurboQuantKVCache)
            if packed_now:
                assert kv.codec == (kv.seed, lm.args.head_dim, lm.args.head_dim)
                assert kv.bits == kv.key_bits == kv.value_bits == 4
                assert (
                    k.dtype == v.dtype == np.uint8
                    and k.shape[-1] == lm.args.head_dim // 2
                )
            self.forwards.append(
                Forward(
                    kv.offset,
                    tuple(map(int, inputs.flatten())),
                    int(recurrent[1][0, 0, 0, 0]) if recurrent[1] is not None else 0,
                    tuple(map(int, k[0, 0, :, 0])) if kv.offset else (),
                    tuple(map(int, v[0, 0, :, 0])) if kv.offset else (),
                    packed_now,
                )
            )
            return forward(lm, inputs, cache, **kwargs)

        patch.setattr(lm_type, "__call__", observe)

    def close(self):
        self.worker.stop_and_join()
        common.set_session_retain_prompt_end(self.prior_retention)

    def send(self, ids, *, start, retain=None, canonical=()):
        self.forwards.clear()
        echoed_text = []
        if retain is None:
            plan = None
        else:

            def echoed(text, actual_ids):
                assert tuple(actual_ids) == ids
                echoed_text.append(text)
                return list(canonical)

            plan = common.SessionRetention(retain, echoed)
        _, stream = self.worker.generate(
            render(ids),
            prompt_cache_state=PromptCacheState(),
            session_retention=plan,
            is_asymmetric_rendering=retain is not None,
            args=generation.GenerationArguments(
                max_tokens=1,
                temperature=0.0,
                tenant_id="oracle-owner",
                enable_thinking=False,
                thinking_start_token="<t>",
                thinking_end_token="</t>",
            ),
        )
        chunks = list(stream)
        return self.check_result(ids, start, chunks, retain, canonical, echoed_text)

    def send_direct(self, ids, *, start):
        """Public standalone APC dispatch, without a serial worker or live owner."""
        self.forwards.clear()
        chunks = list(
            dispatch.stream_generate(
                self.worker.model,
                self.worker.processor,
                render(ids),
                apc_manager=self.manager,
                apc_tenant="oracle-owner",
                prefill_step_size=self.worker.prefill_step_size,
                max_tokens=1,
                temperature=0.0,
                enable_thinking=False,
                kv_bits=self.worker.kv_bits,
                kv_quant_scheme=self.worker.kv_quant_scheme,
                quantized_kv_start=self.worker.quantized_kv_start,
            )
        )
        return self.check_result(ids, start, chunks)

    def check_result(
        self, ids, start, chunks, retain=None, canonical=(), echoed_text=()
    ):
        assert chunks[-1].finish_reason == "length"
        actual = chunks[-1].cached_tokens
        if isinstance(start, range):
            assert actual in start, (actual, start)
        else:
            assert actual == start
        start = actual
        sampled = 1 + digest(ids) % 31
        assert chunks[0].token == sampled
        if canonical:
            assert echoed_text == [str(sampled)]
        # Verify every target forward starts with the exact logical history
        # in *both* cache layers, including canonical assistant replay.
        history = ids[:start]
        supplied = []
        for f in self.forwards:
            if (
                len(supplied) == len(ids) - start + 1
                and retain is not None
                and canonical
            ):
                history = ids[:retain]
            assert f.offset == len(history) and f.recurrent == digest(history)
            k = tuple(i % 127 for i in history)
            v = tuple(i + 1 for i in k)
            if f.packed:
                k = tuple((i & 15) * 17 for i in k)
                v = tuple((i & 15) * 17 for i in v)
            assert f.keys == k and f.values == v
            if f.offset:
                assert f.packed == self.packed
            history += f.tokens
            supplied.extend(f.tokens)
        assert tuple(supplied) == ids[start:] + (sampled,) + canonical
        return tuple(len(f.tokens) for f in self.forwards)

    def retire(self):
        # This short disjoint request cannot create any shared checkpoint.
        self.send((9,), start=0)


@pytest.fixture
def route_factory(monkeypatch):
    routes = []

    def create(shape, packed=True):
        route = Route(monkeypatch, shape, packed)
        routes.append(route)
        return route

    yield create
    for route in reversed(routes):
        route.close()


def primed(route, shape):
    prime, target = shape.prompts()
    route.send(prime, start=0, retain=len(prime) - 1)
    route.send(prime, start=len(prime) - 1, retain=len(prime) - 1)
    return target


@pytest.mark.parametrize(
    "shape",
    [RECORDED, OFF_GRID, SAME_COUNT],
    ids=["recorded-7017", "different-lengths", "same-call-count"],
)
def test_warm_packed_optional_cut_does_not_repartition_target(route_factory, shape):
    route = route_factory(shape)
    target = primed(route, shape)
    lengths = route.send(target, start=shape.anchor, retain=len(target) - 1)
    chunks, tail = divmod(shape.suffix - 1, shape.step)
    expected = (shape.step,) * chunks + ((tail,) if tail else ()) + (1, 1)
    print(
        f"restore={shape.anchor} candidate={shape.shared} target={lengths} expected={expected}"
    )
    assert lengths == expected


def test_natural_warm_packed_checkpoint_serves_an_actual_sibling(route_factory):
    shape = ON_GRID
    route = route_factory(shape)
    target = primed(route, shape)
    lengths = route.send(target, start=shape.anchor, retain=len(target) - 1)
    assert lengths == (8, 8, 5, 1, 1)
    route.retire()
    # The root coincides with the first ordinary full chunk of the warm suffix.
    # A distinct branch cannot restore the later recurrent guard.
    route.send(target[: shape.shared] + (72, 73, 74), start=shape.shared)


def test_packed_guard_published_when_earlier_candidate_is_inside_chunk(route_factory):
    shape = OFF_GRID
    route = route_factory(shape)
    target = primed(route, shape)
    route.send(target, start=shape.anchor, retain=len(target) - 1)
    route.retire()
    # Demand the final guard, which the ordinary prefill actually visits.
    route.send(target[:-1] + (71,), start=len(target) - 1)


@pytest.mark.parametrize(
    "shape",
    [RECORDED, Shape(anchor=73, shared=80, suffix=18, step=11)],
    ids=["recorded-7017", "different-grid"],
)
def test_native_live_rewind_preserves_geometry_and_guard(route_factory, shape):
    route = route_factory(shape, packed=False)
    target = primed(route, shape)
    lengths = route.send(target, start=shape.anchor, retain=len(target) - 1)
    full, tail = divmod(shape.suffix - 1, shape.step)
    expected = (shape.step,) * full + ((tail,) if tail else ()) + (1, 1)
    print(
        f"native restore={shape.anchor} candidate={shape.shared} actual={lengths} expected={expected}"
    )
    route.retire()
    route.send(target[:-1] + (75,), start=len(target) - 1)
    route.retire()
    # An off-grid candidate has no saved recurrent state unless some other
    # required target landed there. The branch may instead use an earlier hit.
    route.send(target[: shape.shared] + (75, 76), start=range(shape.shared + 1))
    assert lengths == expected


def test_cold_packed_still_captures_learned_divergence(route_factory):
    shape = OFF_GRID
    route = route_factory(shape)
    prime, target = shape.prompts()
    route.send(prime, start=0, retain=len(prime) - 1)
    route.retire()
    route.send(target, start=0, retain=len(target) - 1)
    route.retire()
    route.send(target[: shape.shared] + (77, 78), start=shape.shared)


def test_packed_apc_hit_skips_off_grid_interval_without_losing_guard(route_factory):
    # Two slots. The disjoint short request evicts the older 32-token root,
    # leaving the guard at 43 available to restore from APC. The next interval
    # at 64 falls inside a normal chunk that starts at 54 and ends at 65.
    shape = Shape(anchor=20, shared=32, suffix=48, step=11)
    route = route_factory(shape)
    route.manager.checkpoint_interval_tokens = 16
    ids = tuple(range(300, 368))
    route.send(ids[:44], start=0)
    route.send(tuple(range(1100, 1110)), start=0)
    lengths = route.send(ids, start=43)
    route.retire()
    route.send(ids[:-1] + (81,), start=67)
    assert lengths == (11, 11, 2, 1, 1)


def test_warm_packed_preserves_recurrent_anchor_and_assistant_retention(route_factory):
    shape = Shape(anchor=51, shared=54, suffix=24, step=32)
    check_retention_geometry(route_factory(shape), shape)


def test_native_warm_preserves_recurrent_anchor_and_assistant_retention(route_factory):
    shape = Shape(anchor=51, shared=54, suffix=24, step=32)
    check_retention_geometry(route_factory(shape, packed=False), shape)


def check_retention_geometry(route, shape):
    ids = list(primed(route, shape))
    user_anchor = shape.anchor + 9
    retained = shape.anchor + 14
    ids[user_anchor] = USER
    ids = tuple(ids)
    lengths = route.send(ids, start=shape.anchor, retain=retained)
    # Verify that the earlier recurrent user anchor survives the assistant
    # retirement. Consume the edited branch before asserting the call trace.
    route.send(ids[:user_anchor] + (82, 83, 84), start=user_anchor)
    assert lengths == (9, 5, 9, 1, 1)


def test_warm_packed_semantic_landing_can_publish_for_a_new_owner(route_factory):
    shape = Shape(anchor=53, shared=58, suffix=23, step=16)
    route = route_factory(shape)
    ids = primed(route, shape)
    # This optional APC candidate is off the fixed chunk grid but the real
    # retirement plan already requires a forward ending at exactly that point.
    lengths = route.send(ids, start=shape.anchor, retain=shape.shared)
    assert lengths == (5, 16, 1, 1, 1)
    route.retire()
    route.send(ids[: shape.shared] + (85, 86), start=shape.shared)


def message_ids(message):
    # Opaque tokenizer for the rendered synthetic tool protocol.
    payload = json.dumps(message, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return tuple(3500 + b for b in payload)


@pytest.mark.parametrize(
    "retire", [False, True], ids=["live-canonical", "shared-guard"]
)
def test_tool_result_reuses_verified_history(route_factory, retire):
    shape = OFF_GRID
    route = route_factory(shape)
    ids = primed(route, shape)
    # The live case also exercises an assistant-retention boundary distinct
    # from the final guard. For the shared path, keep only its guarded prefix.
    retained = len(ids) - (1 if retire else 4)
    call_id = "call_alarms"
    canonical = message_ids(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "get_alarm", "arguments": "{}"},
                }
            ],
        }
    )
    # Keep the real canonical-suffix prefill and session retirement. Only the
    # model's text-to-tool rendering is supplied by the synthetic fixture.
    route.send(ids, start=shape.anchor, retain=retained, canonical=canonical)
    history = ids[:retained] + canonical
    result = message_ids({"role": "tool", "tool_call_id": call_id, "content": "07:30"})
    target = history + result + (87,)
    if retire:
        route.retire()
        # The guard is useful and was visited. A canonical tail is optional
        # shared storage; its full length is required only for the live owner.
        eligible = range(retained, len(history) + 1)
    else:
        eligible = len(history)
    lengths = route.send(target, start=eligible, retain=len(target) - 1)
    assert sum(lengths) == len(target) - route.forwards[0].offset + 1


def test_warm_packed_captures_chunk_end_shifted_by_retention(route_factory):
    shape = Shape(anchor=51, shared=67, suffix=32, step=11)
    check_shifted_landing(route_factory(shape), shape)


def test_native_warm_publishes_chunk_end_shifted_by_retention(route_factory):
    shape = Shape(anchor=51, shared=67, suffix=32, step=11)
    check_shifted_landing(route_factory(shape, packed=False), shape)


def check_shifted_landing(route, shape):
    ids = primed(route, shape)
    # The first natural chunk stops five tokens in for assistant retention.
    # The following 11-token chunk ends at the learned candidate. Its absolute
    # position is off the grid obtained by stepping directly from the restore.
    lengths = route.send(ids, start=shape.anchor, retain=shape.anchor + 5)
    assert lengths == (5, 11, 11, 4, 1, 1)
    route.retire()
    route.send(ids[: shape.shared] + (79, 80), start=shape.shared)


def test_sibling_at_uncapturable_packed_boundary_can_take_a_shorter_route(
    route_factory,
):
    shape = OFF_GRID
    route = route_factory(shape)
    target = primed(route, shape)
    route.send(target, start=shape.anchor, retain=len(target) - 1)
    route.retire()
    # There is no natural forward ending at shared. A verified earlier state
    # or a full cold replay must remain correct when this branch requests it.
    route.send(target[: shape.shared] + (45, 46, 47), start=range(shape.shared + 1))


def test_cold_native_preserves_off_grid_checkpoint_and_shared_reuse(route_factory):
    shape = OFF_GRID
    route = route_factory(shape, packed=False)
    prime, target = shape.prompts()
    route.send(prime, start=0, retain=len(prime) - 1)
    route.retire()
    route.send(target, start=0, retain=len(target) - 1)
    ends = [f.offset + len(f.tokens) for f in route.forwards]
    assert shape.shared in ends and len(target) - 1 in ends
    route.retire()
    route.send(target[: shape.shared] + (75, 76), start=shape.shared)


@pytest.mark.parametrize("packed", [False, True], ids=["native", "packed"])
@pytest.mark.parametrize(
    "branch", [48, 72, 82], ids=["first-natural", "later-natural", "guard"]
)
def test_serial_apc_restore_publishes_multiple_natural_targets(
    route_factory, packed, branch
):
    route = route_factory(ON_GRID, packed=packed)
    route.manager._exact_cache_max = 4
    route.manager.checkpoint_interval_tokens = 12
    target = tuple(range(300, 383))
    route.send(target[:41], start=0)
    # Remove the prime's three earlier ancestors with unrelated short stores.
    # Only its 40-token guard matches, and the live owner is now disjoint.
    for first, size in ((1100, 4), (1200, 5), (1300, 6)):
        route.send(tuple(range(first, first + size)), start=0)
    lengths = route.send(target, start=40)
    # Planner intervals 48,60,72 plus final guard 82. The warm decoder
    # naturally reaches both 48 and 72. Crossing 60 must leave 72 eligible.
    route.retire()
    route.send(target[:branch] + (98,), start=branch)
    print(f"APC restore=40 packed={packed} forwards={lengths} sibling={branch}")
    assert lengths == (8, 8, 8, 8, 8, 2, 1, 1)


@pytest.mark.parametrize("packed", [False, True], ids=["native", "packed"])
def test_nonserial_apc_restore_keeps_requested_checkpoint_cut(route_factory, packed):
    # Only warm SERIAL scheduling is being changed. Restore through the
    # ordinary public dispatch with a shared manager and no session state.
    route = route_factory(OFF_GRID, packed=packed)
    target = tuple(range(600, 639))
    route.send_direct(target[:24], start=0)
    route.manager.checkpoint_interval_tokens = 16
    lengths = route.send_direct(target, start=23)
    assert lengths == (9, 6, 1, 1)
    route.send_direct(target[:32] + (88,), start=32)
