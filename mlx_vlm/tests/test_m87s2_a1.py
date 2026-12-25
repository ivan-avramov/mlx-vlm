"""M87 stage 2, assumption A1: a cut record equals the checkpoint of the same run.

Fork-only evidence file (spec ``s44-m87-s2-parity.md``, "Assumptions", A1):

    Cutting a record to b < n gives the checkpoint the SAME RUN would have stored at
    b, in everything a continuation can observe: the used KV rows (as stored),
    recurrent and convolution state, padding and lengths of nested caches. Unused
    capacity may differ. Shown per layout, for rows written by prefill, by decoding
    and by MTP verification.

Method, for every layout below. One run goes through the repo's own serial route
(``dispatch.stream_generate`` -> ``ar.generate_step``, MTP rounds included). At a
boundary b during the run two things are taken: an independent full copy of the
cache (the REFERENCE checkpoint) and a REWIND POINT (only what a layer cannot get
back by cutting: the whole state of every non-trimmable leaf, nested ones included;
KV leaves contribute nothing). The run goes on to n > b. A copy of the cache at n is
then CUT to b with the layers' own ``trim`` plus the rewind point, and compared with
the reference in everything a continuation can observe; then both are continued with
the same tokens and the same partition (a prefill chunk, single decode steps and an
MTP verify block with a partial accept, through the real ``_mtp_verify_target`` /
commit), and logits, verify hidden states and the resulting state must be equal bit
for bit.

Boundaries are taken where the run reaches them: inside prefill at the repo's own
checkpoint hook (``prompt_cache_checkpoint``), and at every yield of plain decoding
and of MTP rounds (where ``_mtp_rounds`` has committed or rolled back its block).

The harness at the top of this file is also what ``$STACK_WORKDIR/m87s2/probe/a1_real.py``
runs on real weights; ``test_probe_*`` below run the probe's own entry point on a tiny
model.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from mlx_vlm.generate.common import (
    _capture_arrays_layers_for_snapshot,
    _first_kv_offset,
)
from mlx_vlm.models import cache as lmcache
from mlx_vlm.snapshot import DeltaNetSnapshot
from mlx_vlm.utils import StoppingCriteria

_dispatch = importlib.import_module("mlx_vlm.generate.dispatch")

# --------------------------------------------------------------------------- harness
# Attributes that only describe allocation, never content a continuation reads:
# the re-floor flag, the floor itself (``prealloc_tokens`` / TurboQuant's
# ``max_kv_size``, both read only as ``x or 0`` to size the next allocation; a
# compact copy restores None as 0) and TurboQuant's memo of its sliced state
# (``observe_leaf`` compares what the ``state`` property returns instead).
CAPACITY_ONLY = frozenset(
    {
        "_needs_refloor",
        "_cached_state",
        "_cached_state_offset",
        "prealloc_tokens",
        "max_kv_size",
    }
)
# Memo-invalidation counters: their values are bookkeeping; the memos they guard are
# recomputed from content whenever they change. Reported, never counted as content.
BOOKKEEPING = frozenset(
    {"metadata_revision", "_qwen3_5_metadata_revision", "_speculation_generation"}
)
# Derived per-cache memos the qwen3_5 code keeps on a recurrent leaf (dropped and
# recomputed when the revision counter moves). Compared when both sides have them.
_KV_FIELDS = ("keys", "values")


def _mro(obj) -> set:
    return {t.__name__ for t in type(obj).__mro__}


def leaf_kind(leaf) -> str:
    names = _mro(leaf)
    if "TurboQuantKVCache" in names:
        return "turboquant"
    if "ArraysCache" in names:
        return "recurrent"
    if "QuantizedKVCache" in names:
        return "quantized"
    if "KVCache" in names or "ConcatenateKVCache" in names:
        return "kv"
    return "other"


def iter_leaves(cache, path: str = ""):
    """(path, leaf) for every leaf cache, recursing lists, tuples and CacheList."""
    if isinstance(cache, (list, tuple)):
        for i, sub in enumerate(cache):
            yield from iter_leaves(sub, f"{path}[{i}]")
    elif isinstance(cache, lmcache.CacheList):
        for i, sub in enumerate(cache.caches):
            yield from iter_leaves(sub, f"{path}.caches[{i}]")
    else:
        yield path, cache


def _bits_view(a: mx.array) -> mx.array:
    if a.dtype in (mx.float16, mx.bfloat16):
        return a.view(mx.uint16)
    if a.dtype == mx.float32:
        return a.view(mx.uint32)
    return a


def copy_array(a: mx.array) -> mx.array:
    """An independent buffer (a new Python object, a new allocation)."""
    if a.dtype == mx.bfloat16:
        return mx.array(np.array(a.view(mx.uint16))).view(mx.bfloat16)
    return mx.array(np.array(a))


def clone_tree(obj, memo=None):
    """Deep copy: new Python objects all the way down, new buffers for arrays.

    The memo maps ``id(original)`` to ``(original, clone)``: holding the original
    keeps its id from being reused by a later temporary (the bug ``copy.deepcopy``
    guards against the same way), which would hand back a stale clone."""
    memo = {} if memo is None else memo
    key = id(obj)
    if key in memo and memo[key][0] is obj:
        return memo[key][1]
    if isinstance(obj, mx.array):
        out = copy_array(obj)
    elif isinstance(obj, tuple) and hasattr(obj, "_fields"):
        out = type(obj)(*(clone_tree(o, memo) for o in obj))
    elif isinstance(obj, tuple):
        out = tuple(clone_tree(o, memo) for o in obj)
    elif isinstance(obj, list):
        out = [clone_tree(o, memo) for o in obj]
    elif isinstance(obj, dict):
        out = {k: clone_tree(v, memo) for k, v in obj.items()}
    elif hasattr(obj, "__dict__") and not isinstance(obj, type) and not callable(obj):
        out = type(obj).__new__(type(obj))
        memo[key] = (obj, out)
        for name, value in vars(obj).items():
            out.__dict__[name] = clone_tree(value, memo)
        return out
    else:
        out = obj  # ints, floats, strings, None, kernels and other opaque handles
    memo[key] = (obj, out)
    return out


def _used(leaf, name, value):
    """``value`` (a KV buffer attribute) cut to the leaf's used rows."""
    off = int(leaf.offset)
    kind = leaf_kind(leaf)
    if value is None:
        return None
    if kind == "turboquant":
        from mlx_vlm.turboquant import _slice_state

        return _slice_state(value, off)
    if kind == "quantized":
        return type(value)(part[..., :off, :] for part in value)
    return value[..., :off, :]


def clone_leaf(leaf, *, used_rows_only: bool, memo=None):
    memo = {} if memo is None else memo
    out = type(leaf).__new__(type(leaf))
    fields = dict(vars(leaf))
    if used_rows_only and leaf_kind(leaf) in ("kv", "quantized", "turboquant"):
        for name in _KV_FIELDS:
            if name in fields:
                fields[name] = _used(leaf, name, fields[name])
        if "_cached_state" in fields:
            fields["_cached_state"], fields["_cached_state_offset"] = None, -1
    out.__dict__.update(clone_tree(fields, memo))
    return out


def clone_cache(cache, *, used_rows_only: bool = False):
    """Independent copy of a cache list; containers rebuilt, leaves cloned."""
    memo = {}

    def rebuild(c):
        if isinstance(c, list):
            return [rebuild(s) for s in c]
        if isinstance(c, tuple):
            return tuple(rebuild(s) for s in c)
        if isinstance(c, lmcache.CacheList):
            out = lmcache.CacheList.__new__(lmcache.CacheList)
            out.__dict__.update({k: v for k, v in vars(c).items() if k != "caches"})
            out.caches = type(c.caches)(rebuild(s) for s in c.caches)
            return out
        return clone_leaf(c, used_rows_only=used_rows_only, memo=memo)

    out = rebuild(cache)
    mx.eval(_arrays(out))
    return out


def _arrays(obj, out=None, seen=None):
    out = [] if out is None else out
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, mx.array):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            _arrays(o, out, seen)
    elif isinstance(obj, dict):
        for o in obj.values():
            _arrays(o, out, seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        _arrays(vars(obj), out, seen)
    return out


def cache_offset(cache) -> int:
    return int(_first_kv_offset(cache))


@dataclass
class RewindPoint:
    """A boundary plus what a layer cannot get back by cutting its KV."""

    offset: int
    states: Dict[str, dict]  # leaf path -> cloned leaf __dict__
    types: Dict[str, str]
    nbytes: int = 0


def capture_rewind_point(cache, offset: int) -> RewindPoint:
    states, types = {}, {}
    for path, leaf in iter_leaves(cache):
        trimmable = (
            callable(getattr(leaf, "is_trimmable", None)) and leaf.is_trimmable()
        )
        if not trimmable:
            states[path] = clone_tree(dict(vars(leaf)))
            types[path] = type(leaf).__name__
    arrays = _arrays(states)
    mx.eval(arrays)
    return RewindPoint(offset, states, types, sum(a.nbytes for a in arrays))


def cut(cache, boundary: int, rewind: Optional[RewindPoint], *, keep_later=False):
    """Cut ``cache`` (in place) to ``boundary``: every trimmable leaf by its own
    ``trim``, every other leaf from the rewind point. ``keep_later=True`` is the
    negative control: the non-trimmable leaves keep their LATER state."""
    if rewind is not None and rewind.offset != boundary:
        raise ValueError("rewind point is for another boundary")
    for path, leaf in iter_leaves(cache):
        trimmable = (
            callable(getattr(leaf, "is_trimmable", None)) and leaf.is_trimmable()
        )
        if trimmable:
            current = int(leaf.offset)
            if current < boundary:
                raise ValueError(f"{path}: offset {current} below boundary {boundary}")
            if current > boundary:
                trimmed = leaf.trim(current - boundary)
                if int(trimmed) != current - boundary or int(leaf.offset) != boundary:
                    raise AssertionError(f"{path}: trim moved {trimmed}")
        elif keep_later:
            continue
        else:
            if rewind is None or path not in rewind.states:
                raise ValueError(f"{path}: non-trimmable leaf without rewind state")
            if rewind.types[path] != type(leaf).__name__:
                raise TypeError(f"{path}: layout changed after the rewind point")
            leaf.__dict__.clear()
            leaf.__dict__.update(clone_tree(rewind.states[path]))
    mx.eval(_arrays(cache))
    return cache


def capture_legacy_snapshot(cache, offset: int) -> DeltaNetSnapshot:
    """What the legacy session cache keeps: ``_capture_arrays_layers_for_snapshot``
    (top-level ArraysCache state lists, by reference)."""
    return DeltaNetSnapshot(
        offset=offset,
        states=_capture_arrays_layers_for_snapshot(cache) or [None] * len(cache),
        captured_at=0.0,
    )


def cut_legacy(cache, boundary: int, snapshot: Optional[DeltaNetSnapshot]):
    """The legacy rewind, verbatim: ``dispatch._restore_live_prefix``."""
    state = SimpleNamespace(cache=cache)
    _dispatch._restore_live_prefix(state, boundary, snapshot)
    mx.eval(_arrays(cache))
    return cache


# ---- observation -------------------------------------------------------------
@dataclass
class Diff:
    path: str
    field: str
    category: str  # content | bookkeeping | capacity
    detail: str
    max_abs: Optional[float] = None


def _obs_value(v, depth=0):
    if isinstance(v, mx.array):
        return ("array", v)
    if v is None or isinstance(v, (bool, int, float, str)):
        return ("scalar", v)
    if isinstance(v, (list, tuple)):
        return ("seq", type(v).__name__, [_obs_value(x, depth + 1) for x in v])
    if isinstance(v, dict):
        return ("map", {k: _obs_value(x, depth + 1) for k, x in sorted(v.items())})
    if hasattr(v, "__dict__") and depth < 3 and not callable(v):
        return (
            "object",
            type(v).__name__,
            {k: _obs_value(x, depth + 1) for k, x in sorted(vars(v).items())},
        )
    return ("opaque", type(v).__name__, id(v))


def observe_leaf(leaf) -> Dict[str, tuple]:
    kind = leaf_kind(leaf)
    obs = {"class": ("scalar", type(leaf).__name__)}
    fields = dict(vars(leaf))
    if kind in ("kv", "quantized", "turboquant"):
        obs["offset"] = ("scalar", int(leaf.offset))
        for name in _KV_FIELDS:
            obs[f"{name}[:offset]"] = _obs_value(_used(leaf, name, fields.pop(name)))
        if kind == "turboquant":
            # What attention reads (the memoised ``state`` view) must be the same.
            state = leaf.state
            obs["state"] = _obs_value(state)
        buf = getattr(leaf, "keys", None)
        if buf is not None:
            from mlx_vlm.turboquant import _state_length

            cap = (
                _state_length(buf)
                if kind == "turboquant"
                else (buf[0].shape[-2] if kind == "quantized" else buf.shape[-2])
            )
            obs["capacity"] = ("scalar", int(cap))
    if kind == "recurrent":
        obs["left_padding"] = _obs_value(leaf.left_padding)
        obs["lengths"] = _obs_value(leaf.lengths)
        obs["speculating"] = ("scalar", leaf._speculation is not None)
        obs["cache"] = _obs_value(fields.pop("cache"))
        for name in ("_left_padding", "_lengths", "_speculation"):
            fields.pop(name, None)
    for name, value in sorted(fields.items()):
        obs[name] = _obs_value(value)
    return obs


def observe(cache) -> Dict[str, Dict[str, tuple]]:
    return {path: observe_leaf(leaf) for path, leaf in iter_leaves(cache)}


def _category(name: str) -> str:
    if name in CAPACITY_ONLY or name == "capacity":
        return "capacity"
    if name in BOOKKEEPING:
        return "bookkeeping"
    return "content"


def _array_diff(a: mx.array, b: mx.array) -> Tuple[bool, str, Optional[float]]:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False, f"shape/dtype {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}", None
    if a.size == 0:
        return True, "", None
    if mx.array_equal(_bits_view(a), _bits_view(b)).item():
        return True, "", None
    if a.dtype in (mx.float16, mx.bfloat16, mx.float32):
        delta = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
        worst = float(mx.max(mx.where(mx.isnan(delta), mx.inf, delta)).item())
        count = int(mx.sum(_bits_view(a) != _bits_view(b)).item())
        return False, f"{count} elements differ", worst
    count = int(mx.sum(a != b).item())
    # Integers (packed codes) in int64: float32 would round 2**31 + 1 to 2**31.
    worst = float(mx.max(mx.abs(a.astype(mx.int64) - b.astype(mx.int64))).item())
    return False, f"{count} elements differ", worst


def _value_diffs(path, name, a, b, out: List[Diff]):
    cat = _category(name.split(".")[0].split("[")[0])
    if a[0] != b[0]:
        out.append(Diff(path, name, cat, f"kind {a[0]} vs {b[0]}"))
        return
    kind = a[0]
    if kind == "array":
        same, detail, worst = _array_diff(a[1], b[1])
        if not same:
            out.append(Diff(path, name, cat, detail, worst))
    elif kind == "scalar":
        if a[1] != b[1]:
            out.append(Diff(path, name, cat, f"{a[1]!r} vs {b[1]!r}"))
    elif kind == "seq":
        if len(a[2]) != len(b[2]):
            out.append(Diff(path, name, cat, f"length {len(a[2])} vs {len(b[2])}"))
            return
        for i, (x, y) in enumerate(zip(a[2], b[2])):
            _value_diffs(path, f"{name}[{i}]", x, y, out)
    elif kind in ("map", "object"):
        ma, mb = a[-1], b[-1]
        if kind == "object" and a[1] != b[1]:
            out.append(Diff(path, name, cat, f"type {a[1]} vs {b[1]}"))
        for k in sorted(set(ma) | set(mb)):
            sub = f"{name}.{k}"
            if k not in ma or k not in mb:
                out.append(Diff(path, sub, _category(k), "present on one side only"))
            else:
                _value_diffs(path, sub, ma[k], mb[k], out)
    elif kind == "opaque":
        if a[1] != b[1]:
            out.append(Diff(path, name, cat, f"type {a[1]} vs {b[1]}"))
        # Opaque handles (kernels) are shared by construction; not content.


def compare(obs_a, obs_b) -> List[Diff]:
    out: List[Diff] = []
    for path in sorted(set(obs_a) | set(obs_b)):
        if path not in obs_a or path not in obs_b:
            out.append(Diff(path, "*", "content", "leaf present on one side only"))
            continue
        la, lb = obs_a[path], obs_b[path]
        for name in sorted(set(la) | set(lb)):
            if name not in la or name not in lb:
                out.append(
                    Diff(path, name, _category(name), "present on one side only")
                )
            else:
                _value_diffs(path, name, la[name], lb[name], out)
    return out


def content(diffs: Sequence[Diff]) -> List[Diff]:
    return [d for d in diffs if d.category == "content"]


# ---- continuation ------------------------------------------------------------
@dataclass
class Continuation:
    outputs: List[Tuple[str, mx.array]]
    final: Dict[str, Dict[str, tuple]]


def _lm_of(model):
    return model.language_model if hasattr(model, "language_model") else model


def continue_cache(
    model, cache, tokens: Sequence[int], *, chunk: int, steps: int, verify: int
) -> Continuation:
    """Same tokens, same partition: one prefill chunk of ``chunk`` tokens, then
    ``steps`` single decode steps, then (when ``verify`` > 1) one MTP verify block
    of ``verify`` tokens through the real ``_mtp_verify_target`` with one draft
    accepted (the rest rolled back by the real commit)."""
    from mlx_vlm.speculative.mtp import _mtp_verify_target

    lm = _lm_of(model)
    # Model-level position state is the same for both arms (it is not cache).
    saved = {
        k: getattr(lm, k) for k in ("_position_ids", "_rope_deltas") if hasattr(lm, k)
    }

    def logits(ids):
        out = lm(mx.array([list(ids)], dtype=mx.int32), cache=cache)
        out = getattr(out, "logits", out)
        mx.eval(out)
        return out

    outputs = []
    pos = 0
    try:
        if chunk:
            outputs.append(("chunk", logits(tokens[pos : pos + chunk])))
            pos += chunk
        for i in range(steps):
            outputs.append((f"step{i}", logits([int(tokens[pos])])))
            pos += 1
        if verify > 1:
            block = mx.array([list(tokens[pos : pos + verify])], dtype=mx.int32)
            result = _mtp_verify_target(
                lm,
                block,
                cache,
                lambda x: mx.argmax(x, axis=-1),
                sample_target_tokens=False,
            )
            outputs.append(("verify.hidden", result.hidden))
            mx.eval(result.hidden)
            result.commit(lm, cache, 1, verify)  # one draft accepted, the rest rejected
            pos += 2
            outputs.append(("after-verify", logits([int(tokens[pos])])))
    finally:
        for k, v in saved.items():
            setattr(lm, k, v)
    mx.eval(_arrays(cache))
    return Continuation(outputs, observe(cache))


def compare_continuations(a: Continuation, b: Continuation):
    diffs = []
    worst = 0.0
    for (na, xa), (nb, xb) in zip(a.outputs, b.outputs):
        same, detail, delta = _array_diff(xa, xb)
        if not same:
            diffs.append(Diff("continuation", na, "content", detail, delta))
            worst = max(worst, delta if delta is not None else float("inf"))
    if len(a.outputs) != len(b.outputs):
        diffs.append(Diff("continuation", "*", "content", "different output count"))
    state = compare(a.final, b.final)
    return diffs, state, worst


# ---- running and capturing -----------------------------------------------------
@dataclass
class Capture:
    offset: int
    how: str  # prefill | decode | mtp | prompt-end | final
    reference: Any
    rewind: RewindPoint
    legacy: DeltaNetSnapshot
    reference_used_rows: Any = None


@dataclass
class Run:
    prompt_len: int
    tokens: List[int]
    captures: Dict[int, Capture]
    writers: List[Tuple[int, str]]  # (offset reached, by what), in run order
    cache: Any
    rounds: List[Tuple[int, int]] = field(default_factory=list)
    partition: List[int] = field(default_factory=list)

    def writer_of(self, b: int, n: int) -> str:
        """Which ways wrote the rows (b, n]."""
        ways = []
        prev = 0
        for offset, how in self.writers:
            if offset > b and prev < n:
                if how not in ways:
                    ways.append(how)
            prev = offset
            if offset >= n:
                break
        return "+".join(ways)


class _Recorder:
    def __init__(
        self, prefill_targets, yield_targets, used_rows_reference, mtp, legacy=True
    ):
        self.prefill_targets = set(int(t) for t in prefill_targets)
        # None: every yield offset; a set: those offsets; a callable
        # ``(offset, captured_offsets) -> bool``: decided at each yield.
        self.yield_targets = yield_targets
        self.used_rows_reference = used_rows_reference
        self.mtp = mtp
        self.legacy = legacy
        self.captures: Dict[int, Capture] = {}
        self.writers: List[Tuple[int, str]] = []
        self.partition: List[int] = []
        self.cache = None
        self.yields = 0

    def wants(self, offset) -> bool:
        if self.yield_targets is None:
            return True
        if callable(self.yield_targets):
            return bool(self.yield_targets(offset, set(self.captures)))
        return offset in self.yield_targets

    def capture(self, cache, offset, how):
        if offset in self.captures:
            return
        for path, leaf in iter_leaves(cache):
            if leaf_kind(leaf) == "recurrent" and leaf._speculation is not None:
                raise AssertionError(f"capture inside an open transaction at {path}")
        # The legacy snapshot keeps references, exactly as the session ring does.
        legacy = capture_legacy_snapshot(cache, offset) if self.legacy else None
        reference = clone_cache(cache, used_rows_only=self.used_rows_reference)
        rewind = capture_rewind_point(cache, offset)
        self.captures[offset] = Capture(offset, how, reference, rewind, legacy)

    def on_checkpoint(self, absolute, cache):
        self.writers.append((absolute, "prefill"))
        if absolute in self.prefill_targets:
            self.capture(cache, absolute, "prefill")

    def on_yield(self, cache, prompt_len):
        offset = cache_offset(cache)
        # The prompt's last step is prefill; MTP's first yield sits there.
        how = (
            ("mtp" if self.mtp else "decode") if offset > prompt_len else "prefill-end"
        )
        if not self.writers or self.writers[-1][0] != offset:
            if (self.writers[-1][0] if self.writers else 0) < prompt_len <= offset:
                self.writers.append((prompt_len, "prefill"))
            if offset > prompt_len:
                self.writers.append((offset, how))
        self.yields += 1
        if self.wants(offset):
            self.capture(cache, offset, how)


@contextlib.contextmanager
def capturing(recorder: _Recorder):
    """Wrap ``dispatch.generate_step`` so the real run is observed, not changed:
    the repo's own checkpoint hook gets our prefill boundaries (chained to any the
    route already asks for) and every yield is a capture opportunity."""
    real = _dispatch.generate_step

    def wrapped(input_ids, model, pixel_values, mask, **kw):
        theirs = kw.pop("prompt_cache_checkpoint", None)
        their_lengths = list(kw.pop("prompt_cache_checkpoint_lengths", None) or [])
        their_len = kw.pop("prompt_cache_checkpoint_len", None)
        cache = kw["prompt_cache"]
        recorder.cache = cache
        start = cache_offset(cache)
        total = int(input_ids.shape[1])
        mine = sorted(
            t - start for t in recorder.prefill_targets if 0 < t - start < total
        )
        wanted = set(their_lengths) | ({their_len} if their_len is not None else set())

        def checkpoint(n, prompt_cache):
            recorder.partition.append(start + n)
            if theirs is not None and n in wanted:
                theirs(n, prompt_cache)
            recorder.on_checkpoint(start + n, prompt_cache)

        gen = real(
            input_ids,
            model,
            pixel_values,
            mask,
            prompt_cache_checkpoint=checkpoint,
            prompt_cache_checkpoint_lengths=sorted(set(their_lengths) | set(mine)),
            prompt_cache_checkpoint_len=their_len,
            **kw,
        )
        try:
            for item in gen:
                recorder.on_yield(cache, start + total)
                yield item
        finally:
            gen.close()

    _dispatch.generate_step = wrapped
    try:
        yield recorder
    finally:
        _dispatch.generate_step = real


class Detokenizer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.text = ""
        self.last_segment = ""

    def add_token(self, token, skip_special_token_ids=()):
        self.last_segment = f"<{int(token)}>"
        self.text += self.last_segment

    def finalize(self):
        self.last_segment = ""


class IdTokenizer:
    """Just enough processor for ``stream_generate`` on ids (no stop tokens)."""

    pad_token = "<pad>"
    eos_token = "<eos>"

    def __init__(self):
        self.stopping_criteria = StoppingCriteria([], None, additional_eos_token_ids=[])
        self.detokenizer = Detokenizer()

    def decode(self, ids):
        return " ".join(str(int(i)) for i in ids)

    def __call__(self, prompts, **kwargs):
        text = prompts[0] if isinstance(prompts, list) else prompts
        ids = [int(t) for t in text.split()]
        return SimpleNamespace(
            input_ids=mx.array([ids]), attention_mask=mx.ones((1, len(ids)))
        )


class NoStop(StoppingCriteria):
    """A stopping criteria that never stops (so a run writes exactly
    ``max_tokens``). A subclass, not a replacement: ``stream_generate`` keeps MTP
    on only while ``type(criteria).__call__ is StoppingCriteria.__call__``."""

    class _NoTokens(list):
        """``stream_generate`` appends chat stop tokens to ``eos_token_ids``
        directly; a real tokenizer has them. This list stays empty."""

        def append(self, item):
            return None

        def extend(self, items):
            return None

    def reset(self, eos_token_ids=None):
        self.eos_token_ids = NoStop._NoTokens()

    def add_eos_token_ids(self, new_eos_token_ids=None):
        return None


@contextlib.contextmanager
def never_stopping(processor):
    holders = [processor]
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        holders.append(tokenizer)
    saved = [(h, getattr(h, "stopping_criteria", None)) for h in holders]
    for h, criteria in saved:
        if criteria is not None:
            h.stopping_criteria = NoStop([], getattr(criteria, "tokenizer", None))
    try:
        yield
    finally:
        for h, criteria in saved:
            if criteria is not None:
                h.stopping_criteria = criteria


@contextlib.contextmanager
def recording_rounds(rounds: list):
    """Record every MTP round's (accepted drafts, drafted) as the real acceptance
    walk reports it, by wrapping ``_record_speculative_round`` where
    ``_mtp_rounds`` looks it up."""
    from mlx_vlm.speculative import mtp

    real = mtp._record_speculative_round

    def record(draft_model, accepted, draft_count):
        rounds.append((int(accepted), int(draft_count)))
        return real(draft_model, accepted, draft_count)

    mtp._record_speculative_round = record
    try:
        yield rounds
    finally:
        mtp._record_speculative_round = real


def run_and_capture(
    model,
    processor,
    prompt: Sequence[int],
    *,
    prefill_targets: Sequence[int] = (),
    yield_targets=None,
    max_tokens: int,
    make_cache=None,
    used_rows_reference: bool = False,
    legacy: bool = True,
    drafter=None,
    block_size: Optional[int] = None,
    **gen_kwargs,
) -> Run:
    """One run of the serial route with captures at the given boundaries."""
    lm = _lm_of(model)
    cache = make_cache() if make_cache is not None else lmcache.make_prompt_cache(lm)
    recorder = _Recorder(
        prefill_targets, yield_targets, used_rows_reference, drafter is not None, legacy
    )
    if drafter is not None:
        gen_kwargs.update(draft_model=drafter, draft_kind="mtp")
        if block_size is not None:
            gen_kwargs["draft_block_size"] = block_size
    emitted, rounds = [], []
    with capturing(recorder), never_stopping(processor), recording_rounds(rounds):
        for result in _dispatch.stream_generate(
            model,
            processor,
            "",
            input_ids=mx.array([list(prompt)], dtype=mx.int32),
            prompt_cache=cache,
            max_tokens=max_tokens,
            **gen_kwargs,
        ):
            emitted.append(int(result.token))
    mx.eval(_arrays(cache))
    final = cache_offset(cache)
    tokens = list(prompt) + emitted
    if final > len(tokens):
        raise AssertionError(f"cache holds {final} rows for {len(tokens)} tokens")
    if final not in recorder.captures:
        recorder.capture(cache, final, "final")
    return Run(
        prompt_len=len(prompt),
        tokens=tokens,
        captures=recorder.captures,
        writers=recorder.writers,
        cache=cache,
        rounds=rounds,
        partition=recorder.partition,
    )


# ---- evaluation ---------------------------------------------------------------
@dataclass
class PairResult:
    b: int
    n: int
    b_how: str
    written_by: str
    method: str
    equal: bool
    content_diffs: List[Diff]
    other_diffs: List[Diff]
    continuation_equal: Optional[bool] = None
    continuation_diffs: List[Diff] = field(default_factory=list)
    continuation_state_diffs: List[Diff] = field(default_factory=list)
    max_logit_diff: float = 0.0
    negative: Optional[dict] = None
    sensitivity: Optional[dict] = None
    layer_classes: Dict[str, str] = field(default_factory=dict)

    @property
    def holds(self) -> bool:
        return self.equal and self.continuation_equal is not False

    def per_layer_class(self) -> dict:
        """Per leaf class: equal or not, the largest difference, the layers that
        differ (state after the cut, and state after the continuation)."""
        out = {}
        for path, cls in sorted(self.layer_classes.items()):
            row = out.setdefault(
                cls,
                {"layers": 0, "equal": True, "max_abs_diff": 0.0, "differing": []},
            )
            row["layers"] += 1
            mine = [
                d
                for d in content(self.content_diffs)
                + content(self.continuation_state_diffs)
                if d.path == path
            ]
            if mine:
                row["equal"] = False
                if path not in row["differing"]:
                    row["differing"].append(path)
                for d in mine:
                    worst = float("inf") if d.max_abs is None else d.max_abs
                    row["max_abs_diff"] = max(row["max_abs_diff"], worst)
        return out

    def summary(self) -> dict:
        def rows(ds):
            return [
                {
                    "path": d.path,
                    "field": d.field,
                    "category": d.category,
                    "detail": d.detail,
                    "max_abs": d.max_abs,
                }
                for d in ds
            ]

        return {
            "b": self.b,
            "n": self.n,
            "b_reached_by": self.b_how,
            "rows_after_b_written_by": self.written_by,
            "method": self.method,
            "holds": self.holds,
            "state_equal": self.equal,
            "continuation_equal": self.continuation_equal,
            "per_layer_class": self.per_layer_class(),
            "max_logit_diff": self.max_logit_diff,
            "content_diffs": rows(self.content_diffs),
            "other_diffs": rows(self.other_diffs),
            "continuation_diffs": rows(self.continuation_diffs),
            "continuation_state_diffs": rows(content(self.continuation_state_diffs)),
            "negative_control": self.negative,
            "sensitivity": self.sensitivity,
        }


def continuation_tokens(run: Run, b: int, count: int) -> List[int]:
    """The run's own tokens after b; past the end, tokens of the run's prompt at
    irregular positions. Never an invented id: an id outside the embedding table
    is not an error in MLX, it gathers whatever memory follows the table, and the
    continuation then differs from call to call (this happened: a filler taken
    modulo a config's ``vocab_size`` larger than the tiny model's table)."""
    toks = list(run.tokens[b : b + count])
    i = 0
    while len(toks) < count:
        toks.append(run.tokens[(7 * (b + i) + 3) % run.prompt_len])
        i += 1
    return toks


def _has_recurrent(cache) -> bool:
    return any(
        not (callable(getattr(l, "is_trimmable", None)) and l.is_trimmable())
        for _, l in iter_leaves(cache)
    )


def perturb_kv_row(cache, row: int) -> str:
    """Change one used KV row of the first KV leaf; returns its path."""
    from mlx_vlm.turboquant import TurboQuantMSEState

    for path, leaf in iter_leaves(cache):
        kind = leaf_kind(leaf)
        if kind == "kv":
            keys = copy_array(leaf.keys)
            keys[..., row, :] = keys[..., row, :] + 1
            leaf.keys = keys
            return path
        if kind == "quantized":
            parts = [copy_array(p) for p in leaf.keys]
            parts[0][..., row, :] = parts[0][..., row, :] ^ 1
            leaf.keys = type(leaf.keys)(parts)
            return path
        if kind == "turboquant":
            state = clone_tree(leaf.keys)
            # Field 1 holds the packed codes (``indices`` / ``mse_indices``).
            if not isinstance(state, TurboQuantMSEState) and not hasattr(
                state, "mse_indices"
            ):
                raise AssertionError(f"unexpected TurboQuant state {type(state)}")
            codes = state[1]
            codes[..., row, :] = codes[..., row, :] ^ 1
            leaf.keys = state
            leaf._cached_state, leaf._cached_state_offset = None, -1
            return path
    raise AssertionError("no KV leaf")


def perturb_metadata(cache) -> str:
    """Change one metadata value: a recurrent leaf's left padding when the layout
    has one (the mask a continuation builds reads it), else a KV leaf's offset."""
    for path, leaf in iter_leaves(cache):
        if leaf_kind(leaf) == "recurrent":
            leaf.left_padding = mx.array([1])
            return f"{path}.left_padding"
    for path, leaf in iter_leaves(cache):
        if leaf_kind(leaf) in ("kv", "quantized", "turboquant"):
            leaf.trim(1)
            return f"{path}.offset"
    raise AssertionError("no leaf")


def evaluate_pair(
    model,
    run: Run,
    b: int,
    n: int,
    *,
    method: str = "own",
    chunk: int = 4,
    steps: int = 3,
    verify: int = 3,
    vocab: Optional[int] = None,  # when given, every continuation id is checked
    continuation: bool = True,
    negative: bool = False,
    sensitivity: bool = False,
    source_live: bool = False,
    source_transform=None,
) -> PairResult:
    """Cut a copy of the cache at n to b and compare it with the reference at b.

    The copy at n is the capture taken at n, or (``source_live``, n the end of the
    run) a full copy of the run's own cache, capacity and floor included."""
    ref_cap = run.captures[b]
    src_cap = run.captures[n]
    reference = ref_cap.reference
    if source_live and n != cache_offset(run.cache):
        raise ValueError("a live source is the cache at the end of the run")

    def source():
        out = clone_cache(run.cache if source_live else src_cap.reference)
        if source_transform is not None:
            out = source_transform(out)
        return out

    def cut_copy():
        if method == "own":
            return cut(source(), b, ref_cap.rewind)
        if method == "legacy":
            return cut_legacy(source(), b, ref_cap.legacy)
        raise ValueError(method)

    cand = cut_copy()
    ref_obs = observe(reference)
    diffs = compare(observe(cand), ref_obs)
    result = PairResult(
        b=b,
        n=n,
        b_how=ref_cap.how,
        written_by=run.writer_of(b, n),
        method=method,
        equal=not content(diffs),
        content_diffs=content(diffs),
        other_diffs=[d for d in diffs if d.category != "content"],
        layer_classes={path: obs["class"][1] for path, obs in ref_obs.items()},
    )
    toks = continuation_tokens(run, b, chunk + steps + verify + 1)
    if vocab is not None and not all(0 <= t < vocab for t in toks):
        raise ValueError(f"continuation token outside the vocabulary: {toks}")
    if continuation:
        ref_run = continue_cache(
            model, clone_cache(reference), toks, chunk=chunk, steps=steps, verify=verify
        )
        cand_run = continue_cache(
            model, cand, toks, chunk=chunk, steps=steps, verify=verify
        )
        cdiffs, sdiffs, worst = compare_continuations(cand_run, ref_run)
        result.continuation_diffs = cdiffs
        result.continuation_state_diffs = sdiffs
        result.continuation_equal = not cdiffs and not content(sdiffs)
        result.max_logit_diff = worst
    if negative and _has_recurrent(reference):
        bad = cut(source(), b, None, keep_later=True)
        ndiffs = content(compare(observe(bad), observe(reference)))
        nref = continue_cache(
            model, clone_cache(reference), toks, chunk=chunk, steps=steps, verify=0
        )
        nbad = continue_cache(model, bad, toks, chunk=chunk, steps=steps, verify=0)
        ncd, _, nworst = compare_continuations(nbad, nref)
        result.negative = {
            "detected_by_comparison": bool(ndiffs),
            "detected_by_logits": bool(ncd),
            "layers_differing": sorted({d.path for d in ndiffs}),
            "max_logit_diff": nworst,
        }
    if sensitivity:
        row_copy = cut_copy()
        row_path = perturb_kv_row(row_copy, b - 1)
        rdiffs = content(compare(observe(row_copy), observe(reference)))
        meta_copy = cut_copy()
        meta_path = perturb_metadata(meta_copy)
        mdiffs = content(compare(observe(meta_copy), observe(reference)))
        result.sensitivity = {
            "kv_row": row_path,
            "kv_row_detected": any(d.path == row_path for d in rdiffs),
            "metadata": meta_path,
            "metadata_detected": bool(mdiffs),
        }
    return result


def standard_pairs(run: Run, *, limit_per_b: int = 2) -> List[Tuple[int, int]]:
    """For every captured b: (b, final) and (b, the next captured boundary)."""
    offsets = sorted(run.captures)
    final = offsets[-1]
    pairs = []
    for i, b in enumerate(offsets[:-1]):
        pairs.append((b, final))
        if limit_per_b > 1 and offsets[i + 1] != final:
            pairs.append((b, offsets[i + 1]))
    return pairs


class ScriptedDrafter:
    """Replace a real MTP drafter's proposals (its own cache still evolves) with a
    script: ``propose(position) -> token``. The verify / accept / rollback code
    that runs on the TARGET cache is the production one."""

    def __init__(self, drafter, propose):
        self.drafter = drafter
        self.propose = propose
        self.position = 0
        cls = type(drafter)
        this = self

        def reset(*args, **kwargs):
            this.position = 1  # the prompt step's token is already emitted
            return cls.reset(drafter, *args, **kwargs)

        def draft_block(last_bonus, hidden, cache, block_size, sampler, *a, **kw):
            cls.draft_block(
                drafter, last_bonus, hidden, cache, block_size, sampler, *a, **kw
            )
            drafts = [this.propose(this.position + j) for j in range(block_size - 1)]
            return mx.array([drafts], dtype=mx.int32)

        def accept(verify_hidden, draft_tokens, accepted, new_tokens, *a, **kw):
            this.position += len(new_tokens)
            return cls.accept_verified_tokens(
                drafter, verify_hidden, draft_tokens, accepted, new_tokens, *a, **kw
            )

        drafter.reset = reset
        drafter.draft_block = draft_block
        drafter.accept_verified_tokens = accept


def mixed_script(path: Sequence[int], vocab: int):
    """Propose the given emission except at an irregular set of positions, so some
    rounds accept every draft, some reject the first, and some accept a part."""

    def propose(position):
        token = path[position] if position < len(path) else 0
        wrong = (position * 7 + 3) % 5 == 0
        return (token + 1) % vocab if wrong else token

    return propose


def mtp_run(model, drafter_factory, prompt, *, block_size, iterations=3, **kw):
    """An MTP run with a scripted drafter whose script is the run's own emission
    (iterated, since greedy MTP's emission is the target's and the script only
    decides acceptance)."""
    plain = list(kw.pop("path", []))
    run = None
    for _ in range(iterations):
        drafter = drafter_factory()
        ScriptedDrafter(drafter, mixed_script(plain, VOCAB))
        run = run_and_capture(
            model, IdTokenizer(), prompt, drafter=drafter, block_size=block_size, **kw
        )
        emitted = run.tokens[run.prompt_len :]
        if emitted == plain:
            break
        plain = emitted
    return run


def summarize(results: Sequence[PairResult]) -> dict:
    out = {}
    for r in results:
        key = f"{r.method}|b:{r.b_how}|rows:{r.written_by}"
        row = out.setdefault(key, {"pairs": 0, "holds": 0, "failing": []})
        row["pairs"] += 1
        if r.holds:
            row["holds"] += 1
        else:
            row["failing"].append((r.b, r.n))
    return out


# --------------------------------------------------------------------------- fixtures
VOCAB = 64


def _qwen_text(**over):
    base = dict(
        model_type="qwen3_5_text",
        hidden_size=32,
        intermediate_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        num_hidden_layers=6,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        num_key_value_heads=1,
        max_position_embeddings=2048,
        full_attention_interval=2,
        head_dim=16,
        tie_word_embeddings=False,
    )
    base.update(over)
    return base


def tiny_qwen(*, moe=False, dtype=mx.float16, seed=0, **over):
    """Tiny Qwen3.5-family target (the served models' code): GatedDeltaNet +
    full attention (``full_attention_interval=1`` gives attention only)."""
    from mlx_vlm.models.qwen3_5.config import ModelConfig, VisionConfig

    mx.random.seed(seed)
    vision = VisionConfig(
        model_type="qwen3_5",
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        out_hidden_size=32,
        num_heads=1,
        in_channels=3,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=1,
        num_position_embeddings=4,
    )
    if moe:
        from mlx_vlm.models.qwen3_5_moe.config import ModelConfig as MoeModelConfig
        from mlx_vlm.models.qwen3_5_moe.config import TextConfig as MoeText
        from mlx_vlm.models.qwen3_5_moe.language import LanguageModel as MoeLM

        text = _qwen_text(
            model_type="qwen3_5_moe_text",
            num_experts=4,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=32,
            moe_intermediate_size=16,
            **over,
        )
        text.pop("intermediate_size")
        cfg = MoeText.from_dict(text)
        lm = MoeLM(
            cfg,
            config=MoeModelConfig(
                text_config=cfg, vision_config=vision, model_type="qwen3_5_moe"
            ),
        )
    else:
        from mlx_vlm.models.qwen3_5.config import TextConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel

        cfg = TextConfig(**_qwen_text(**over))
        lm = LanguageModel(
            cfg,
            config=ModelConfig(
                text_config=cfg, vision_config=vision, model_type="qwen3_5"
            ),
        )
    lm.model.norm.weight = lm.model.norm.weight * 4.0  # a sharper head
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    return lm


def wrap_lm(lm):
    """The ``model`` stream_generate expects around a bare language model."""

    def get_input_embeddings(input_ids, pixel_values, mask=None, **kwargs):
        return SimpleNamespace(
            inputs_embeds=lm.model.embed_tokens(input_ids), to_dict=lambda: {}
        )

    config = copy.copy(lm.config)
    config.eos_token_id = None
    return SimpleNamespace(
        language_model=lm, get_input_embeddings=get_input_embeddings, config=config
    )


def qwen_drafter(lm, *, block=3, seed=1):
    from mlx_vlm.speculative.drafters.qwen3_5_mtp import ModelConfig as MTPConfig
    from mlx_vlm.speculative.drafters.qwen3_5_mtp import Qwen3_5MTPDraftModel

    text_config = copy.deepcopy(lm.config.text_config)
    text_config.mtp_num_hidden_layers = 1
    mx.random.seed(seed)
    drafter = Qwen3_5MTPDraftModel(MTPConfig(text_config=text_config, block_size=block))
    drafter.set_dtype(lm.model.norm.weight.dtype)
    mx.eval(drafter.parameters())
    return drafter


def tiny_inkling():
    """Tiny Inkling: every layer is CacheList(KVCache, ArraysCache(4))."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_models import build_config, model_case

    from mlx_vlm.models import inkling

    mx.random.seed(0)
    model = inkling.Model(build_config(inkling, model_case("inkling")["config"]))
    mx.eval(model.parameters())
    return model


def inkling_drafter(model, *, block=3, seed=1):
    from mlx_vlm.speculative.drafters.inkling_mtp.config import InklingMTPConfig
    from mlx_vlm.speculative.drafters.inkling_mtp.inkling_mtp import (
        InklingMTPDraftModel,
    )

    mx.random.seed(seed)
    drafter = InklingMTPDraftModel(
        InklingMTPConfig(
            text_config=copy.deepcopy(model.config.text_config), block_size=block
        )
    )
    mx.eval(drafter.parameters())
    return drafter


def tiny_llama(dtype=mx.float16):
    """A pure-attention target (no recurrent layer anywhere)."""
    from mlx_vlm.models import llama

    cfg = llama.ModelConfig(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        vocab_size=VOCAB,
        head_dim=16,
        tie_word_embeddings=False,
    )
    mx.random.seed(0)
    model = llama.Model(cfg)
    model.config.eos_token_id = None
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def prompt_ids(n, seed=0):
    rng = np.random.RandomState(seed)
    return [int(x) for x in rng.randint(1, VOCAB, size=n)]


# --------------------------------------------------------------------------- tests
import pytest  # noqa: E402  (the harness above must import without pytest)

TQ4 = dict(kv_bits=4, kv_quant_scheme="turboquant", quantized_kv_start=0)
PROMPT_LEN = 300
CHUNK = 64
# Small b (1, 2); TurboQuant's eval cadence (multiples of 50); chunk edges (64,
# 128, 256); inside a chunk and inside KVCache's 256-row allocation step (100,
# 255); the step edge from both sides (255, 256, 257).
PREFILL_BS = (1, 2, 50, 64, 100, 128, 255, 256, 257)
DECODE_TOKENS = 8
MTP_TOKENS = 14
MTP_BLOCK = 4  # three drafts and the verifier bonus per round


@dataclass
class Layout:
    name: str
    build: Any  # () -> model
    gen: dict
    drafter: Any = None  # (model) -> drafter
    verify: int = 3  # continuation verify block (0: the model has no verifier)
    expect: Tuple[str, ...] = ()  # leaf classes the layout must contain


def _qwen(**kw):
    return lambda: wrap_lm(tiny_qwen(**kw))


def _qwen_drafter(model):
    return qwen_drafter(model.language_model, block=MTP_BLOCK)


LAYOUTS = {
    "attn-fp16": Layout("attn-fp16", tiny_llama, {}, verify=0, expect=("KVCache",)),
    "attn-tq4": Layout(
        "attn-tq4", tiny_llama, TQ4, verify=0, expect=("TurboQuantKVCache", "KVCache")
    ),
    "hybrid-fp16": Layout(
        "hybrid-fp16", _qwen(), {}, _qwen_drafter, expect=("ArraysCache", "KVCache")
    ),
    "hybrid-bf16": Layout(
        "hybrid-bf16",
        _qwen(dtype=mx.bfloat16),
        {},
        expect=("ArraysCache", "KVCache"),
    ),
    "hybrid-tq4": Layout(
        "hybrid-tq4",
        _qwen(),
        TQ4,
        _qwen_drafter,
        expect=("ArraysCache", "TurboQuantKVCache", "KVCache"),
    ),
    "moe-tq4": Layout(
        "moe-tq4",
        _qwen(moe=True),
        TQ4,
        _qwen_drafter,
        expect=("ArraysCache", "TurboQuantKVCache", "KVCache"),
    ),
    "prealloc-fp16": Layout(
        "prealloc-fp16",
        _qwen(),
        dict(kv_prealloc_tokens=1024),
        _qwen_drafter,
        expect=("ArraysCache", "PreallocKVCache"),
    ),
    "prealloc-tq4": Layout(
        "prealloc-tq4",
        _qwen(),
        dict(TQ4, kv_prealloc_tokens=1024),
        _qwen_drafter,
        expect=("ArraysCache", "TurboQuantKVCache", "PreallocKVCache"),
    ),
    "uniform4": Layout(
        "uniform4",
        _qwen(head_dim=32),
        dict(
            kv_bits=4, kv_quant_scheme="uniform", quantized_kv_start=0, kv_group_size=32
        ),
        _qwen_drafter,
        expect=("ArraysCache", "QuantizedKVCache"),
    ),
    "nested": Layout(
        "nested",
        tiny_inkling,
        {},
        lambda model: inkling_drafter(model, block=MTP_BLOCK),
        expect=("CacheList", "ArraysCache", "KVCache"),
    ),
}

_MODELS: Dict[str, Any] = {}
_RUNS: Dict[Tuple[str, str], Run] = {}


def layout_model(layout: Layout):
    if layout.name not in _MODELS:
        _MODELS[layout.name] = layout.build()
    return _MODELS[layout.name]


def plain_run(layout: Layout) -> Run:
    key = (layout.name, "plain")
    if key not in _RUNS:
        _RUNS[key] = run_and_capture(
            layout_model(layout),
            IdTokenizer(),
            prompt_ids(PROMPT_LEN),
            prefill_targets=PREFILL_BS,
            max_tokens=DECODE_TOKENS,
            temperature=0.0,
            prefill_step_size=CHUNK,
            **layout.gen,
        )
    return _RUNS[key]


def speculative_run(layout: Layout) -> Run:
    key = (layout.name, "mtp")
    if key not in _RUNS:
        model = layout_model(layout)
        _RUNS[key] = mtp_run(
            model,
            lambda: layout.drafter(model),
            prompt_ids(PROMPT_LEN),
            block_size=MTP_BLOCK,
            path=plain_run(layout).tokens[PROMPT_LEN:],
            prefill_targets=(1, 100, 256),
            max_tokens=MTP_TOKENS,
            temperature=0.0,
            prefill_step_size=CHUNK,
            **layout.gen,
        )
    return _RUNS[key]


def _failures(results):
    bad = []
    for r in results:
        problems = []
        if not r.holds:
            problems.append("cut != reference")
        if r.negative is not None and not (
            r.negative["detected_by_comparison"] and r.negative["detected_by_logits"]
        ):
            problems.append(f"negative control missed {r.negative}")
        if r.sensitivity is not None and not (
            r.sensitivity["kv_row_detected"] and r.sensitivity["metadata_detected"]
        ):
            problems.append(f"comparison insensitive {r.sensitivity}")
        if problems:
            s = r.summary()
            bad.append(
                {
                    "b": r.b,
                    "n": r.n,
                    "b_by": r.b_how,
                    "rows_by": r.written_by,
                    "problems": problems,
                    "content": s["content_diffs"][:4],
                    "continuation": s["continuation_diffs"][:3],
                    "after": s["continuation_state_diffs"][:3],
                }
            )
    return bad


def _evaluate(model, run, layout, *, negative_all=False, **kw):
    final = cache_offset(run.cache)
    results = []
    sensitive = {min(run.captures), max(o for o in run.captures if o < final)}
    for b, n in standard_pairs(run):
        results.append(
            evaluate_pair(
                model,
                run,
                b,
                n,
                vocab=VOCAB,
                verify=layout.verify,
                negative=negative_all or n == final,
                sensitivity=n == final and b in sensitive,
                **kw,
            )
        )
    return results


@pytest.mark.parametrize("name", list(LAYOUTS))
def test_a1_a_cut_record_is_the_checkpoint_of_the_same_run(name):
    """Per layout: every captured b against every later capture n (the end of the
    run and the next boundary), plain decoding and MTP runs."""
    layout = LAYOUTS[name]
    model = layout_model(layout)
    runs = [plain_run(layout)]
    if layout.drafter is not None:
        runs.append(speculative_run(layout))
    results = []
    for run in runs:
        kinds = {type(leaf).__name__ for _, leaf in iter_leaves(run.cache)}
        kinds |= {type(c).__name__ for c in run.cache}
        assert set(layout.expect) <= kinds, kinds
        results += _evaluate(model, run, layout)
    failures = _failures(results)
    assert not failures, json.dumps(failures, indent=1, default=str)

    # Coverage: how b was reached, and what wrote the rows after it.
    reached = {r.b_how for r in results}
    written = {w for r in results for w in r.written_by.split("+")}
    want = {"prefill", "decode"} | ({"mtp"} if layout.drafter else set())
    assert want <= reached | {"prefill-end"} and want <= written, (reached, written)
    pairs = {(r.b, r.n) for r in results}
    assert (1, cache_offset(runs[0].cache)) in pairs  # small b
    assert any(n - b == 1 for b, n in pairs)  # b = n - 1
    assert {b for b, _ in pairs} >= set(PREFILL_BS)
    negatives = [r.negative for r in results if r.negative is not None]
    if _has_recurrent(runs[0].cache):
        assert negatives and all(
            n["detected_by_comparison"] and n["detected_by_logits"] for n in negatives
        )
    sens = [r.sensitivity for r in results if r.sensitivity is not None]
    assert sens and all(s["kv_row_detected"] and s["metadata_detected"] for s in sens)
    if layout.drafter is not None:
        rounds = runs[-1].rounds
        assert any(a == d for a, d in rounds), rounds  # every draft accepted
        assert any(0 < a < d for a, d in rounds), rounds  # accepted, then rejected
        assert any(a == 0 for a, d in rounds), rounds  # the first draft rejected
        assert any(r.b_how == "mtp" for r in results)


def _compact(layers):
    from mlx_vlm.apc_serial import compact_layers

    return compact_layers(layers, release=False)


def _expanded(layers):
    from mlx_vlm.apc_serial import compact_layers, expand_layers

    return expand_layers(compact_layers(layers, release=False), 1024, move=False)


@pytest.mark.parametrize(
    "name", ["hybrid-tq4", "prealloc-tq4", "prealloc-fp16", "uniform4", "nested"]
)
@pytest.mark.parametrize("record", ["compact", "expanded"])
def test_a1_holds_for_a_compact_record_and_for_one_expanded_again(name, record):
    """Stage 1's own conversions (``compact_layers``; ``expand_layers`` of the
    compact copy to a 1024-row floor) make the record that is then cut."""
    layout = LAYOUTS[name]
    model = layout_model(layout)
    run = plain_run(layout)
    final = cache_offset(run.cache)
    transform = _compact if record == "compact" else _expanded
    results = [
        evaluate_pair(
            model,
            run,
            b,
            final,
            vocab=VOCAB,
            verify=layout.verify,
            source_live=True,
            source_transform=transform,
            negative=b in (1, 257),
        )
        for b in sorted(run.captures)
        if b < final
    ]
    failures = _failures(results)
    assert not failures, json.dumps(failures, indent=1, default=str)
    if record == "compact":  # the copy really is compact: no unused rows
        for _, leaf in iter_leaves(_compact(run.cache)):
            obs = observe_leaf(leaf)
            if "capacity" in obs:
                assert obs["capacity"][1] == obs["offset"][1], obs["class"]


@pytest.mark.parametrize("name", ["hybrid-tq4", "moe-tq4", "nested"])
def test_a1_with_references_of_used_rows_only_and_the_live_floor_as_source(name):
    """The probe's memory-bounded mode: each reference holds only its used rows,
    the record cut is the run's own cache with its whole allocation."""
    layout = LAYOUTS[name]
    model = layout_model(layout)
    run = run_and_capture(
        model,
        IdTokenizer(),
        prompt_ids(PROMPT_LEN),
        prefill_targets=(1, 100, 257),
        yield_targets={PROMPT_LEN + 1, PROMPT_LEN + 4},
        max_tokens=DECODE_TOKENS,
        used_rows_reference=True,
        legacy=False,
        temperature=0.0,
        prefill_step_size=CHUNK,
        **layout.gen,
    )
    for cap in run.captures.values():
        for _, leaf in iter_leaves(cap.reference):
            obs = observe_leaf(leaf)
            if "capacity" in obs:
                assert obs["capacity"][1] == obs["offset"][1]
    final = cache_offset(run.cache)
    results = [
        evaluate_pair(
            model,
            run,
            b,
            final,
            vocab=VOCAB,
            verify=layout.verify,
            source_live=True,
            negative=True,
            sensitivity=True,
        )
        for b in sorted(run.captures)
        if b < final
    ]
    failures = _failures(results)
    assert not failures, json.dumps(failures, indent=1, default=str)


@pytest.mark.parametrize("name", ["hybrid-tq4", "moe-tq4", "prealloc-tq4"])
def test_the_legacy_rewind_agrees_on_flat_hybrid_layouts(name):
    """The legacy session cache's own rewind (``_capture_arrays_layers_for_snapshot``
    references + ``_restore_live_prefix``) gives the same checkpoint on layouts
    whose recurrent leaves are top-level: it already relies on A1, and its
    by-reference snapshot is not overwritten by later writes."""
    layout = LAYOUTS[name]
    model = layout_model(layout)
    results = []
    for run in (plain_run(layout), speculative_run(layout)):
        final = cache_offset(run.cache)
        results += [
            evaluate_pair(
                model, run, b, final, method="legacy", vocab=VOCAB, verify=layout.verify
            )
            for b in sorted(run.captures)
            if b < final
        ]
    failures = _failures(results)
    assert not failures, json.dumps(failures, indent=1, default=str)


def test_the_legacy_helpers_do_not_see_recurrent_state_nested_in_a_cache_list():
    """Finding (not an A1 failure): the repo helpers that capture or restore a
    rewind state look at top-level ``ArraysCache`` leaves only. On a nested
    layout (Inkling: CacheList(KVCache, ArraysCache)) the legacy ring stores
    nothing, so the legacy route never rewinds such a chat; and those helpers,
    used as a cut, keep the LATER conv state. A stage-2 rewind point must recurse
    into CacheList (``capture_rewind_point`` above does)."""
    from mlx_vlm.snapshot import DeltaNetSnapshotRing

    layout = LAYOUTS["nested"]
    model = layout_model(layout)
    run = plain_run(layout)
    final = cache_offset(run.cache)
    b = 100
    assert all(s is None for s in capture_legacy_snapshot(run.cache, final).states)
    assert DeltaNetSnapshotRing().capture(final, run.cache) is None
    nested = set(run.captures[b].rewind.types)
    assert nested and all(path.endswith(".caches[1]") for path in nested)
    legacy = evaluate_pair(model, run, b, final, method="legacy", vocab=VOCAB)
    assert not legacy.equal and legacy.continuation_equal is False
    assert {d.path for d in legacy.content_diffs} == nested
    assert evaluate_pair(model, run, b, final, vocab=VOCAB).holds


def test_a_cache_lists_own_trim_cannot_cut_a_nested_recurrent_leaf():
    """``CacheList.trim`` calls ``trim`` on every member and ``ArraysCache`` has
    none: a nested record is cut leaf by leaf (as ``cut`` does)."""
    nested = lmcache.CacheList(lmcache.KVCache(), lmcache.ArraysCache(2))
    assert not nested.is_trimmable()
    with pytest.raises(AttributeError):
        nested.trim(1)


def _frozen(value):
    kind = value[0]
    if kind == "array":
        a = value[1]
        return [str(a.dtype), list(a.shape), np.array(_bits_view(a)).tobytes().hex()]
    if kind == "seq":
        return [value[1], [_frozen(v) for v in value[2]]]
    if kind in ("map", "object"):
        return [kind, {k: _frozen(v) for k, v in value[-1].items()}]
    return [kind, repr(value[1:])]


def _fingerprint(observation):
    return json.dumps(
        {p: {k: _frozen(v) for k, v in o.items()} for p, o in observation.items()},
        sort_keys=True,
    )


def test_a_reference_copy_and_a_rewind_point_do_not_change_when_the_run_goes_on():
    layout = LAYOUTS["hybrid-tq4"]
    model = layout_model(layout)
    run = run_and_capture(
        model,
        IdTokenizer(),
        prompt_ids(80),
        prefill_targets=(40,),
        max_tokens=2,
        legacy=False,
        temperature=0.0,
        prefill_step_size=CHUNK,
        **layout.gen,
    )
    cap = run.captures[40]
    rewind = {p: {"state": _obs_value(s)} for p, s in cap.rewind.states.items()}
    before = (_fingerprint(observe(cap.reference)), _fingerprint(rewind))
    lm = model.language_model
    for token in (5, 6, 7, 8):  # in-place writes into the live cache
        lm(mx.array([[token]], dtype=mx.int32), cache=run.cache)
    mx.eval(_arrays(run.cache))
    rewind = {p: {"state": _obs_value(s)} for p, s in cap.rewind.states.items()}
    assert (_fingerprint(observe(cap.reference)), _fingerprint(rewind)) == before


@pytest.mark.parametrize("name", ["hybrid-tq4", "uniform4", "prealloc-fp16", "nested"])
def test_the_comparison_sees_used_rows_and_metadata_and_ignores_unused_capacity(name):
    run = plain_run(LAYOUTS[name])
    base = run.captures[100].reference
    assert content(compare(observe(clone_cache(base)), observe(base))) == []
    for row in (0, 99):  # the first and the last used row
        changed = clone_cache(base)
        path = perturb_kv_row(changed, row)
        diffs = content(compare(observe(changed), observe(base)))
        # TurboQuant reports the row twice: as stored and as its ``state`` view.
        assert diffs and {d.path for d in diffs} == {path}, diffs
        assert all(d.max_abs for d in diffs), diffs
    changed = clone_cache(base)
    where = perturb_metadata(changed)
    assert content(compare(observe(changed), observe(base))), where
    changed = clone_cache(base)  # one recurrent / conv state element
    leaf = next(l for _, l in iter_leaves(changed) if leaf_kind(l) == "recurrent")
    leaf.cache[0] = leaf.cache[0] + 1
    assert content(compare(observe(changed), observe(base)))
    changed = clone_cache(base)  # rows past the offset: unused capacity
    touched = 0
    for _, leaf in iter_leaves(changed):
        if leaf_kind(leaf) == "kv" and leaf.keys.shape[-2] > leaf.offset + 1:
            keys = copy_array(leaf.keys)
            keys[..., leaf.offset + 1, :] = 7
            leaf.keys = keys
            touched += 1
    assert touched or name in ("hybrid-tq4", "uniform4", "nested")
    assert content(compare(observe(changed), observe(base))) == []


# ---- the real-weights probe, run on a tiny model -----------------------------------
PROBE_PATH = Path(__file__).resolve().parents[3] / "probe" / "a1_real.py"
_PROBE: Dict[str, Any] = {}


def _probe():
    if "module" not in _PROBE:
        if not PROBE_PATH.is_file():
            pytest.skip(f"the probe is not next to this checkout ({PROBE_PATH})")
        spec = importlib.util.spec_from_file_location("m87s2_a1_probe", PROBE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.H = sys.modules[__name__]  # this file IS the probe's harness
        _PROBE["module"] = module
    return _PROBE["module"]


PROBE_PROMPT = 300
PROBE_ARGS = [
    "--model", "tiny-qwen3_5", "--draft-model", "tiny-qwen3_5-mtp",
    "--kv-quant-scheme", "turboquant", "--kv-bits", "4",
    "--capacity", "1024", "--prompt-tokens", str(PROBE_PROMPT),
    "--max-tokens", "200", "--prefill-step-size", "64",
]  # fmt: skip


def _tiny_probe_load(args):
    """The probe's ``load`` for a tiny hybrid target: a real Qwen3.5 MTP drafter
    whose proposals follow the target's own greedy emission except at an
    irregular set of positions (so rounds accept all, some and none)."""
    model = layout_model(LAYOUTS["hybrid-fp16"])
    gen = dict(
        temperature=0.0,
        prefill_step_size=args.prefill_step_size,
        kv_prealloc_tokens=args.capacity,
        kv_quant_scheme=args.kv_quant_scheme,
        kv_bits=args.kv_bits,
        quantized_kv_start=args.quantized_kv_start,
    )
    prompt = prompt_ids(args.prompt_tokens)
    plain = run_and_capture(
        model, IdTokenizer(), prompt, max_tokens=args.max_tokens, legacy=False, **gen
    )
    # Greedy MTP emission can drift from plain greedy emission (batched verify vs
    # single steps, fp16 near-ties): the script follows the MTP run's own path.
    speculative = mtp_run(
        model,
        lambda: qwen_drafter(model.language_model, block=MTP_BLOCK),
        prompt,
        block_size=MTP_BLOCK,
        path=plain.tokens[plain.prompt_len :],
        max_tokens=args.max_tokens,
        legacy=False,
        **gen,
    )
    path = speculative.tokens[speculative.prompt_len :]

    def drafter():
        d = qwen_drafter(model.language_model, block=MTP_BLOCK)
        ScriptedDrafter(d, mixed_script(path, VOCAB))
        return d

    return model, IdTokenizer(), drafter


def _probe_prompt(tokenizer, length, seed):
    return prompt_ids(length, seed)


def _probe_report(tmp_path):
    if "report" not in _PROBE:
        probe = _probe()
        out = tmp_path / "result.json"
        code = probe.main(
            PROBE_ARGS + ["--out", str(out)],
            load=_tiny_probe_load,
            prompt_builder=_probe_prompt,
        )
        _PROBE.update(
            report=json.loads(out.read_text()), code=code, state=probe.LAST_STATE
        )
    return _PROBE["code"], _PROBE["report"]


def test_probe_main_on_a_tiny_model_writes_the_report_and_exits_0(tmp_path):
    code, report = _probe_report(tmp_path)
    verdict = report["verdict"]
    assert code == 0 and verdict["exit_code"] == 0, json.dumps(verdict, default=str)
    # The id bound is the embedding table's (the config says 248320 here).
    assert _PROBE["state"]["vocab"] == VOCAB
    assert verdict["a1_holds"] and verdict["controls_detected"]
    assert verdict["coverage_met"] and report["coverage"]["missing"] == []
    assert set(report["coverage"]["b_reached_by"]) >= {"prefill", "decode", "mtp"}
    assert set(report["coverage"]["rows_written_by"]) >= {"prefill", "decode", "mtp"}
    classes = report["per_layer_class"]
    assert {"ArraysCache", "TurboQuantKVCache"} <= set(classes), classes
    assert all(row["equal"] and row["differing"] == [] for row in classes.values())
    for name, run in report["runs"].items():
        assert run["generated_tokens"] >= 200, (name, run)
        assert run["prompt_tokens"] == PROBE_PROMPT
    mtp = report["runs"]["mtp"]
    assert mtp["mtp_rounds_partly_accepted"] and mtp["mtp_rounds_none_accepted"], mtp
    kinds = {c["kind"] for c in report["controls"]}
    assert kinds == {"keep-later-recurrent", "sensitivity"}
    assert all(c["detected"] for c in report["controls"])
    for pair in report["pairs"]:
        assert pair["holds"] and pair["continuation_equal"] is True, pair
        assert pair["max_logit_diff"] == 0.0


def test_probe_reports_a_cut_that_keeps_later_recurrent_state_and_exits_1(
    tmp_path, monkeypatch
):
    """The probe's verdict is not a constant: swap the cut for one that keeps the
    later recurrent state and the same collected runs must fail, naming the
    recurrent layers."""
    _probe_report(tmp_path)
    probe = _probe()
    real = cut
    monkeypatch.setitem(
        globals(),
        "cut",
        lambda cache, b, rewind, keep_later=False: real(
            cache, b, None, keep_later=True
        ),
    )
    report, code = probe.evaluate(_PROBE["state"])
    verdict = report["verdict"]
    assert code == 1 and not verdict["a1_holds"] and verdict["failing_pairs"]
    recurrent = report["per_layer_class"]["ArraysCache"]
    assert not recurrent["equal"] and recurrent["differing"], recurrent
    assert recurrent["max_abs_diff"] > 0
    failing = [p for p in report["pairs"] if not p["holds"]]
    assert len(failing) == len(report["pairs"])
    for pair in failing:
        # Right after the cut only recurrent leaves differ (KV leaves differ only
        # after the continuation, which reads the wrong recurrent state).
        assert pair["content_diffs"] and pair["continuation_diffs"], pair
        assert {d["path"] for d in pair["content_diffs"]} <= set(recurrent["differing"])


def test_probe_refuses_fewer_than_200_tokens_or_too_small_a_capacity():
    probe = _probe()
    base = ["--model", "m", "--draft-model", "d", "--out", "x.json"]
    with pytest.raises(SystemExit):
        probe.parse_args(base + ["--max-tokens", "199"])
    with pytest.raises(SystemExit):
        probe.parse_args(base + ["--capacity", "3000"])
    args = probe.parse_args(base)
    assert (args.prompt_tokens, args.max_tokens, args.capacity) == (3000, 200, 4096)
