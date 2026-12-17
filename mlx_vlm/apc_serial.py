"""Hot / warm / cold policy for the serial text APC path (fork, M87 stage 1).

The serial worker keeps up to ``max_hot`` writable slots ("hot": a
``PromptCacheState`` at the full preallocated floor with its own DeltaNet
snapshot ring) and a byte-bounded warm store of compact exact entries inside
the ``APCManager``: *parked* entries (a hot slot compacted at its retained
boundary; expanding one moves it out of the store) and *interior checkpoints*
(captured during prefill as before; expanding one copies it and leaves it
warm).  Every conversion runs layer by layer so the transient beyond the
committed state is one layer's source, destination staging and temporaries.

Everything here runs on the generation worker's GPU thread.  The module has no
upstream counterpart.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

import mlx.core as mx

from .models.cache import cache_nbytes

logger = logging.getLogger("mlx_vlm.apc")

# ---------------------------------------------------------------------------
# Constants and configuration
# ---------------------------------------------------------------------------

#: Reason codes for a chat leaving the hot or warm state other than by an
#: expansion or a compaction (scope 4).
REASON_CODES = ("evicted", "rewound", "conversion_failed", "abnormal_exit", "reset")

#: The capture schedule's effective budget before stage 1 (the default
#: ``APC_CHECKPOINT_ENTRIES`` of 2).  It no longer bounds residency.
SERIAL_CAPTURE_BUDGET = 2

#: The allocator-cache allowance in force during a serial request: MLX's
#: cache limit is lowered to it for the request (``begin_request``), so the
#: allocator cache may hold up to this many bytes at any point of any window.
#: Every admission charges it as resident (C462); it is not slack for a step's
#: workspace, which each admission charges separately (``SerialStepWorkspace``).
SERIAL_WORKING_SET_RESERVE_BYTES = 1 << 30

#: Warm-store drop classes (scope 5, C464), dropped in this order: interval
#: interior checkpoints (not at a request's prompt end), oldest first;
#: entries of the requesting chat the current request supersedes (other than
#: its restore source), oldest first; other chats by least-recent use (within
#: a chat: older prompt-end interiors, the parked entry, the latest prompt-end
#: interior); the requesting chat's remaining entries in the same within-chat
#: order.  See ``SerialSlotPool.eviction_order``.
WARM_CLASS_INTERVAL = 0
WARM_CLASS_SUPERSEDED = 1
WARM_CLASS_OTHER_CHAT = 2
WARM_CLASS_REQUESTING = 3
#: Within a chat (classes 2 and 3).
_WITHIN_OLDER_PROMPT_END = 0
_WITHIN_PARKED = 1
_WITHIN_LATEST_PROMPT_END = 2

DEFAULT_MAX_HOT = 2
MAX_HOT_ENV = "MLX_VLM_APC_MAX_HOT"
MEMORY_LIMIT_ENV = "MLX_VLM_APC_MEMORY_LIMIT_GB"

#: Capacity inputs the threshold replaces on the serial path: environment
#: name -> runtime-override key (``None`` when no override exists).
SERIAL_CAPACITY_INPUTS = {
    "APC_CHECKPOINT_ENTRIES": "checkpoint_entries",
    "APC_EXACT_CACHE_ENTRIES": None,
    "APC_MEMORY_MAX_GB": "memory_max_gb",
    "APC_MEMORY_RESERVE_GB": "memory_reserve_gb",
}
#: Runtime-override defaults: a value equal to the knob default is "unset".
_OVERRIDE_DEFAULTS = {
    "checkpoint_entries": 2,
    "memory_max_gb": None,
    "memory_reserve_gb": None,
}

#: Inputs that shape only the batched block pool; left alone on the serial
#: path.  ``APC_NUM_BLOCKS`` sizes the block pool, ``APC_MAX_POOL_TENSORS``
#: bounds pooled block tensors and ``APC_LAYER_MAJOR_MEMORY_MIN_TOKENS`` gates
#: the block-mode layer-major memory tier (``store_kv_blocks``).
APC_BATCHED_ONLY_INPUTS = (
    "APC_NUM_BLOCKS",
    "APC_MAX_POOL_TENSORS",
    "APC_LAYER_MAJOR_MEMORY_MIN_TOKENS",
    "apc_num_blocks",
)


class APCSerialConfigError(ValueError):
    """A serial APC input is malformed or not allowed beside the serial path."""

    def __init__(self, name: str, message: str):
        super().__init__(f"{name}: {message}")
        self.input_name = name


class APCSerialFeasibilityError(RuntimeError):
    """The configured threshold cannot hold weights, one floor and the reserve."""


class APCDiskRefused(RuntimeError):
    """APC's disk tier cannot describe the bytes this serving setup writes."""


def serial_path_requested(env: Optional[dict] = None) -> bool:
    env = os.environ if env is None else env
    return env.get("MLX_VLM_SERIAL_TEXT_APC") == "1"


def serial_policy_requested(env: Optional[dict] = None) -> bool:
    """APC enabled with the serial text path requested: the two knobs apply."""
    env = os.environ if env is None else env
    enabled = str(env.get("APC_ENABLED", "0")).lower() in ("1", "true", "yes")
    return enabled and serial_path_requested(env)


def parse_max_hot(raw: Any, name: str = "apc_max_hot") -> int:
    if isinstance(raw, bool):
        raise APCSerialConfigError(name, f"expected an integer >= 1, got {raw!r}")
    if isinstance(raw, int):
        value = raw
    else:
        text = str(raw).strip()
        try:
            value = int(text, 10)
        except ValueError:
            raise APCSerialConfigError(
                name, f"expected an integer >= 1, got {raw!r}"
            ) from None
    if value < 1:
        raise APCSerialConfigError(name, f"expected an integer >= 1, got {raw!r}")
    return value


def parse_memory_limit_gb(raw: Any, name: str = "apc_memory_limit_gb") -> float:
    if isinstance(raw, bool):
        raise APCSerialConfigError(name, f"expected a positive number, got {raw!r}")
    try:
        value = float(str(raw).strip()) if not isinstance(raw, float) else raw
    except ValueError:
        raise APCSerialConfigError(
            name, f"expected a positive number of GB, got {raw!r}"
        ) from None
    if not math.isfinite(value) or value <= 0:
        raise APCSerialConfigError(
            name, f"expected a positive number of GB, got {raw!r}"
        )
    return value


@dataclass(frozen=True)
class SerialInputs:
    """The two policy knobs as configured (``limit_gb`` None = device default)."""

    max_hot: int = DEFAULT_MAX_HOT
    limit_gb: Optional[float] = None


def read_serial_inputs(env: Optional[dict] = None) -> SerialInputs:
    """Validate the two knobs from the environment (CLI flags write it)."""
    env = os.environ if env is None else env
    raw_hot = env.get(MAX_HOT_ENV)
    raw_limit = env.get(MEMORY_LIMIT_ENV)
    max_hot = (
        DEFAULT_MAX_HOT
        if raw_hot is None
        else parse_max_hot(raw_hot, f"apc_max_hot ({MAX_HOT_ENV})")
    )
    limit = (
        None
        if raw_limit is None
        else parse_memory_limit_gb(
            raw_limit, f"apc_memory_limit_gb ({MEMORY_LIMIT_ENV})"
        )
    )
    return SerialInputs(max_hot=max_hot, limit_gb=limit)


def refuse_serial_capacity_inputs(
    overrides: Optional[dict] = None, env: Optional[dict] = None
) -> None:
    """Refuse every residency input the threshold replaces, from any source."""
    env = os.environ if env is None else env
    for env_name, key in SERIAL_CAPACITY_INPUTS.items():
        if env_name in env:
            raise APCSerialConfigError(
                env_name,
                "is a serial APC capacity input replaced by apc_max_hot and "
                "apc_memory_limit_gb; unset it while MLX_VLM_SERIAL_TEXT_APC=1",
            )
        if key is None or not overrides or key not in overrides:
            continue
        if overrides[key] != _OVERRIDE_DEFAULTS[key]:
            raise APCSerialConfigError(
                f"apc_{key}",
                "is a serial APC capacity input replaced by apc_max_hot and "
                "apc_memory_limit_gb; reset it while MLX_VLM_SERIAL_TEXT_APC=1",
            )


def refuse_disk_for_serial_path(env: Optional[dict] = None) -> None:
    """Scope 8: the serial path cannot use APC's disk tier, on any layout.

    Starting with disk enabled would silently serve every serial request as
    ``bypass`` (no retention, no threshold), so it refuses at startup.
    """
    if serial_path_requested(env):
        raise APCDiskRefused(
            "APC disk cache refused: MLX_VLM_SERIAL_TEXT_APC=1 requests the serial "
            "path, which cannot use the disk tier; set APC_DISK_ENABLED=0"
        )


def _active_tq4_setting(name: str, env: dict) -> Optional[str]:
    value = env.get(name)
    return None if value in (None, "", "off") else value


def refuse_disk_for_serving(
    kv_scheme: Optional[dict] = None, env: Optional[dict] = None
) -> None:
    """Scope 8: refuse the disk tier when its namespace cannot describe the bytes."""
    env = os.environ if env is None else env
    for name in ("MLX_VLM_TQ4_ATTENTION", "MLX_VLM_TQ4_EXACT_VERIFY_BELOW"):
        value = _active_tq4_setting(name, env)
        if value is not None:
            raise APCDiskRefused(
                f"APC disk cache refused: {name}={value} writes KV the disk "
                "namespace does not describe; set APC_DISK_ENABLED=0"
            )
    scheme = dict(kv_scheme or {})
    bits = scheme.get("kv_bits")
    if bits is None:
        return
    from .kv_quant import from_legacy

    try:
        policy = from_legacy(
            bits,
            scheme.get("kv_quant_scheme"),
            scheme.get("kv_group_size") or 64,
            scheme.get("kv_key_bits"),
            scheme.get("kv_value_bits"),
            scheme.get("kv_key_scheme"),
            scheme.get("kv_value_scheme"),
        )
    except (TypeError, ValueError):
        policy = None
    if policy is not None and (policy.key.is_turboquant or policy.value.is_turboquant):
        raise APCDiskRefused(
            "APC disk cache refused: the resolved KV scheme is turboquant; "
            "set APC_DISK_ENABLED=0"
        )


# ---------------------------------------------------------------------------
# Process high-water accumulator (scope 7)
# ---------------------------------------------------------------------------

_HIGHWATER_LOCK = threading.Lock()
_HIGHWATER = 0


def fold_peak_memory() -> int:
    """Fold the raw MLX peak into the process high-water and return it."""
    global _HIGHWATER
    with _HIGHWATER_LOCK:
        _HIGHWATER = max(_HIGHWATER, int(mx.get_peak_memory()))
        return _HIGHWATER


def process_peak_memory() -> int:
    """Bytes: the process high-water since load, monotone across window resets."""
    return fold_peak_memory()


def process_peak_memory_gb() -> float:
    return process_peak_memory() / 1e9


def reset_window_peak() -> int:
    """Fold, then reset the raw MLX peak; return the raw peak read before it."""
    global _HIGHWATER
    with _HIGHWATER_LOCK:
        raw = int(mx.get_peak_memory())
        _HIGHWATER = max(_HIGHWATER, raw)
        mx.reset_peak_memory()
        return raw


_FENCE_FAILURES = 0


def fence_failures() -> int:
    """Process count of stream fences that raised (scope 7: never swallowed)."""
    return _FENCE_FAILURES


def sync_streams() -> bool:
    """Synchronise every stream the serial path uses (default + generation).

    Returns False when a fence raised.  A failed fence is logged, counted
    (``fence_failures``) and reported by the window whose edge it was; it is
    never swallowed silently.
    """
    global _FENCE_FAILURES
    failed = []
    try:
        mx.synchronize()
    except (RuntimeError, TypeError, ValueError) as error:
        failed.append(("default", error))
    try:
        from ._generation_stream import _get_generation_stream

        mx.synchronize(_get_generation_stream())
    except (RuntimeError, TypeError, ValueError) as error:
        failed.append(("generation", error))
    if not failed:
        return True
    with _HIGHWATER_LOCK:
        _FENCE_FAILURES += 1
    for stream, error in failed:
        logger.warning("Serial APC: the %s stream fence failed: %s", stream, error)
    return False


def cache_limit_in_force() -> int:
    """The MLX allocator-cache limit now in force (read without changing it)."""
    previous = mx.set_cache_limit(0)
    mx.set_cache_limit(previous)
    return int(previous)


# ---------------------------------------------------------------------------
# Memory windows (scope 7)
# ---------------------------------------------------------------------------

WINDOW_KINDS = ("admission", "compact", "restore", "prefill", "decode", "retire")
WINDOW_OUTCOMES = ("done", "cancelled", "failed", "refused")

#: The windows' wall clock (seconds, monotonic).  Read at each edge after its
#: stream fence; a test may replace it with a scripted clock.
window_clock: Callable[[], float] = time.monotonic


@dataclass
class MemoryWindow:
    """One attempt record.

    ``resident_bound`` is an upper bound of total resident bytes (MLX active +
    allocator cache) over the whole window, for the threshold gate:

        max(start_active + start_cache, end_active + end_cache,
            peak + max(start_cache, end_cache, cache_limit))

    Total resident only grows when the allocator takes fresh memory; at such
    an allocation the active bytes are at most the window's ``peak`` (the
    reset counter raised to the absolute active bytes), and the allocator
    cache is at most the cache limit in force (``cache_limit``: MLX trims its
    cache back to that limit after every allocation; the serial pool keeps
    the limit at its working-set reserve for the request) or what the cache
    already held at an edge.  Between fresh allocations the total does not
    grow (a free moves bytes from active to cache, a reuse the other way).
    One MLX detail is outside this bound: a single free while the cache is
    below its limit is recycled whole, so until the next allocation trims it
    the cache can exceed the limit by that one buffer.

    A window with a failed stream fence at either edge is not valid evidence:
    it carries no ``resident_bound`` (None) and its outcome is ``failed``
    (reason ``fence_failed``) unless an earlier outcome already stands.

    ``elapsed_s`` is the window's wall time in seconds (``window_clock``, a
    monotonic clock) from its opening edge to its closing edge, each read
    after that edge's stream fence: the work the window holds, a conversion's
    closing fence included.  Contiguous windows share an edge, so their
    times add up to the request's span without overlap.
    """

    kind: str
    start_active: int
    start_cache: int
    end_active: Optional[int] = None
    end_cache: Optional[int] = None
    peak: Optional[int] = None
    largest_released: int = 0
    largest_allocated: int = 0
    outcome: str = "done"
    reason: Optional[str] = None
    cache_limit: int = 0
    resident_bound: Optional[int] = None
    fence_failed: bool = False
    started_s: Optional[float] = None
    elapsed_s: Optional[float] = None
    #: The window's 0-based position within its request (C465).
    ordinal: int = 0

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "start_active": int(self.start_active),
            "start_cache": int(self.start_cache),
            "end_active": None if self.end_active is None else int(self.end_active),
            "end_cache": None if self.end_cache is None else int(self.end_cache),
            "peak": None if self.peak is None else int(self.peak),
            "largest_released": int(self.largest_released),
            "largest_allocated": int(self.largest_allocated),
            "outcome": self.outcome,
            "reason": self.reason,
            "cache_limit": int(self.cache_limit),
            "resident_bound": (
                None if self.resident_bound is None else int(self.resident_bound)
            ),
            "fence_failed": bool(self.fence_failed),
            "elapsed_s": None if self.elapsed_s is None else float(self.elapsed_s),
            "ordinal": int(self.ordinal),
        }


class MemoryWindows:
    """Contiguous per-request windows; each edge is synchronised and resets the peak."""

    def __init__(self, request_id: Any = None):
        self.request_id = request_id
        self.windows: List[MemoryWindow] = []
        self.losses: List[dict] = []
        self._open: Optional[MemoryWindow] = None

    @staticmethod
    def _edge():
        fenced = sync_streams()
        now = float(window_clock())  # after the fence: the edge's work is done
        active = int(mx.get_active_memory())
        cached = int(mx.get_cache_memory())
        raw = reset_window_peak()
        return active, cached, raw, fenced, cache_limit_in_force(), now

    @property
    def current_kind(self) -> Optional[str]:
        return None if self._open is None else self._open.kind

    def _close_open(self, edge) -> None:
        window = self._open
        if window is None:
            return
        active, cached, raw, fenced, limit, now = edge
        window.end_active, window.end_cache = active, cached
        if window.started_s is not None:
            window.elapsed_s = max(0.0, now - window.started_s)
        # A reset sets the raw peak to zero; the allocator raises it to the
        # absolute active bytes on allocation, so the window peak is bounded
        # below by both edges.
        window.peak = max(raw, window.start_active, active)
        window.fence_failed = window.fence_failed or not fenced
        window.cache_limit = max(window.cache_limit, int(limit))
        if window.fence_failed:
            # Unfenced edge samples bound nothing.
            window.resident_bound = None
            if window.outcome == "done":
                window.outcome, window.reason = "failed", "fence_failed"
        else:
            window.resident_bound = max(
                window.start_active + window.start_cache,
                active + cached,
                window.peak + max(window.start_cache, cached, window.cache_limit),
            )
        self.windows.append(window)
        self._open = None

    def begin(self, kind: str) -> None:
        if kind not in WINDOW_KINDS:
            raise ValueError(f"unknown memory window kind {kind!r}")
        edge = self._edge()
        self._close_open(edge)
        self._open = MemoryWindow(
            kind,
            edge[0],
            edge[1],
            cache_limit=int(edge[4]),
            fence_failed=not edge[3],
            started_s=edge[5],
            ordinal=len(self.windows),
        )

    def mark(self, outcome: str, reason: Optional[str] = None) -> None:
        if outcome not in WINDOW_OUTCOMES:
            raise ValueError(f"unknown window outcome {outcome!r}")
        if self._open is not None:
            self._open.outcome = outcome
            self._open.reason = reason

    def finish(self, outcome: str = "done", reason: Optional[str] = None) -> None:
        """Mark the open window with the request's actual outcome, then close it."""
        if self._open is not None and self._open.outcome == "done":
            self.mark(outcome, reason)
        self.close()

    def note_layer(self, released: int, allocated: int) -> None:
        if self._open is not None:
            self._open.largest_released = max(
                self._open.largest_released, int(released)
            )
            self._open.largest_allocated = max(
                self._open.largest_allocated, int(allocated)
            )

    def close(self) -> None:
        if self._open is not None:
            self._close_open(self._edge())

    def record_loss(self, boundary: int, reason: str) -> None:
        if reason not in REASON_CODES:
            raise ValueError(f"unknown loss reason {reason!r}")
        self.losses.append({"chat_boundary": int(boundary), "reason": reason})


# ---------------------------------------------------------------------------
# Layer-by-layer conversions (scope 3)
# ---------------------------------------------------------------------------


class ConversionError(RuntimeError):
    """A layer could not be converted (unclonable layout)."""


#: Test hook: ``hook(kind, layer_index)`` runs before each layer's conversion
#: and may raise to inject a part-way failure.
conversion_fault_hook: Optional[Callable[[str, int], None]] = None


def convert_layers(
    layers: List[Any],
    clone_layer: Callable[[Any, List[mx.array]], Any],
    *,
    release: bool,
    kind: str = "restore",
    windows: Optional[MemoryWindows] = None,
    on_layer: Optional[Callable[[int], None]] = None,
    nbytes: Callable[[Any], int] = cache_nbytes,
    sync: Optional[Callable[[], Optional[bool]]] = None,
) -> List[Any]:
    """Convert ``layers`` one at a time into a new list.

    Each layer is cloned, evaluated and synchronised before the next one
    starts.  With ``release`` the caller hands over sole ownership of
    ``layers``: slot ``i`` is cleared right after layer ``i`` commits, so the
    old backing becomes unreferenced before layer ``i + 1`` allocates.  At
    every handoff the allocator cache is cleared, so neither a released source
    layer nor the layer's staging temporaries stay resident in the allocator
    cache: the admission's one-layer overlap is a resident overlap, not only an
    active one.  On a raise the partial result is dropped; with ``release`` the
    remaining source layers are dropped too (the caller records the loss).
    A layer whose stream fence failed (``sync`` returns False) is not a
    committed handoff: the conversion raises ``ConversionError``.
    """
    if sync is None:
        sync = sync_streams
    out: List[Any] = []
    try:
        for i in range(len(layers)):
            hook = conversion_fault_hook
            if hook is not None:
                hook(kind, i)
            source = layers[i]
            released = nbytes(source) if release else 0
            targets: List[mx.array] = []
            converted = clone_layer(source, targets)
            if converted is None:
                raise ConversionError(f"layer {i} ({type(source).__name__}) unclonable")
            if targets:
                mx.eval(targets)
            if sync() is False:
                raise ConversionError(f"layer {i}: the stream fence failed")
            del targets
            out.append(converted)
            if release:
                layers[i] = None
            del source
            if windows is not None:
                windows.note_layer(released, nbytes(converted))
            del converted
            # Reclaim at the handoff, before the next layer allocates.
            mx.clear_cache()
            if on_layer is not None:
                on_layer(i)
    except BaseException:
        out.clear()
        if release:
            layers.clear()
        raise
    return out


def _clone_layer(capacity: Optional[int], compact: bool):
    from .apc import _clone_cache_entry_for_apc

    def clone(layer, targets):
        return _clone_cache_entry_for_apc(
            layer,
            min_capacity_tokens=capacity,
            eval_targets=targets,
            compact=compact,
        )

    return clone


def expand_layers(
    layers: List[Any],
    capacity: int,
    *,
    move: bool,
    windows: Optional[MemoryWindows] = None,
    on_layer=None,
) -> List[Any]:
    """Build a slot floor from a compact entry, equal to
    ``_clone_prompt_cache_for_apc(layers, min_capacity_tokens=capacity)``."""
    return convert_layers(
        layers,
        _clone_layer(capacity, False),
        release=move,
        kind="restore",
        windows=windows,
        on_layer=on_layer,
    )


def compact_layers(
    layers: List[Any],
    *,
    release: bool,
    windows: Optional[MemoryWindows] = None,
    on_layer=None,
) -> List[Any]:
    """Compact a slot at its boundary, equal to
    ``_clone_prompt_cache_for_apc(layers, compact=True)``."""
    return convert_layers(
        layers,
        _clone_layer(None, True),
        release=release,
        kind="compact",
        windows=windows,
        on_layer=on_layer,
    )


def measure_conversion(kind: str, layers: List[Any], **options):
    """Run one conversion inside its own window and return ``(result, record)``.

    ``kind`` is ``"restore"`` (``capacity=`` and ``move=`` options) or
    ``"compact"`` (``release=``).  Provided for the in-process transient
    instrument; the record has the same fields as the served windows.
    """
    windows = MemoryWindows("measure")
    windows.begin(kind)
    if kind == "restore":
        result = expand_layers(
            layers, options["capacity"], move=options.get("move", True), windows=windows
        )
    elif kind == "compact":
        result = compact_layers(
            layers, release=options.get("release", True), windows=windows
        )
    else:
        raise ValueError(kind)
    windows.close()
    return result, windows.windows[-1].as_dict()


# ---------------------------------------------------------------------------
# Floor estimate used by the after-load feasibility check
# ---------------------------------------------------------------------------


def floor_bytes_from_cache(prompt_cache: Any, token_count: int, capacity: int) -> int:
    """One slot's floor at ``capacity`` tokens, sized from a measured cache.

    Uses the resolved layout's own memory profiles (the ones every serial
    admission charges with): packed codec bytes per token and fixed codec
    state, recurrent (``ArraysCache``) state, ``CacheList`` nesting, and the
    allocation step rounding.  Raises when any component cannot be measured.
    """
    from .apc_adapters import cache_memory_components

    components = cache_memory_components(prompt_cache, token_count)
    if not components or not all(c.source_bytes for c in components):
        raise APCSerialFeasibilityError(
            "could not measure the serial cache layout to size one floor"
        )
    total = 0
    for component in components:
        if component.window_size is not None:
            total += max(component.source_bytes, component.footprint(capacity, 1))
        else:
            total += max(component.source_bytes, component.footprint(capacity))
    if total <= 0:
        raise APCSerialFeasibilityError("one serial floor sized to zero bytes")
    return int(total)


def measure_floor_bytes(model: Any, capacity: int, **cache_options) -> int:
    """Size one actual floor by running one token through the served layout.

    ``cache_options`` are the worker's KV settings (``kv_bits``,
    ``kv_quant_scheme``, ``kv_group_size``, ``quantized_kv_start``, the split
    key / value settings).  The probe cache grows by one allocation step only;
    the floor at ``capacity`` is then sized from its measured profile
    (``floor_bytes_from_cache``), so no full floor is allocated.  Never 0: a
    layout that cannot be sized raises ``APCSerialFeasibilityError``.
    """
    from .generate.ar import generate_step
    from .models import cache as lm

    if not capacity or int(capacity) <= 0:
        raise APCSerialFeasibilityError(
            "no serial capacity is configured to size one floor"
        )
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        raise APCSerialFeasibilityError("the model has no language model to size")
    options = {k: v for k, v in cache_options.items() if v is not None}
    prompt_cache = lm.make_prompt_cache(language_model)
    try:
        for _ in generate_step(
            mx.array([[0]], dtype=mx.int32),
            model,
            None,
            None,
            prompt_cache=prompt_cache,
            max_tokens=0,
            temperature=0.0,
            prefill_step_size=None,
            **options,
        ):
            pass
        mx.eval([entry.state for entry in prompt_cache])
        offset = max(1, serial_probe_offset(prompt_cache))
        return floor_bytes_from_cache(prompt_cache, offset, int(capacity))
    except APCSerialFeasibilityError:
        raise
    except Exception as error:
        raise APCSerialFeasibilityError(
            f"could not size one serial floor from the served layout: {error}"
        ) from error
    finally:
        del prompt_cache
        mx.clear_cache()


def serial_probe_offset(prompt_cache: Any) -> int:
    from . import apc as _apc

    return int(_apc.serial_cache_boundary(prompt_cache) or 0)


# ---------------------------------------------------------------------------
# Step workspace (scope 5, C462)
# ---------------------------------------------------------------------------

#: TQ4 p2s scratch rows round up to this (``tq4_fast.SCRATCH_PAD``).
_TQ4_SCRATCH_PAD = 128
#: TQ4 single-pass decode slices the packed state up to this many tokens
#: (``tq4_fast.SINGLE_PASS_MAX``); longer contexts read it in place (D2).
_SINGLE_PASS_MAX = 2048
#: Upper bound of a two-pass decode / verify kernel's blocks per query head
#: (``tq4_fast.production_num_blocks``: 512, doubled for even GQA repeats).
_MAX_PASS1_BLOCKS = 1024
#: Verify blocks of 2..5 rows take the TQ4 fast kernels (``tq4_fast.MAX_VERIFY``);
#: the matrix-unit kernel's partials are per 512 keys (``VERIFY_BLOCK_TOKENS``).
_MAX_VERIFY_ROWS = 5
_VERIFY_BLOCK_TOKENS = 512
#: ``attention_policy.FusedV1Policy.score_bytes_threshold``: under ``fused_v1``
#: a native attention call materialising a larger score matrix is forced fused.
_FUSED_V1_SCORE_BYTES = 1 << 28


def _config_int(config: Any, *names: str) -> int:
    for name in names:
        value = getattr(config, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return 0


@dataclass(frozen=True)
class SerialStepWorkspace:
    """An upper bound of one serial step's transient workspace (scope 5, C462).

    Derived from the model config and the step only (rows, context length,
    the resolved KV layout and attention kernels), never from a measurement
    of the request it admits.  The KV the step appends and any floor growth
    are charged by the memory plan (``PrefillMemoryPlan.serial_bytes``); this
    bound covers everything else one step holds while it runs, with every
    activation counted as fp32 (the served activations are fp16 / bf16):

    * ``token``: per row, the chunk's logits (``vocab``; twice for a decode /
      verify step: target and drafter heads), every layer's residual output
      held until its consumer ran (``(8 + layers) * hidden``), the MLP's
      gate / up / product (``3 * intermediate``) and the widest attention or
      gated-delta input projection (``projection``).
    * ``attention``: one attention layer in flight (layer i+1's attention
      consumes layer i's output, so their workspaces never overlap), the
      largest of the layer kinds the layout holds.  Packed TQ4 under the m72
      mode (``tq4_attention``): a prefill chunk — p2s's two capacity-sized
      fp16 scratch arrays (``2 * kv_heads * round_up(capacity, 128) *
      head_dim * 2``) plus the fp32 output, or for a 2..5-row chunk past 2048
      keys the matrix-unit kernel's partials (``query_heads * rows *
      ceil(context / 512) * (head_dim + 2) * 4``); one row — the single-pass
      slice (``min(context, 2048)`` rows of fp16 K and V) plus the two-pass
      partials (``query_heads * 1024 * (head_dim + 2) * 4``); a verify block
      — the largest of the matrix-unit, D2 multi-query (``query_heads * rows
      * 1024 * (head_dim + 2) * 4``) and per-query single-pass routes (never
      p2s).  Packed TQ4 without the m72 mode: one layer's K and V
      dequantised to fp32 at the context plus their fp16 casts.  Native
      layers: the output and two-pass partials, plus scores and
      probabilities (``rows * query_heads * context * 4`` each) capped at the
      ``fused_v1`` threshold when that policy forces larger ones fused.
    * ``recurrent``: one gated-delta layer's state twice (old and new).
    * ``retained`` (a verify block of ``verify_rows > 1`` only): the
      speculative cache transaction (``start_speculative_cache`` ->
      ``ArraysCache.start_speculation``) holds, in EVERY gated-delta layer at
      once until the block commits, the replaced initial state (the fp32
      delta state and the conv window) plus ``verify_rows - 1`` fp32
      intermediate delta states (``update_recurrent``'s ``state_steps``) and
      the conv input window the records view (``verify_rows + conv - 1``
      rows).  The gated-delta layers are counted from the config's layer
      pattern (``layer_types`` / ``full_attention_interval``), never from
      ``num_hidden_layers``.

    Interior-checkpoint captures made inside a prefill are charged by the
    pool on top of this (``SerialSlotPool.capture_charge``).
    """

    vocab: int
    hidden: int
    layers: int
    intermediate: int
    projection: int
    query_heads: int
    kv_heads: int
    head_dim: int
    capacity: int
    prefill_step: int
    packed: bool = False
    packed_kernel: bool = False
    native_score_cap: Optional[int] = None
    recurrent_state_bytes: int = 0
    recurrent_layers: int = 0
    delta_state_bytes: int = 0
    conv_state_bytes: int = 0
    conv_row_bytes: int = 0
    conv_kernel: int = 0

    def retained_bytes(self, verify_rows: int) -> int:
        """What a verify block of ``verify_rows`` tokens keeps in every
        gated-delta layer until it commits (0 for a single row)."""
        rows = int(verify_rows)
        if rows <= 1 or not self.recurrent_layers:
            return 0
        window = (rows + max(0, self.conv_kernel - 1)) * self.conv_row_bytes
        per_layer = rows * self.delta_state_bytes + self.conv_state_bytes + window
        return int(self.recurrent_layers * per_layer)

    def token_bytes(self, rows: int, *, verify: bool = False) -> int:
        logits = self.vocab * (2 if verify else 1)
        width = (
            logits
            + (8 + self.layers) * self.hidden
            + 3 * self.intermediate
            + self.projection
        )
        return 4 * rows * width

    def attention_bytes(self, rows: int, context: int, *, verify: bool = False) -> int:
        heads, kv, dim = self.query_heads, self.kv_heads, self.head_dim
        partials = heads * _MAX_PASS1_BLOCKS * (dim + 2) * 4
        output = 2 * rows * heads * dim * 4
        scores = rows * heads * max(context, rows) * 4
        if self.native_score_cap is not None:
            scores = min(scores, int(self.native_score_cap))
        native = output + partials + 2 * scores
        if not self.packed:
            return native
        single = 2 * kv * min(context, _SINGLE_PASS_MAX) * dim * 2 + partials
        block = min(rows, _MAX_VERIFY_ROWS)
        matrix = heads * block * (-(-context // _VERIFY_BLOCK_TOKENS)) * (dim + 2) * 4
        if not self.packed_kernel:
            # Dequantised fallback: fp32 K and V at the context, fp16 casts.
            packed = 2 * kv * max(context, rows) * dim * (4 + 2) + output + 2 * scores
        elif rows == 1:
            packed = single  # single-pass slice or D2 in place
        elif verify:
            # A verify block: the matrix-unit kernel, D2 multi-query (exact)
            # or the per-query loop of singletons; never the p2s scratch.
            exact = heads * block * _MAX_PASS1_BLOCKS * (dim + 2) * 4
            packed = max(single, matrix, exact) + output
        elif rows <= _MAX_VERIFY_ROWS and context > _SINGLE_PASS_MAX:
            packed = matrix + output  # a short prefill chunk (matrix unit)
        else:
            scratch = -(-max(self.capacity, context) // _TQ4_SCRATCH_PAD)
            packed = 2 * kv * scratch * _TQ4_SCRATCH_PAD * dim * 2 + output
        return max(native, packed)

    def step_bytes(
        self,
        rows: int,
        context: int,
        *,
        verify: bool = False,
        verify_rows: Optional[int] = None,
    ) -> int:
        """One step of ``rows`` query tokens attending to ``context`` keys
        (``verify``: a decode / verify step, else a prefill chunk).

        ``verify_rows`` is the verify block's token count when it differs from
        the rows staged (an MTP block stages a wider KV buffer than it
        verifies); unset, a verify step's block is ``rows``.
        """
        rows = max(1, int(rows))
        context = max(rows, int(context))
        retained = 0
        if verify:
            retained = self.retained_bytes(rows if verify_rows is None else verify_rows)
        return int(
            self.token_bytes(rows, verify=verify)
            + self.attention_bytes(rows, context, verify=verify)
            + 2 * self.recurrent_state_bytes
            + retained
        )

    def prefill_bytes(
        self, suffix: int, context: int, chunk: Optional[int] = None
    ) -> int:
        """The largest chunk of a ``suffix``-token prefill ending at ``context``.

        Every chunk's workspace is bounded by the full chunk at the request's
        end context (each term grows with rows and context).
        """
        step = int(chunk or self.prefill_step or suffix)
        return self.step_bytes(min(max(1, int(suffix)), max(1, step)), context)

    def load_bytes(self) -> int:
        """One prefill chunk at the full capacity (the after-load check)."""
        return self.prefill_bytes(self.capacity, self.capacity)


#: The text dimensions the step workspace bound cannot be derived without.
WORKSPACE_TEXT_DIMENSIONS = ("hidden_size", "num_hidden_layers", "num_attention_heads")


def _text_config(model: Any) -> tuple:
    config = getattr(model, "config", None)
    return config, getattr(config, "text_config", None) or config


#: Named when a gated-delta model's layer pattern cannot be derived.
LAYER_PATTERN_DIMENSION = "layer_types / full_attention_interval"
#: Layer-type names of recurrent (gated-delta / state-space) layers.
_RECURRENT_LAYER_MARKERS = ("linear", "delta", "mamba", "recurrent", "ssm")


def _has_gated_delta(text: Any) -> bool:
    return bool(
        _config_int(text, "linear_num_value_heads")
        and _config_int(text, "linear_key_head_dim")
        and _config_int(text, "linear_value_head_dim")
    )


def recurrent_layer_count(text: Any) -> Optional[int]:
    """The gated-delta layers of ``text``'s layer pattern (0 when it holds no
    gated-delta dimensions; None when it does and the pattern is unknown).

    ``layer_types`` names each layer; otherwise every
    ``full_attention_interval``-th layer is full attention and the rest are
    recurrent (``qwen3_5``'s ``is_linear``).  ``num_hidden_layers`` alone
    never decides it.
    """
    if not _has_gated_delta(text):
        return 0
    layers = _config_int(text, "num_hidden_layers")
    types = getattr(text, "layer_types", None)
    if isinstance(types, (list, tuple)) and types:
        return sum(
            1
            for kind in types
            if any(mark in str(kind).lower() for mark in _RECURRENT_LAYER_MARKERS)
        )
    interval = _config_int(text, "full_attention_interval")
    if interval and layers:
        return layers - layers // interval
    return None


def missing_text_dimensions(model: Any) -> List[str]:
    """The ``WORKSPACE_TEXT_DIMENSIONS`` the model's text config lacks, and its
    layer pattern when it has gated-delta layers it cannot place."""
    _, text = _text_config(model)
    missing = [
        name for name in WORKSPACE_TEXT_DIMENSIONS if not _config_int(text, name)
    ]
    if not missing and recurrent_layer_count(text) is None:
        missing.append(LAYER_PATTERN_DIMENSION)
    return missing


def serial_step_workspace(
    model: Any,
    capacity: int,
    prefill_step: int,
    *,
    kv_bits: Any = None,
    kv_key_bits: Any = None,
    kv_value_bits: Any = None,
    kv_quant_scheme: Any = None,
    tq4_mode: Any = None,
    attention_policy: Any = None,
) -> Optional[SerialStepWorkspace]:
    """The step workspace bound of the served model, or None when its config
    lacks a ``WORKSPACE_TEXT_DIMENSIONS`` entry (the served path refuses that
    at load; a pool built directly with ``workspace=None`` charges none)."""
    config, text = _text_config(model)
    if missing_text_dimensions(model):
        return None
    hidden = _config_int(text, "hidden_size")
    layers = _config_int(text, "num_hidden_layers")
    heads = _config_int(text, "num_attention_heads")
    vocab = _config_int(text, "vocab_size") or _config_int(config, "vocab_size")
    intermediate = _config_int(text, "intermediate_size")
    routed = _config_int(text, "moe_intermediate_size")
    routed *= _config_int(text, "num_experts_per_tok")
    shared = _config_int(text, "shared_expert_intermediate_size")
    intermediate = max(intermediate, routed + shared) or 8 * hidden
    kv_heads = max(
        _config_int(text, "num_key_value_heads") or heads,
        _config_int(text, "num_global_key_value_heads"),
    )
    head_dim = max(
        _config_int(text, "head_dim") or -(-hidden // heads),
        _config_int(text, "global_head_dim"),
    )
    lk_heads = _config_int(text, "linear_num_key_heads")
    lv_heads = _config_int(text, "linear_num_value_heads")
    lk_dim = _config_int(text, "linear_key_head_dim")
    lv_dim = _config_int(text, "linear_value_head_dim")
    conv = _config_int(text, "linear_conv_kernel_dim")
    projection = max(
        (2 * heads + 2 * kv_heads) * head_dim,
        2 * lk_heads * lk_dim + 2 * lv_heads * lv_dim + 2 * lv_heads,
    )
    recurrent = delta = conv_state = conv_row = 0
    if lv_heads and lk_dim and lv_dim:
        # The fp32 delta state plus the conv window over the q / k / v inputs.
        conv_width = 2 * lk_heads * lk_dim + lv_heads * lv_dim
        delta = lv_heads * lk_dim * lv_dim * 4
        conv_row = conv_width * 4
        conv_state = max(0, conv - 1) * conv_row
        recurrent = delta + conv_state
    recurrent_layers = recurrent_layer_count(text) or 0
    bits = kv_bits or kv_key_bits or kv_value_bits
    packed = bool(bits) and str(kv_quant_scheme or "").lower() == "turboquant"
    policy = getattr(attention_policy, "name", attention_policy)
    return SerialStepWorkspace(
        vocab=vocab or (1 << 18),
        hidden=hidden,
        layers=layers,
        intermediate=intermediate,
        projection=projection,
        query_heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        capacity=int(capacity),
        prefill_step=int(prefill_step or 0),
        packed=packed,
        packed_kernel=packed and tq4_mode is not None,
        native_score_cap=_FUSED_V1_SCORE_BYTES if policy == "fused_v1" else None,
        recurrent_state_bytes=recurrent,
        recurrent_layers=recurrent_layers,
        delta_state_bytes=delta,
        conv_state_bytes=conv_state,
        conv_row_bytes=conv_row,
        conv_kernel=conv,
    )


#: ``models.cache.KVCache.step``: a plain KV cache grows in 256-row steps.
_KV_CACHE_STEP = 256


@dataclass(frozen=True)
class SerialDrafterCache:
    """An upper bound of an MTP drafter's own cache on one serial request.

    The drafter is not part of the slot: ``_mtp_rounds`` calls
    ``draft_model.reset`` per request, which builds a fresh plain ``KVCache``
    per drafter layer (``Qwen3_5MTPDraftModel.make_cache``), outside the
    target's ``prompt_cache``, the measured floor and the memory plan.  It
    holds the last prompt step (``prefill_from_target_hidden`` over the
    hidden states the target's final prompt step returned, at most one
    prefill chunk) and then verified tokens only, so on a request it never
    holds more than its reach: ``min(capacity, min(offset, prefill_step) +
    budget + block)`` tokens, ``budget`` being the request's resolved
    generation budget and ``block`` one verify block's drafts (without a
    known budget: the capacity).  Charged at decode admission:

    * ``growth``: the reach plus one 256-row step (a ``KVCache`` grows by
      appending whole 256-row steps), K and V at the drafter's activation
      dtype in every drafter layer (resident once allocated).
    * ``staging``: a plain ``KVCache`` grows by ``concatenate``, so at its
      largest growth the old buffer and the new step coexist with the grown
      one: one more copy of the grown size.
    * ``prefill``: the drafter's forward over the last prompt step (its
      activations, the attention over its own short cache, and one row of
      logits).  The drafter's per-round forwards (one token, or the accepted
      tokens) are smaller than the target verify step charged with them.
    """

    layers: int
    kv_heads: int
    head_dim: int
    hidden: int
    intermediate: int
    query_heads: int
    vocab: int
    prefill_step: int
    dtype_bytes: int = 4

    @property
    def token_bytes(self) -> int:
        return self.layers * 2 * self.kv_heads * self.head_dim * self.dtype_bytes

    def prompt_tokens(self, offset: int) -> int:
        """The last prompt step the drafter's cache starts from."""
        offset = max(1, int(offset))
        return min(offset, self.prefill_step or offset)

    def tokens(
        self, offset: int, capacity: int, block: int, budget: Optional[int] = None
    ) -> int:
        """The drafter cache's reach on the request (see the class docstring)."""
        offset, capacity = max(0, int(offset)), max(0, int(capacity))
        if budget is None:
            return capacity  # no resolved budget: the whole capacity, never a guess
        reach = self.prompt_tokens(offset) + max(0, int(budget)) + max(1, int(block))
        return min(capacity, reach)

    def growth_bytes(self, tokens: int) -> int:
        return self.token_bytes * (max(0, int(tokens)) + _KV_CACHE_STEP)

    def staging_bytes(self, tokens: int) -> int:
        return self.growth_bytes(tokens)

    def prefill_bytes(self, rows: int) -> int:
        rows = max(1, int(rows))
        width = (
            (11 + self.layers) * self.hidden
            + 3 * self.intermediate
            + (2 * self.query_heads + 2 * self.kv_heads) * self.head_dim
        )
        scores = 2 * rows * self.query_heads * rows * 4
        return 4 * rows * width + scores + 2 * 4 * self.vocab

    def request_bytes(
        self, offset: int, capacity: int, block: int, budget: Optional[int] = None
    ) -> int:
        """Everything the drafter adds to a serial request's decode charge."""
        tokens = self.tokens(offset, capacity, block, budget)
        return int(
            self.growth_bytes(tokens)
            + self.staging_bytes(tokens)
            + self.prefill_bytes(self.prompt_tokens(offset))
        )


def _drafter_dtype_bytes(draft_model: Any) -> int:
    """The drafter's activation width: its final norm's weight dtype (never
    quantised); 4 (fp32) when it cannot be read."""
    weight = getattr(getattr(draft_model, "norm", None), "weight", None)
    size = getattr(getattr(weight, "dtype", None), "size", None)
    return int(size) if isinstance(size, int) and size > 0 else 4


def serial_drafter_cache(
    draft_model: Any, draft_kind: Any, prefill_step: int
) -> Optional[SerialDrafterCache]:
    """The MTP drafter's cache bound, or None (no MTP drafter, or one whose
    dimensions cannot be derived: see ``missing_drafter_dimensions``)."""
    if draft_model is None or draft_kind != "mtp":
        return None
    if missing_drafter_dimensions(draft_model, draft_kind):
        return None
    _, text = _text_config(draft_model)
    heads = _config_int(text, "num_attention_heads")
    hidden = _config_int(text, "hidden_size")
    layers = getattr(draft_model, "layers", None)
    count = len(layers) if isinstance(layers, (list, tuple)) else 0
    count = count or _config_int(text, "mtp_num_hidden_layers") or 1
    return SerialDrafterCache(
        layers=count,
        kv_heads=_config_int(text, "num_key_value_heads") or heads,
        head_dim=_config_int(text, "head_dim") or -(-hidden // heads),
        hidden=hidden,
        intermediate=_config_int(text, "intermediate_size") or 8 * hidden,
        query_heads=heads,
        vocab=_config_int(text, "vocab_size") or (1 << 18),
        prefill_step=int(prefill_step or 0),
        dtype_bytes=_drafter_dtype_bytes(draft_model),
    )


def missing_drafter_dimensions(draft_model: Any, draft_kind: Any) -> List[str]:
    """The text dimensions an MTP drafter's config lacks (none otherwise)."""
    if draft_model is None or draft_kind != "mtp":
        return []
    _, text = _text_config(draft_model)
    names = ("hidden_size", "num_attention_heads")
    return [name for name in names if not _config_int(text, name)]


# ---------------------------------------------------------------------------
# The hot set
# ---------------------------------------------------------------------------


@dataclass
class HotSlot:
    state: Any
    last_used: int = 0
    sid: int = 0
    chat: int = 0  # the slot's lineage (C464; 0: not yet assigned)

    @property
    def boundary(self) -> int:
        return len(self.state.token_ids or ())


@dataclass
class SerialLease:
    slot: Optional[HotSlot] = None
    route: Optional[str] = None
    boundary: int = 0
    written: bool = False
    restored: Optional[List[Any]] = None
    tokens: Optional[List[int]] = None
    extra_hash: Optional[int] = None
    origin: int = 0  # the leased chat's boundary when it was taken (0: cold)
    # C464: the requesting chat (lineage) and what the request routes from,
    # set per candidate before that candidate makes room.
    chat: int = 0
    request_tokens: Optional[tuple] = None
    source_key: Optional[int] = None  # the warm restore source (None: hot / cold)
    source_boundary: int = 0


@dataclass
class _Candidate:
    hot: bool
    boundary: int
    order: int
    slot: Optional[HotSlot] = None
    snapshot: Any = None
    shared: int = 0
    keeps_tail: bool = False
    warm: Any = None  # APCExactCandidate


def _slot_bytes(state) -> int:
    ring = getattr(state, "snapshot_ring", None)
    snapshots = [s.states for s in getattr(ring, "_snapshots", ())]
    return cache_nbytes([state.cache, snapshots])


class SerialSlotPool:
    """Up to ``max_hot`` writable slots plus the manager's warm store.

    All methods run on the GPU thread; the manager lock guards the warm store
    against the HTTP threads that read statistics.
    """

    def __init__(
        self,
        manager,
        *,
        max_hot: int,
        limit_bytes: int,
        state_factory: Callable[[], Any],
        reserve_bytes: int = SERIAL_WORKING_SET_RESERVE_BYTES,
        baseline_bytes: Optional[int] = None,
        floor_bytes: int = 0,
        reader: Optional[Callable[[], int]] = None,
        workspace: Optional[SerialStepWorkspace] = None,
        drafter: Optional[SerialDrafterCache] = None,
    ):
        self.manager = manager
        # The MTP drafter's own cache bound (None: no MTP drafter served).
        self.drafter = drafter
        self.max_hot = parse_max_hot(max_hot)
        self.limit_bytes = int(limit_bytes)
        # The allocator-cache allowance (the cache limit during a request).
        self.reserve_bytes = int(reserve_bytes)
        self.state_factory = state_factory
        self.reader = reader
        self.floor_bytes = int(floor_bytes or 0)
        # Scope 5 (C462): each step's transient workspace bound; None charges
        # none (a model whose config names no text dimensions).
        self.workspace = workspace
        # The routed request's prefill (capacity, chunk, total tokens): an
        # interior capture inside it charges the rest of the prefill.
        self._prefill_plan: Optional[tuple] = None
        self.slots: List[HotSlot] = []
        self.lease: Optional[SerialLease] = None
        self.windows: Optional[MemoryWindows] = None
        self.log: List[dict] = []
        self._tick = 0
        self._sid = 0
        # C464: chat lineages and each chat's last use (a request routed to
        # it, its slot parked), for the warm drop order.
        self._chat_seq = 0
        self._chat_used: dict = {}
        # The routed request's cancel check while it makes room (scope 4).
        self._cancel_check: Optional[Callable[[], bool]] = None
        self._saved_cache_limit: Optional[int] = None
        self.baseline_bytes = (
            self.resident() if baseline_bytes is None else int(baseline_bytes)
        )
        manager.attach_serial_pool(self)

    # -- accounting --------------------------------------------------------
    def resident(self) -> int:
        """Synchronised MLX active + allocator-cache bytes (or the test reader)."""
        if self.reader is not None:
            return int(self.reader())
        sync_streams()
        return int(mx.get_active_memory()) + int(mx.get_cache_memory())

    @property
    def load_workspace_bytes(self) -> int:
        """One prefill chunk's workspace at the full capacity (0: no bound)."""
        return 0 if self.workspace is None else int(self.workspace.load_bytes())

    @property
    def warm_budget(self) -> int:
        """The threshold less weights, one floor and the allocator-cache
        allowance.  No step workspace is reserved (C464): each step's
        workspace is charged when that step is admitted, dropping warm
        entries then; load feasibility still counts one chunk's
        (``check_feasible``)."""
        return max(
            0,
            self.limit_bytes
            - self.baseline_bytes
            - self.floor_bytes
            - self.reserve_bytes,
        )

    def fits(self, charge: int) -> bool:
        """Resident + ``charge`` + the allocator-cache allowance <= threshold.

        ``charge`` is the step's allocation and its transient workspace, so
        the window's active peak plus the cache allowance stays within the
        threshold (the windows' total-resident bound, C462).
        """
        return self.resident() + max(0, int(charge)) + self.reserve_bytes <= (
            self.limit_bytes
        )

    def step_workspace(
        self,
        rows: int,
        context: int,
        *,
        verify: bool = False,
        verify_rows: Optional[int] = None,
    ) -> int:
        """Upper bound of one step's transient workspace (0 without a bound)."""
        if self.workspace is None:
            return 0
        options = {} if verify_rows is None else {"verify_rows": int(verify_rows)}
        return int(self.workspace.step_bytes(rows, context, verify=verify, **options))

    def prefill_workspace(
        self, suffix: int, context: int, chunk: Optional[int] = None
    ) -> int:
        """Upper bound of a prefill chunk's workspace (0 without a bound)."""
        if self.workspace is None or suffix <= 0:
            return 0
        return int(self.workspace.prefill_bytes(suffix, context, chunk))

    def capture_charge(self, size: int, prompt_cache: Any, boundary: int) -> int:
        """The charge of an interior capture of ``size`` bytes at ``boundary``.

        The copy and its transient (``2 * size``, as before) while the copy
        runs; afterwards the copy stays resident while the rest of the
        request's prefill runs (its next chunk's KV and floor growth plus its
        workspace), so the larger of the two is charged on top of the copy.
        """
        size = max(0, int(size))
        rest = 0
        plan = self._prefill_plan
        if plan is not None:
            capacity, chunk, total = plan
            suffix = int(total) - int(boundary)
            if suffix > 0:
                step = min(int(chunk or suffix), suffix)
                memory = self.manager.memory_plan
                rest = memory.serial_bytes(
                    prompt_cache, boundary, capacity, step, live=True
                )
                rest += self.prefill_workspace(suffix, total, chunk)
        return size + max(size, rest)

    def check_feasible(self, floor_bytes: Optional[int] = None) -> None:
        floor = self.floor_bytes if floor_bytes is None else int(floor_bytes)
        workspace = self.load_workspace_bytes
        need = self.baseline_bytes + floor + self.reserve_bytes + workspace
        if self.limit_bytes < need:
            raise APCSerialFeasibilityError(
                f"apc_memory_limit_gb={self.limit_bytes / (1 << 30):.2f} is below "
                f"weights {self.baseline_bytes / (1 << 30):.2f} GiB + one floor "
                f"{floor / (1 << 30):.2f} GiB + working-set reserve "
                f"{self.reserve_bytes / (1 << 30):.2f} GiB + one prefill chunk's "
                f"workspace {workspace / (1 << 30):.2f} GiB"
            )

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def record_loss(self, boundary: int, reason: str) -> None:
        entry = {"chat_boundary": int(boundary), "reason": reason}
        self.log.append(entry)
        del self.log[:-256]
        if self.windows is not None:
            self.windows.record_loss(boundary, reason)

    # -- views ---------------------------------------------------------------
    @property
    def leased_slot(self) -> Optional[HotSlot]:
        return None if self.lease is None else self.lease.slot

    def mru_state(self):
        slots = [s for s in self.slots if s.state.cache is not None]
        if not slots:
            return None
        return max(slots, key=lambda s: s.last_used).state

    def idle_slots(self, protect=()) -> List[HotSlot]:
        leased = self.leased_slot
        return sorted(
            (
                s
                for s in self.slots
                if s is not leased and s not in protect and s.state.cache is not None
            ),
            key=lambda s: s.last_used,
        )

    def hot_count(self) -> int:
        return sum(1 for s in self.slots if s.state.cache is not None)

    def snapshot(self) -> dict:
        manager = self.manager
        with manager.lock:
            entries = list(manager._exact_cache.values())
        hot = [s for s in self.slots if s.state.cache is not None]
        parked = sum(cache_nbytes(e.prompt_cache) for e in entries if e.parked)
        interior = sum(cache_nbytes(e.prompt_cache) for e in entries if not e.parked)
        duplicate = 0
        for entry in entries:
            if entry.parked:
                continue
            n = len(entry.token_ids)
            if any(
                s.state.serial_apc_hash == entry.extra_hash
                and len(s.state.token_ids or ()) >= n
                and tuple(s.state.token_ids[:n]) == tuple(entry.token_ids)
                for s in hot
            ):
                duplicate += cache_nbytes(entry.prompt_cache)
        return {
            "hot_count": len(hot),
            "hot_bytes": sum(_slot_bytes(s.state) for s in hot),
            "warm_parked_bytes": parked,
            "warm_interior_bytes": interior,
            "duplicate_bytes": duplicate,
            "limit_bytes": self.limit_bytes,
        }

    def health(self) -> dict:
        return {
            "max_hot": self.max_hot,
            "memory_limit_bytes": self.limit_bytes,
            "memory_limit_gb": self.limit_bytes / (1 << 30),
            "warm_budget_bytes": self.warm_budget,
            "hot_count": self.hot_count(),
        }

    def request_report(self, windows: MemoryWindows) -> dict:
        return {
            "windows": [w.as_dict() for w in windows.windows],
            "window_count": len(windows.windows),  # C465
            **self.snapshot(),
            "losses": list(windows.losses),
        }

    # -- warm store helpers --------------------------------------------------
    def _warm_bytes(self) -> int:
        with self.manager.lock:
            return sum(
                cache_nbytes(e.prompt_cache) for e in self.manager._exact_cache.values()
            )

    # -- chat lineage and the drop order (scope 5, C464) ----------------------
    #
    # "Chat" is the slot lineage the pool records: a cold request starts a new
    # chat; a request routed to a hot slot continues that slot's chat; one
    # restored from a warm entry continues the entry's chat.  A slot carries
    # its chat while hot and into its parked entry; an interior captured
    # during a request carries the request's chat.  "Prompt end": an interior
    # captured at the request's guarded prompt end, i.e. at a boundary within
    # ``exact_cache_guard_tokens`` of the request's prompt length (the
    # prefill plan's total) -- the boundary ``checkpoint_len`` gives a
    # text-only prompt; every other capture (interval boundaries, the stable
    # anchor before the latest user turn, an observed divergence) is an
    # interval interior for the drop order.

    def _new_chat(self) -> int:
        self._chat_seq += 1
        return self._chat_seq

    def _touch_chat(self, chat: int) -> None:
        """Record a use of ``chat`` (a request routed to it, its slot parked)."""
        if chat <= 0:
            return
        self._chat_used[chat] = self._next_tick()
        if len(self._chat_used) > 4096:
            live = {s.chat for s in self.slots}
            with self.manager.lock:
                live |= {
                    getattr(e, "chat", 0) for e in self.manager._exact_cache.values()
                }
            self._chat_used = {
                c: t for c, t in self._chat_used.items() if c in live or c == chat
            }

    def entry_tags(self, boundary: int, *, parked: bool, chat: Optional[int] = None):
        """``(chat, prompt_end, used)`` for a warm entry being added.

        A parked entry takes the compacted slot's chat (``chat``); an interior
        capture the leased request's chat and whether ``boundary`` is the
        request's guarded prompt end.  Without a request (or a chat) the
        entry starts a chat of its own.
        """
        lease = self.lease
        prompt_end = False
        if chat is None or chat <= 0:
            chat = lease.chat if (lease is not None and not parked) else 0
        if not parked and lease is not None and self._prefill_plan is not None:
            total = int(self._prefill_plan[2])
            guard = max(1, int(getattr(self.manager, "exact_cache_guard_tokens", 1)))
            prompt_end = total - guard <= int(boundary) < total
        if chat <= 0:
            chat = self._new_chat()
            if lease is not None and not parked and lease.chat <= 0:
                lease.chat = chat
        used = self._next_tick()
        self._chat_used.setdefault(chat, used)
        return chat, prompt_end, used

    def _supersedes(self, lease, entry) -> bool:
        """Whether the request ``lease`` routes supersedes ``entry`` of its own
        chat: the request does not extend the entry (its body left it: an
        edit, a tool call, a fixed echo of the reply), or the entry lies
        below the request's restore boundary (an older point of the chat)."""
        tokens = lease.request_tokens
        if tokens is None:
            return False
        n = len(entry.token_ids)
        return tuple(tokens[:n]) != tuple(entry.token_ids) or n < lease.source_boundary

    def _source_superseded(self, lease, entries) -> bool:
        """Whether the request has stored a prompt-end interior of its own
        chat beyond its restore boundary (one its tokens extend): its restore
        source is then superseded (class 2).  The source is protected only
        while its restore is in flight (designer, fix round 6 follow-up); once
        the request retires there is no requesting chat at all."""
        tokens = lease.request_tokens
        if tokens is None or lease.source_key is None:
            return False
        for entry in entries:
            n = len(entry.token_ids)
            if (
                not entry.parked
                and getattr(entry, "prompt_end", False)
                and getattr(entry, "chat", 0) == lease.chat
                and n > lease.source_boundary
                and tuple(tokens[:n]) == tuple(entry.token_ids)
            ):
                return True
        return False

    def _is_latest_prompt_end(self, entry) -> bool:
        """Whether ``entry`` is its chat's latest prompt-end interior (by last
        use, as the drop order counts it).  Caller holds the lock."""
        if entry.parked or not getattr(entry, "prompt_end", False):
            return False
        chat = getattr(entry, "chat", 0)
        used = getattr(entry, "used", 0)
        return not any(
            other is not entry
            and not other.parked
            and getattr(other, "prompt_end", False)
            and getattr(other, "chat", 0) == chat
            and getattr(other, "used", 0) > used
            for other in self.manager._exact_cache.values()
        )

    def _drop_context(self, entries, adding: Optional[tuple] = None):
        """The requesting chat's lease (or None), each chat's latest
        prompt-end interior (``id`` of the entry, by last use), and whether
        the request's restore source is superseded: the request has stored a
        newer prompt end of its chat, or the entry being added (``adding``)
        is that prompt end (``interior_rank`` of the requesting chat)."""
        lease = self.lease
        if lease is not None and lease.chat <= 0:
            lease = None
        entries = list(entries)
        stale = lease is not None and (
            (
                adding is not None
                and lease.source_key is not None
                and tuple(adding[:2])
                == (WARM_CLASS_REQUESTING, _WITHIN_LATEST_PROMPT_END)
            )
            or self._source_superseded(lease, entries)
        )
        latest: dict = {}
        for entry in entries:
            if entry.parked or not getattr(entry, "prompt_end", False):
                continue
            chat = getattr(entry, "chat", 0)
            best = latest.get(chat)
            if best is None or getattr(entry, "used", 0) >= best[0]:
                latest[chat] = (getattr(entry, "used", 0), id(entry))
        return lease, {chat: ident for chat, (_, ident) in latest.items()}, stale

    def _drop_key(self, key, entry, lease, latest, stale=False) -> tuple:
        used = int(getattr(entry, "used", 0))
        chat = int(getattr(entry, "chat", 0))
        if not entry.parked and not getattr(entry, "prompt_end", False):
            # Follow-up 3: branch roots are the last members of class (1).
            return (WARM_CLASS_INTERVAL, int(bool(entry.serial_root)), used)
        if entry.parked:
            within = _WITHIN_PARKED
        elif latest.get(chat) == id(entry):
            within = _WITHIN_LATEST_PROMPT_END
        else:
            within = _WITHIN_OLDER_PROMPT_END
        if lease is not None and chat == lease.chat:
            if key == lease.source_key:
                # Protected only while its restore is in flight (follow-up).
                if stale:
                    return (WARM_CLASS_SUPERSEDED, used)
            elif self._supersedes(lease, entry):
                return (WARM_CLASS_SUPERSEDED, used)
            return (WARM_CLASS_REQUESTING, within, used)
        return (WARM_CLASS_OTHER_CHAT, self._chat_used.get(chat, used), within, used)

    def warm_class(self, entry, key=None) -> int:
        """The drop class of a warm entry for the current request (C464)."""
        with self.manager.lock:
            lease, latest, stale = self._drop_context(
                self.manager._exact_cache.values()
            )
        return self._drop_key(key, entry, lease, latest, stale)[0]

    def interior_rank(
        self, chat: int, prompt_end: bool, used: int, root: bool = False
    ) -> tuple:
        """The drop rank of an interior capture being added (``entry_tags``):
        an interval interior is the newest of class (1) -- of its non-root
        part, or, for a branch root (``root``), of its root part; a prompt-end
        capture is the requesting chat's latest prompt end (the last of all)."""
        if not prompt_end:
            return (WARM_CLASS_INTERVAL, int(bool(root)), used)
        lease = self.lease
        if lease is not None and chat == lease.chat:
            return (WARM_CLASS_REQUESTING, _WITHIN_LATEST_PROMPT_END, used)
        return (
            WARM_CLASS_OTHER_CHAT,
            self._chat_used.get(chat, used),
            _WITHIN_LATEST_PROMPT_END,
            used,
        )

    def parked_rank(self, slot: HotSlot) -> tuple:
        """The drop rank the parked entry of ``slot`` would take if added now."""
        used = self._tick + 1
        lease = self.lease
        chat = slot.chat
        if lease is not None and lease.chat > 0 and chat == lease.chat:
            tokens = lease.request_tokens
            ids = tuple(slot.state.token_ids or ())
            superseded = tokens is not None and (
                tuple(tokens[: len(ids)]) != ids or len(ids) < lease.source_boundary
            )
            if superseded:
                return (WARM_CLASS_SUPERSEDED, used)
            return (WARM_CLASS_REQUESTING, _WITHIN_PARKED, used)
        return (
            WARM_CLASS_OTHER_CHAT,
            self._chat_used.get(chat, slot.last_used),
            _WITHIN_PARKED,
            used,
        )

    def eviction_order(self, items, adding: Optional[tuple] = None) -> list:
        """``(key, entry)`` pairs in drop order (scope 5, C464).

        (1) interval interiors, oldest first -- non-root ones, then branch
        roots (``serial_root``), each oldest first; (2) the requesting chat's
        entries the request supersedes, oldest first -- its restore source
        only once the request has stored a newer prompt-end interior of the
        chat or is adding one (the source is protected only while its restore
        is in flight; after retire there is no requesting chat); (3) other chats by least-recent use, within a chat its older
        prompt-end interiors, its parked entry, then its latest prompt-end
        interior; then the requesting chat's remaining entries in the same
        within-chat order.  With ``adding`` (the rank of an entry being
        added: ``interior_rank`` / ``parked_rank``) only the entries ranked
        before it are listed: an addition never displaces an entry worth
        more than itself.  Caller holds the lock.
        """
        items = list(items)
        lease, latest, stale = self._drop_context((entry for _, entry in items), adding)
        ranked = sorted(
            (
                (self._drop_key(key, entry, lease, latest, stale), key, entry)
                for key, entry in items
            ),
            key=lambda item: item[0],
        )
        return [
            (key, entry)
            for rank, key, entry in ranked
            if adding is None or rank < adding
        ]

    def _drop_lru_warm(self, protect_keys=(), adding: Optional[tuple] = None) -> bool:
        """Drop the first eligible warm entry in the drop order (``evicted``)."""
        manager = self.manager
        with manager.lock:
            victim = next(
                (
                    (key, entry)
                    for key, entry in self.eviction_order(
                        manager._exact_cache.items(), adding
                    )
                    if key not in protect_keys
                    and id(entry) not in manager._exact_leases
                ),
                None,
            )
            if victim is None:
                return False
            key, entry = victim
            del manager._exact_cache[key]
            manager.stats.evictions += 1
            manager.stats.memory_evictions += 1
        self.record_loss(len(entry.token_ids), "evicted")
        del entry
        mx.clear_cache()
        return True

    def _evictable_warm_bytes(
        self, protect_keys=(), adding: Optional[tuple] = None
    ) -> int:
        manager = self.manager
        with manager.lock:
            return sum(
                cache_nbytes(entry.prompt_cache)
                for key, entry in self.eviction_order(
                    manager._exact_cache.items(), adding
                )
                if key not in protect_keys and id(entry) not in manager._exact_leases
            )

    def _warm_room_feasible(
        self,
        cost: int,
        protect_keys=(),
        credit: int = 0,
        adding: Optional[tuple] = None,
    ) -> bool:
        """Whether drops (never of ``protect_keys``; with ``adding``, only of
        entries ranked before the addition) can make the warm room."""
        need = self._warm_bytes() + cost - max(0, int(credit)) - self.warm_budget
        return need <= 0 or self._evictable_warm_bytes(protect_keys, adding) >= need

    def _warm_room(
        self,
        cost: int,
        protect_keys=(),
        credit: int = 0,
        adding: Optional[tuple] = None,
    ) -> bool:
        """Make warm room for ``cost`` bytes by drops in the drop order, never
        of ``protect_keys`` and, for an addition of rank ``adding``, never of
        an entry ranked at or after it.

        ``credit`` is the bytes of a protected parked source that leaves the
        warm store in the same swap (it is moved out right after), so the
        swap is not refused for room that source itself returns.  Nothing is
        dropped unless dropping every eligible entry would make the room.
        """
        if not self._warm_room_feasible(cost, protect_keys, credit, adding):
            return False
        while self._warm_bytes() + cost - max(0, int(credit)) > self.warm_budget:
            if self._cancelled() or not self._drop_lru_warm(protect_keys, adding):
                return False
        return True

    def _settle_warm_budget(self) -> None:
        """Bring the warm store back within its budget (LRU drops, ``evicted``).

        Runs only when a swap's credited compaction stands but its parked
        source did not move out (a refusal, an invalidated source or a cancel
        with no room left): the credit is void, and completing the committed
        swap's accounting is not a further reclamation step, so a cancel does
        not stop it.
        """
        while self._warm_bytes() > self.warm_budget:
            if not self._drop_lru_warm():
                return

    def _cancelled(self) -> bool:
        check = self._cancel_check
        return bool(check is not None and check())

    # -- slots ---------------------------------------------------------------
    def _remove_slot(self, slot: HotSlot) -> None:
        if slot in self.slots:
            self.slots.remove(slot)

    def drop_slot(self, slot: HotSlot, reason: str) -> None:
        boundary = slot.boundary
        self._remove_slot(slot)
        had = slot.state.cache is not None
        slot.state.clear()
        if had:
            self.record_loss(boundary, reason)
        mx.clear_cache()

    def _compact_plan(self, slot: HotSlot):
        from .apc_coordinator import PrefillMemoryPlan

        state = slot.state
        plan = PrefillMemoryPlan()
        compact = plan.serial_snapshot_bytes(state.cache, slot.boundary)
        from .apc_adapters import cache_memory_components

        components = cache_memory_components(state.cache, slot.boundary)
        stage = max(
            (
                c.footprint(slot.boundary) if c.window_size is None else c.source_bytes
                for c in components
            ),
            default=0,
        )
        return compact, stage, _slot_bytes(state)

    def compact_slot(self, slot: HotSlot, *, release: bool) -> bool:
        """Compact ``slot`` at its retained boundary into a parked entry.

        ``release`` moves the slot out of the hot set (its floor is released
        layer by layer); otherwise the slot keeps its floor (scope 2).
        Returns False when the conversion raised (the chat is dropped).
        """
        from . import apc as _apc

        manager = self.manager
        state = slot.state
        tokens = tuple(int(t) for t in state.token_ids or ())
        extra = state.serial_apc_hash
        if not tokens or _apc.serial_cache_boundary(state.cache or ()) != len(tokens):
            self.drop_slot(slot, "conversion_failed")
            return False
        if manager.has_serial_exact(tokens, extra_hash=extra):
            # An identical exact entry already holds this state.
            if release:
                self._remove_slot(slot)
                state.clear()
                mx.clear_cache()
            return True
        if release:
            self._remove_slot(slot)
            layers = state.cache
            state.clear()
        else:
            layers = list(state.cache)
        windows = self.windows
        resume = None
        if windows is not None:
            # The interrupted window (admission, prefill, decode, retire)
            # resumes after the conversion.
            resume = windows.current_kind or "admission"
            windows.begin("compact")
        try:
            compacted = compact_layers(layers, release=release, windows=windows)
        except Exception as error:
            del layers
            logger.warning(
                "Serial APC compaction failed at boundary %d: %s", len(tokens), error
            )
            if windows is not None:
                windows.mark("failed", "conversion_failed")
            if not release:
                self._remove_slot(slot)
                state.clear()
            self.record_loss(len(tokens), "conversion_failed")
            mx.clear_cache()
            if windows is not None:
                windows.begin(resume)
            return False
        del layers
        if slot.chat <= 0:
            slot.chat = self._new_chat()
        manager.store_parked(tokens, compacted, extra_hash=extra, chat=slot.chat)
        del compacted
        if release:
            mx.clear_cache()
        if windows is not None:
            windows.begin(resume)
        return True

    def _evict_hot(
        self, slot: HotSlot, *, room_driven: bool, protect_keys=(), credit: int = 0
    ) -> bool:
        """Leave the hot set by compaction where admissible, else by a drop.

        The caller has released the allocator cache.  The compaction's own
        cost is charged first: its staging layer against the threshold, then
        the warm bytes it adds (drops in the drop order, never of
        ``protect_keys``, and only of entries ranked before the parked entry
        it would add: C464); its saving (the released floor) counts only
        after it ran.  A cancel seen while making the warm room leaves the
        slot as it was.  When the parked entry cannot be held without
        displacing entries worth more, a count-driven exit drops the slot
        (``evicted``) instead.
        """
        compact, stage, floor = self._compact_plan(slot)
        if room_driven and floor - compact <= 0:
            return False  # the saving does not cover the compaction's cost
        if self.fits(stage):
            if self._warm_room(
                compact, protect_keys, credit, adding=self.parked_rank(slot)
            ):
                self.compact_slot(slot, release=True)
                return True
            if self._cancelled():
                return False
        if room_driven:
            return False
        self.drop_slot(slot, "evicted")
        return True

    def evict_for_count(
        self,
        protect=(),
        *,
        keep: Optional[int] = None,
        protect_keys=(),
        credit: int = 0,
    ) -> None:
        """Leave at most ``keep`` hot slots (default: room for one more).

        The allocator cache is released first; ``protect_keys`` (the selected
        warm source) is never dropped to make the compaction's warm room.
        """
        keep = self.max_hot - 1 if keep is None else keep
        if self.hot_count() <= keep:
            return
        mx.clear_cache()
        while self.hot_count() > keep:
            if self._cancelled():
                return
            idle = self.idle_slots(protect)
            if not idle:
                return
            if not self._evict_hot(
                idle[0], room_driven=False, protect_keys=protect_keys, credit=credit
            ):
                return  # cancelled while making room: nothing more is changed

    def _room_feasible(
        self, charge: int, protect=(), protect_keys=(), adding: Optional[tuple] = None
    ) -> bool:
        """Upper bound of what ``ensure_room`` can reclaim, against the charge.

        A room-driven compaction can release at most its slot's bytes (its
        parked copy can be dropped later in the same pass); a warm drop its
        entry's bytes.  A slot whose saving does not cover its cost is never
        compacted for room, so it counts nothing.
        """
        reclaimable = self._evictable_warm_bytes(protect_keys, adding)
        for slot in self.idle_slots(protect):
            compact, _, floor = self._compact_plan(slot)
            if floor - compact > 0:
                reclaimable += floor
        return (
            self.resident() - reclaimable + max(0, int(charge)) + self.reserve_bytes
            <= self.limit_bytes
        )

    def ensure_room(
        self,
        charge: int,
        *,
        protect=(),
        protect_keys=(),
        adding: Optional[tuple] = None,
    ) -> bool:
        """Make room for ``charge`` in the admission order (scope 5).

        Release the allocator cache; compact idle hot slots (LRU first) whose
        net saving covers their cost; drop warm entries in the drop order
        (``eviction_order``, C464; never ``protect_keys`` or a leased entry;
        for a charge that adds a warm entry of rank ``adding`` -- a capture
        -- only entries ranked before it).  A cancel between these committed
        steps stops making room (the steps already taken stand).  Nothing is
        converted or dropped when even reclaiming every eligible slot and
        entry could not make the charge fit.
        """
        mx.clear_cache()
        if self.fits(charge):
            return True
        if not self._room_feasible(charge, protect, protect_keys, adding):
            return False
        for slot in list(self.idle_slots(protect)):
            if self.fits(charge) or self._cancelled():
                return self.fits(charge)
            self._evict_hot(slot, room_driven=True, protect_keys=protect_keys)
        while not self.fits(charge):
            if self._cancelled() or not self._drop_lru_warm(protect_keys, adding):
                break
        return self.fits(charge)

    # -- request lifecycle ---------------------------------------------------
    def begin_request(self, windows: Optional[MemoryWindows]) -> None:
        """Start one serial request (GPU thread).

        With windows (the served path) the allocator-cache limit is held at
        the working-set reserve until ``finish_request``: the windows' total-
        resident bound uses the limit in force, and every admission charges
        that allowance as resident (the cache may fill it at any point).
        """
        self.windows = windows
        self.lease = None
        self._cancel_check = None
        self._prefill_plan = None
        if windows is not None and self._saved_cache_limit is None:
            previous = int(mx.set_cache_limit(0))
            self._saved_cache_limit = previous
            mx.set_cache_limit(min(previous, max(0, self.reserve_bytes)))

    def finish_request(self) -> None:
        """End the request's scope: restore the allocator-cache limit."""
        self.windows = None
        self._cancel_check = None
        self._prefill_plan = None
        previous, self._saved_cache_limit = self._saved_cache_limit, None
        if previous is not None:
            mx.set_cache_limit(previous)

    def end_request(self, completed: bool) -> None:
        from . import apc as _apc

        self._cancel_check = None  # parking is not a step of the request
        lease, self.lease = self.lease, None
        if lease is None or lease.slot is None:
            return
        slot, state = lease.slot, lease.slot.state
        if not lease.written:
            # Committed but never written: park the leased slot intact.
            if state.cache is None and lease.restored is not None:
                state.update(list(lease.tokens), lease.restored)
                state.serial_apc_hash = lease.extra_hash
            lease.restored = None
            if state.cache is None:
                self._remove_slot(slot)
                return
            self._park(slot)
            return
        lease.restored = None
        published = (
            completed
            and state.cache is not None
            and state.token_ids
            and _apc.serial_cache_boundary(state.cache) == len(state.token_ids)
        )
        if published:
            self._park(slot)
            return
        self._remove_slot(slot)
        held = state.cache is not None
        state.clear()
        if lease.origin > 0:
            # The chat the lease took from the hot set or the warm store is
            # gone; a cold lease held no chat yet.
            self.record_loss(lease.origin, "abnormal_exit")
        if held:
            # A cold attempt's allocator cache funds its own replay; keep it.
            mx.clear_cache()

    def _park(self, slot: HotSlot) -> None:
        if slot.chat <= 0:
            slot.chat = self._new_chat()
        self._touch_chat(slot.chat)
        slot.last_used = self._next_tick()
        if slot not in self.slots:
            self._sid += 1
            slot.sid = self._sid
            self.slots.append(slot)
        if self.floor_bytes <= 0:
            self.floor_bytes = cache_nbytes(slot.state.cache)
        # Parking copies no KV.  A slot over the count leaves by compaction.
        self.evict_for_count(protect=(slot,), keep=self.max_hot)

    def clear(self, reason: str = "reset") -> List[dict]:
        """Clear every slot and warm entry (GPU thread, no lease out).

        Returns the losses recorded (one per chat, with ``reason``) so the
        caller can publish them.
        """
        losses: List[dict] = []
        for slot in list(self.slots):
            if slot.state.cache is not None:
                self.record_loss(slot.boundary, reason)
                losses.append({"chat_boundary": slot.boundary, "reason": reason})
            slot.state.clear()
        self.slots.clear()
        manager = self.manager
        with manager.lock:
            lost = [len(e.token_ids) for e in manager._exact_cache.values()]
        for boundary in lost:
            self.record_loss(boundary, reason)
            losses.append({"chat_boundary": int(boundary), "reason": reason})
        manager.clear()
        self._chat_used.clear()
        mx.clear_cache()
        return losses

    # -- selection (scopes 1, 2, 4, 5) ------------------------------------------
    def _candidates(
        self, tokens, *, extra_hash, maximum, capacity, chunk_size, suffix_ok, probe
    ) -> List[_Candidate]:
        from . import apc as _apc

        found: List[_Candidate] = []
        for slot in self.slots:
            state = slot.state
            if (
                state.cache is None
                or state.serial_apc_hash != extra_hash
                or _apc.serial_cache_boundary(state.cache) != slot.boundary
            ):
                continue
            live, snapshot, shared = probe(
                state,
                tokens,
                video_timing=(),
                maximum=maximum,
                suffix_is_text_only=suffix_ok,
            )
            if live > 0:
                found.append(
                    _Candidate(
                        hot=True,
                        boundary=live,
                        order=-slot.last_used,
                        slot=slot,
                        snapshot=snapshot,
                        shared=shared,
                        keeps_tail=live >= slot.boundary,
                    )
                )
        warm = self.manager.probe_serial_exact(
            tokens,
            extra_hash=extra_hash,
            max_prefix_tokens=maximum,
            capacity=capacity,
            chunk_size=chunk_size,
        )
        for index, candidate in enumerate(warm):
            if suffix_ok(candidate.prefix_len):
                found.append(
                    _Candidate(
                        hot=False,
                        boundary=candidate.prefix_len,
                        order=index,
                        warm=candidate,
                    )
                )
        found.sort(
            key=lambda c: (
                -c.boundary,
                0 if c.hot else 1,
                (0 if c.keeps_tail else 1) if c.hot else 0,
                c.order,
            )
        )
        return found

    def _expand(self, candidate, tokens, capacity, extra_hash):
        from . import apc as _apc

        manager = self.manager
        with manager.lock:
            entry = manager._exact_cache.get(candidate.key)
            if (
                entry is None
                or id(entry) != candidate.version
                or entry.extra_hash != extra_hash
                or len(entry.token_ids) != candidate.prefix_len
                or entry.token_ids != tuple(tokens[: candidate.prefix_len])
                or id(entry) in manager._exact_leases
            ):
                return None
            parked = bool(entry.parked)
            if parked:
                # The moved entry leaves the store before its first layer.
                del manager._exact_cache[candidate.key]
                layers = entry.prompt_cache
                entry.prompt_cache = []
            else:
                manager._exact_leases.add(id(entry))
                layers = list(entry.prompt_cache)
        windows = self.windows
        resume = None
        if windows is not None:
            resume = windows.current_kind or "admission"
            windows.begin("restore")
        try:
            restored = expand_layers(layers, capacity, move=parked, windows=windows)
            if _apc.serial_cache_boundary(restored) != candidate.prefix_len:
                raise ConversionError("restored boundary differs from the entry")
        except Exception as error:
            restored = None
            logger.warning(
                "Serial APC expansion failed at boundary %d: %s",
                candidate.prefix_len,
                error,
            )
            if windows is not None:
                windows.mark("failed", "conversion_failed")
            with manager.lock:
                manager._exact_leases.discard(id(entry))
                if not parked and manager._exact_cache.get(candidate.key) is entry:
                    del manager._exact_cache[candidate.key]
            del layers, entry
            self.record_loss(candidate.prefix_len, "conversion_failed")
            mx.clear_cache()
            if windows is not None:
                windows.begin(resume)
            return None
        with manager.lock:
            manager._exact_leases.discard(id(entry))
            if not parked and manager._exact_cache.get(candidate.key) is entry:
                manager._exact_cache.move_to_end(candidate.key)
                entry.used = self._next_tick()  # C464: a restore is a use
            manager.stats.exact_hits += 1
            manager.stats.hits += 1
            manager.stats.matched_tokens += candidate.prefix_len
            manager.stats.restored_tokens += candidate.prefix_len
        del layers, entry
        if parked:
            mx.clear_cache()
        if windows is not None:
            windows.begin(resume)
        return restored

    def select(self, tokens: Sequence[int], **options):
        """Route one request; returns ``(restored_cache_or_None, prefix_len)``.

        See ``_select``.  The request's cancel check stays active for every
        later reclamation step of the request (captures, decode admission,
        retire's working set) until ``end_request`` / ``finish_request``: a
        cancel stops further compactions and drops after the current
        conversion.
        """
        return self._select(tokens, **options)

    def _discard_parked(self, tokens, extra_hash) -> None:
        """Remove the parked copy just made of a slot that stays hot (no loss)."""
        manager = self.manager
        tokens = tuple(int(t) for t in tokens)
        with manager.lock:
            for key, entry in list(manager._exact_cache.items()):
                if (
                    entry.parked
                    and entry.token_ids == tokens
                    and entry.extra_hash == extra_hash
                    and id(entry) not in manager._exact_leases
                ):
                    del manager._exact_cache[key]
                    break
        mx.clear_cache()

    def _select(
        self,
        tokens: Sequence[int],
        *,
        extra_hash: int,
        maximum: int,
        capacity: int,
        chunk_size: int,
        suffix_is_text_only: Callable[[int], bool],
        prime_rope: Callable[[], bool],
        report: Callable[..., None],
        probe: Callable,
        restore_live: Callable,
        cancelled: Optional[Callable[[], bool]] = None,
        cold_retry=None,
        request_id: Any = None,
    ):
        """The lease (``self.lease``) records the slot the request writes.

        Probing changes nothing; every committing step re-checks cancellation
        first, and room-making re-checks it between its committed steps.

        Every route's charge (scope 5, C462) is its allocation (floor growth,
        the chunk's KV, a conversion's destination and staging) plus the
        prefill's chunk workspace at the request's context
        (``prefill_workspace``); the allocator-cache allowance is charged by
        ``fits``.  No room is reserved for the prefill's interior captures:
        each is charged when it is made (``capture_charge``: the copy and
        the remaining prefill), dropping warm entries then or skipped.
        """
        from . import apc as _apc
        from .apc_adapters import cache_memory_components

        manager = self.manager
        memory = manager.memory_plan
        is_cancelled = cancelled if cancelled is not None else (lambda: False)
        # Room-making loops re-check it between their committed steps, here
        # and through decode admission and retire (cleared by end_request).
        self._cancel_check = cancelled
        lease = SerialLease(
            tokens=list(tokens),
            extra_hash=extra_hash,
            request_tokens=tuple(int(t) for t in tokens),
        )
        self.lease = lease

        def route_from(chat, source_key=None, source_boundary=0):
            # C464: the requesting chat and its source, before this route
            # makes room (the drop order reads them).
            lease.chat = chat if chat > 0 else self._new_chat()
            lease.source_key = source_key
            lease.source_boundary = int(source_boundary)
            return lease.chat

        total = len(tokens)
        self._prefill_plan = (capacity, chunk_size, total)
        if self.windows is not None and self.windows.current_kind != "admission":
            self.windows.begin("admission")
        if is_cancelled():
            return None, 0

        def workspace_from(boundary):
            return self.prefill_workspace(total - boundary, total, chunk_size)

        def take_cold(reason):
            if is_cancelled():
                return None, 0
            route_from(0)  # a cold request starts a new chat
            self.evict_for_count()
            if is_cancelled():
                return None, 0
            required = (
                memory.serial_bytes(None, 0, capacity, min(chunk_size, total))
                if memory.has_serial_layout()
                else 0
            )
            workspace = workspace_from(0)
            charge = max(required, self.floor_bytes) + workspace
            if not self.ensure_room(charge):
                if is_cancelled():
                    return None, 0
                # The new floor cannot fit under the threshold: today's
                # rejection (retryable once the attempt unwinds).
                report("rejected", 0, reason="pressure")
                raise _apc.APCColdCapacityError(
                    "Insufficient memory for serial prefill",
                    stage="known_layout",
                    required_bytes=charge,
                )
            admitted = manager.prepare_serial_cold(
                required + workspace if required > 0 else 0
            )
            if is_cancelled():
                return None, 0
            if not admitted:
                report("rejected", 0, reason="pressure")
                if required > 0:
                    raise _apc.APCColdCapacityError(
                        "Insufficient memory for serial prefill",
                        stage="known_layout",
                        required_bytes=required + workspace,
                    )
                raise _apc.APCAdmissionError("Insufficient memory for serial prefill")
            lease.slot = HotSlot(self.state_factory(), chat=lease.chat)
            lease.route = "cold"
            self._touch_chat(lease.chat)
            report("cold", 0, reason=reason)
            return None, 0

        if cold_retry is not None:
            stage, required = cold_retry
            from .generate.dispatch import _check_serial_cold_replay

            workspace = workspace_from(0)
            if stage == "known_layout":
                required = max(
                    required,
                    memory.serial_bytes(None, 0, capacity, min(chunk_size, total))
                    + workspace,
                )
                if not _check_serial_cold_replay(manager, required, request_id, stage):
                    report("rejected", 0, reason="pressure")
                    raise _apc.APCColdCapacityError(
                        "Insufficient memory for serial prefill",
                        stage=stage,
                        required_bytes=required,
                    )
            elif not manager.serial_headroom(workspace):
                report("rejected", 0, reason="pressure")
                raise _apc.APCColdCapacityError(
                    "Insufficient memory for serial prefill",
                    stage="reserve",
                    required_bytes=0,
                )
            route_from(0)
            lease.slot = HotSlot(self.state_factory(), chat=lease.chat)
            lease.route = "cold"
            self._touch_chat(lease.chat)
            report("cold", 0, reason="capacity_retry")
            return None, 0

        candidates = self._candidates(
            tokens,
            extra_hash=extra_hash,
            maximum=maximum,
            capacity=capacity,
            chunk_size=chunk_size,
            suffix_ok=suffix_is_text_only,
            probe=probe,
        )
        reason = "pressure" if candidates else "no_match"
        if candidates and not prime_rope():
            return take_cold("rope")

        def promote_branch_points():
            for slot in self.slots:
                state = slot.state
                if state.cache is None or state.serial_apc_hash != extra_hash:
                    continue
                shared = state.find_prefix_length(list(tokens))
                if 0 < shared < min(slot.boundary, len(tokens)):
                    for c in candidates:
                        if not c.hot and c.warm.prefix_len == shared:
                            manager.promote_serial_root(c.warm)

        for candidate in candidates:
            if is_cancelled():
                return None, 0
            if candidate.hot:
                slot = candidate.slot
                if slot not in self.slots or slot.state.cache is None:
                    continue
                state = slot.state
                boundary = candidate.boundary
                if slot.chat <= 0:
                    slot.chat = self._new_chat()
                route_from(slot.chat, None, boundary)
                need = memory.serial_bytes(
                    state.cache,
                    boundary,
                    capacity,
                    min(chunk_size, len(tokens) - boundary),
                    live=True,
                )
                need += workspace_from(boundary)
                if not (
                    self.ensure_room(need, protect=(slot,))
                    and manager.serial_headroom(need)
                ):
                    continue  # the slot is left as it was
                if is_cancelled():
                    return None, 0
                retained = slot.boundary
                kept = True
                if not candidate.keeps_tail:
                    # Scope 2: the retained tail is compacted before the
                    # in-place use, or its loss is recorded once the use
                    # actually discards it.
                    compact, stage, _ = self._compact_plan(slot)
                    retained_tokens = tuple(state.token_ids)
                    kept = manager.has_serial_exact(
                        retained_tokens, extra_hash=extra_hash
                    )
                    copied = False
                    # The copy's place in the drop order (C464): it displaces
                    # only entries ranked before it.
                    rank = self.parked_rank(slot)
                    # Feasibility first: an infeasible copy evicts nothing
                    # (the tail is then recorded ``rewound``).
                    if not kept and (
                        self._warm_room_feasible(compact, adding=rank)
                        and self.ensure_room(
                            compact + stage + need, protect=(slot,), adding=rank
                        )
                        and self._warm_room(compact, adding=rank)
                    ):
                        if is_cancelled():
                            return None, 0  # before the copy: the slot is unchanged
                        kept = self.compact_slot(slot, release=False)
                        if not kept:
                            continue  # dropped conversion_failed; next candidate
                        copied = True
                    if is_cancelled():
                        # The slot stays hot and intact; the copy just made of
                        # it is discarded, so the chat is held once.
                        if copied:
                            self._discard_parked(retained_tokens, extra_hash)
                        return None, 0
                promote_branch_points()
                lease.slot, lease.route, lease.boundary = slot, "live", boundary
                lease.origin = retained
                self._touch_chat(lease.chat)
                # Scope 4: the first write is the first mutation of the slot.  A
                # trim below the retained boundary or a recurrent rewind is one;
                # a continuation at exactly the retained boundary mutates
                # nothing, and its first write is the first prefill chunk
                # (``mark_written``, called by generate_step).
                mutates = not (
                    candidate.snapshot is None
                    and boundary == retained
                    and _apc.serial_cache_boundary(state.cache) == boundary
                )
                # Marked as the trim / rewind starts (it runs to completion with
                # no cancellation point inside), so a raise inside it counts too.
                lease.written = mutates
                restored = restore_live(state, boundary, candidate.snapshot)
                if not kept and boundary < retained:
                    self.record_loss(retained, "rewound")
                report(
                    "live", boundary, len(restored), replay=candidate.shared - boundary
                )
                return restored, boundary
            warm = candidate.warm
            with manager.lock:
                entry = manager._exact_cache.get(warm.key)
                if entry is None or id(entry) != warm.version:
                    continue
                parked = bool(entry.parked)
                stored = cache_nbytes(entry.prompt_cache) if parked else 0
                components = cache_memory_components(
                    entry.prompt_cache, warm.prefix_len
                )
                chat = int(getattr(entry, "chat", 0))
                if chat <= 0:
                    chat = entry.chat = self._new_chat()
                # Follow-up 2 (checker F1): a restore continues the entry's
                # lineage only from its parked entry or its chat's latest
                # prompt-end interior; any other interior (a shared system
                # prompt, an edit below the prompt end) starts a new lineage
                # -- a branch, whose source chat ranks as another chat.
                if not (parked or self._is_latest_prompt_end(entry)):
                    chat = 0
            route_from(chat, warm.key, warm.prefix_len)
            floor = sum(c.footprint(capacity) for c in components)
            source = sum(c.source_bytes for c in components)
            stage = max((c.source_bytes for c in components), default=0)
            chunk_kv = sum(
                c.footprint(min(chunk_size, len(tokens) - warm.prefix_len))
                for c in components
            )
            charge = (
                (floor - source + 2 * stage if parked else floor + stage)
                + chunk_kv
                + workspace_from(warm.prefix_len)
            )
            del entry, components
            # One admission plan (scope 5): release the allocator cache, make
            # count room, then threshold room, the selected source protected
            # throughout (a parked source credits the warm room it returns).
            if is_cancelled():
                return None, 0
            self.evict_for_count(protect_keys=(warm.key,), credit=stored)
            # A compaction admitted on the parked source's credit holds the
            # warm store above its budget until that source moves out: the
            # move is the rest of the same committed swap, so a cancel is
            # honoured after it (the leased slot is then parked intact).  When
            # the move cannot happen the credit is void and the store is
            # settled back within its budget.
            swapped = stored > 0 and self._warm_bytes() > self.warm_budget
            if is_cancelled() and not swapped:
                return None, 0
            if not (
                self.ensure_room(charge, protect_keys=(warm.key,))
                and manager.serial_headroom(charge)
            ):
                if swapped:
                    self._settle_warm_budget()
                with manager.lock:
                    manager.stats.memory_skips += 1
                continue
            if is_cancelled() and not swapped:
                return None, 0  # committed steps stand; the entry is not moved
            restored = self._expand(warm, tokens, capacity, extra_hash)
            if restored is None:
                if swapped:
                    self._settle_warm_budget()
                reason = "restore_invalidated"
                continue
            promote_branch_points()
            lease.slot = HotSlot(self.state_factory(), chat=lease.chat)
            self._touch_chat(lease.chat)
            lease.route, lease.boundary = "apc", warm.prefix_len
            lease.origin = warm.prefix_len
            lease.restored = restored
            lease.tokens = list(tokens[: warm.prefix_len])
            report("apc", warm.prefix_len, len(restored))
            return restored, warm.prefix_len
        return take_cold(reason)

    def mark_written(self) -> None:
        """Scope 4: the leased slot's first write (a prefill forward) starts now."""
        lease = self.lease
        if lease is not None and lease.slot is not None:
            lease.written = True

    def admit_working_set(self, charge: int) -> bool:
        """Charge a working-set allocation on the leased slot (e.g. canonical replay)."""
        leased = self.leased_slot
        return self.ensure_room(charge, protect=() if leased is None else (leased,))

    def admit_decode(
        self,
        prompt_cache,
        offset: int,
        capacity: int,
        rows: int,
        *,
        verify_rows: Optional[int] = None,
        drafter: bool = False,
        budget: Optional[int] = None,
    ) -> int:
        """Charge the decode / verify working set before decode starts (scope 5).

        ``rows`` is what one step stages (1 for plain decode, the verify block
        for speculative decoding, MTP included).  The charge comes from the same
        memory plan as the routing charges: any floor growth up to ``capacity``
        plus the step's rows, and the step's workspace at its context (C462:
        the verify block's activations, attention and both heads' logits, and
        for ``verify_rows > 1`` the states every gated-delta layer retains
        until the block commits).  ``drafter`` (an MTP request) adds the
        drafter's own cache: its growth to the request's reach (the last
        prompt step + ``budget``, the resolved generation budget, + one
        block; the capacity when ``budget`` is None), a growth's staging copy
        and its prompt-step forward (``SerialDrafterCache``).
        Room is made in the admission order; when it cannot be, the request is
        refused before the allocation is made.
        """
        from . import apc as _apc

        rows = max(1, int(rows))
        charge = self.manager.memory_plan.serial_bytes(
            prompt_cache, offset, capacity, rows, live=True
        )
        charge += self.step_workspace(
            rows, int(offset) + rows, verify=True, verify_rows=verify_rows
        )
        if drafter and self.drafter is not None:
            # The MTP drafter's own cache (outside the slot and the plan).
            block = rows if verify_rows is None else verify_rows
            charge += self.drafter.request_bytes(offset, capacity, block, budget)
        if not self.admit_working_set(charge):
            raise _apc.APCAdmissionError(
                "Insufficient memory for the serial decode / verify working set"
            )
        return charge


def print_memory_line(request_id: Any, report: dict) -> None:
    print(
        f"SABLE_APC request={request_id} memory "
        f"{json.dumps(report, sort_keys=True, separators=(',', ':'))}",
        file=sys.stderr,
        flush=True,
    )


def print_reset_line(scope: str, result: dict) -> None:
    """One ``SABLE_APC reset=<scope>`` stderr line: a pool teardown's result
    (``status``, and the ``reset`` losses it recorded)."""
    print(
        f"SABLE_APC reset={scope} "
        f"{json.dumps(result, sort_keys=True, separators=(',', ':'))}",
        file=sys.stderr,
        flush=True,
    )


__all__ = [
    "APCDiskRefused",
    "APCSerialConfigError",
    "APCSerialFeasibilityError",
    "APC_BATCHED_ONLY_INPUTS",
    "MemoryWindows",
    "REASON_CODES",
    "SERIAL_CAPACITY_INPUTS",
    "SerialSlotPool",
    "SerialDrafterCache",
    "SerialStepWorkspace",
    "compact_layers",
    "convert_layers",
    "expand_layers",
    "measure_conversion",
    "process_peak_memory",
    "missing_drafter_dimensions",
    "missing_text_dimensions",
    "recurrent_layer_count",
    "serial_drafter_cache",
    "process_peak_memory_gb",
    "serial_step_workspace",
]
