"""Chat records for the serial APC path (fork, M87 stages 1 and 2).

The serial worker keeps one *chat record* per chat: its token ids, ONE KV
backing -- a hot floor (a ``PromptCacheState`` at the full preallocated floor,
writable; up to ``max_hot`` of them) or a compact copy -- and its *rewind
points* (the recurrent state at a boundary, no KV).  A request starts from a
record's retained boundary or one of its points; the chat's own record moves
to the request and is cut there, any other record is copied from its prefix.
Records are dropped whole, least recently used first, under one memory
threshold.  Every conversion runs layer by layer so the transient beyond the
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
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, List, NamedTuple, Optional, Sequence

import mlx.core as mx

from .models.cache import cache_nbytes

logger = logging.getLogger("mlx_vlm.apc")

# ---------------------------------------------------------------------------
# Constants and configuration
# ---------------------------------------------------------------------------

#: Reason codes for a chat leaving the hot or warm state other than by an
#: expansion or a compaction (scope 4).
REASON_CODES = ("evicted", "rewound", "conversion_failed", "abnormal_exit", "reset")

#: A record's fixed total of rewind points (stage 2 scope 1; an internal
#: constant, not a setting).  The capture schedule fills it.
RECORD_POINTS = 8
SERIAL_CAPTURE_BUDGET = RECORD_POINTS

#: The allocator-cache allowance in force during a serial request: MLX's
#: cache limit is lowered to it for the request (``begin_request``), so the
#: allocator cache may hold up to this many bytes at any point of any window.
#: Every admission charges it as resident (C462); it is not slack for a step's
#: workspace, which each admission charges separately (``SerialStepWorkspace``).
#: It must hold what one prefill chunk frees and the next takes again: at 1 GiB
#: a cold 16K prompt of a 27B model was read about 6 % slower than with MLX's
#: own limit, at 2 GiB (and at 4 and 8) as fast (M87 stage 3 part B).
SERIAL_WORKING_SET_RESERVE_BYTES = 2 << 30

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


@dataclass(eq=False)  # held in ``_OPEN_WINDOWS`` by identity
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
    #: The raw peak seen at other requests' edges while this window was open
    #: (stage 2 scope 7: rows of several requests run side by side, and every
    #: edge resets the one MLX peak counter).
    seen: int = 0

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


#: Every window open now, of any request.  An edge folds the raw peak it
#: resets into each of them, so a reset for one request never hides a peak
#: from a window of another that was open at the time (stage 2 scope 7).
#: Weak: a window its request abandoned open is not kept alive by this set.
_OPEN_WINDOWS: "weakref.WeakSet[MemoryWindow]" = weakref.WeakSet()


class MemoryWindows:
    """Contiguous per-request windows; each edge is synchronised and resets the peak.

    Windows of several requests may be open at once (batch rows beside a
    serial request); a window's peak is the highest raw peak any edge read
    while it was open, an upper bound of its own work's peak.
    """

    def __init__(self, request_id: Any = None):
        self.request_id = request_id
        self.windows: List[MemoryWindow] = []
        self.losses: List[dict] = []
        self._open: Optional[MemoryWindow] = None
        #: Why the request is served uncached (stage 2 scope 5), or None.
        self.uncached: Optional[str] = None

    @staticmethod
    def _edge():
        fenced = sync_streams()
        now = float(window_clock())  # after the fence: the edge's work is done
        active = int(mx.get_active_memory())
        cached = int(mx.get_cache_memory())
        raw = reset_window_peak()
        for window in _OPEN_WINDOWS:
            window.seen = max(window.seen, raw)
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
        window.peak = max(raw, window.seen, window.start_active, active)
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
        _OPEN_WINDOWS.discard(window)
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
        _OPEN_WINDOWS.add(self._open)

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

    def record_loss(
        self, boundary: int, reason: str, chat_id: Optional[str] = None
    ) -> None:
        if reason not in REASON_CODES:
            raise ValueError(f"unknown loss reason {reason!r}")
        # Stage 2 (scope 1, "Report"): each loss names the record it is about.
        self.losses.append(
            {"chat_boundary": int(boundary), "reason": reason, "chat_id": chat_id}
        )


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


def pinned_floor_bytes_from_cache(
    prompt_cache: Any, token_count: int, capacity: int
) -> int:
    """The part of one floor on layers whose batch cache keeps the full floor
    for every row (TurboQuant: ``BatchTurboQuantKVCache.extend`` and
    ``filter`` reserve the configured floor again), read per leaf from the
    measured cache; 0 when the layout has none."""
    from .turboquant import BatchTurboQuantKVCache, TurboQuantKVCache

    return sum(
        floor_bytes_from_cache([leaf], token_count, capacity)
        for _, leaf in cache_leaves(prompt_cache)
        if isinstance(leaf, (TurboQuantKVCache, BatchTurboQuantKVCache))
    )


def layer_floor_bytes_from_cache(
    prompt_cache: Any, token_count: int, capacity: int
) -> tuple:
    """(the largest one layer's floor, a top-level cache entry with its nested
    members; per token, the most elements of keys and values one TurboQuant
    layer holds as a joined decode step dequantises them, ``kv_heads *
    (key_dim + value_dim)``) of a layout whose batch engine joins and leaves
    one layer at a time (M87 stage 3: any layout with a TurboQuant layer; its
    other layers, the unquantized last layer and recurrent state, hold at most
    their floor per row there too); (0, 0) for any other layout."""
    from .turboquant import BatchTurboQuantKVCache, TurboQuantKVCache, _map_state

    elements = 0
    for _, leaf in cache_leaves(prompt_cache):
        if isinstance(leaf, (TurboQuantKVCache, BatchTurboQuantKVCache)):
            shapes = []
            _map_state(leaf.keys, lambda a, ndim: shapes.append(a.shape) or a)
            heads = int(shapes[0][1])  # every leaf is (rows, kv_heads, tokens, ...)
            dims = int(leaf.key_codec.dim) + int(leaf.value_codec.dim)
            elements = max(elements, heads * dims)
    if not elements:
        return 0, 0
    layer = max(
        floor_bytes_from_cache([entry], token_count, capacity) for entry in prompt_cache
    )
    return layer, elements


def measure_layer_floor_bytes(model: Any, capacity: int, **cache_options) -> tuple:
    """``layer_floor_bytes_from_cache`` of the served layout (M87 stage 3)."""
    return measure_floor_bytes(
        model, capacity, _size=layer_floor_bytes_from_cache, **cache_options
    )


def packed_tile_from_cache(prompt_cache: Any, *_) -> tuple:
    """(keys, queries) of the largest tile in which a lone row's TurboQuant
    layers are read without the m72 mode (``quantized_attention``), or (0, 0)
    when one of them may take another route: the opt-in decomposed prefill
    (``TQ_FUSED_PREFILL``), a product codec, split or other than 4 bits."""
    from . import turboquant as tq

    keys = queries = 0
    for _, leaf in cache_leaves(prompt_cache):
        if not isinstance(leaf, (tq.TurboQuantKVCache, tq.BatchTurboQuantKVCache)):
            continue
        plain = not getattr(leaf, "_fused_prefill_enabled", True)
        for codec, state in (
            (leaf.key_codec, leaf.keys),
            (leaf.value_codec, leaf.values),
        ):
            plain &= isinstance(codec, tq._TurboQuantMSECodec)
            plain &= isinstance(state, tq.TurboQuantMSEState)
            plain = plain and codec.bits == 4
        if not plain:
            return 0, 0
        keys = max(keys, int(leaf.prefill_key_chunk_size))
        queries = max(queries, int(leaf.prefill_query_block_size))
    return keys, queries


def measure_packed_tile(model: Any, capacity: int, **cache_options) -> tuple:
    """``packed_tile_from_cache`` of the served layout (M87 stage 3)."""
    return measure_floor_bytes(
        model, capacity, _size=packed_tile_from_cache, **cache_options
    )


def measure_pinned_floor_bytes(model: Any, capacity: int, **cache_options) -> int:
    """``pinned_floor_bytes_from_cache`` of the served layout, from the same
    one-token probe as ``measure_floor_bytes``."""
    return measure_floor_bytes(
        model, capacity, _size=pinned_floor_bytes_from_cache, **cache_options
    )


def measure_floor_bytes(
    model: Any, capacity: int, *, _size=floor_bytes_from_cache, **cache_options
) -> int:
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
        return _size(prompt_cache, offset, int(capacity))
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
#: Held per K and V element while a TurboQuant layer is unpacked on the GPU:
#: codes, fp32 values and the cast (measured: 10.0 to 10.1 at 8K to 128K keys).
_UNPACK_BYTES = 11
#: A lone packed row without the m72 mode: its kernel copies the layer's packed
#: state, and MLX encodes later layers (and the next pipelined step) while the
#: GPU still reads the first copy.  MLX waits once more than 10 command buffers
#: run (``MAX_ACTIVE_TASKS``); with the one being filled and one being released
#: at most 12 hold copies (measured: 11.0 to 12.7 of them, 65K to 262K keys).
_BUFFERS_IN_FLIGHT = 12
#: What a command buffer of small copies holds before MLX commits it (50 Mi
#: elements, each packed word counted as read and as copied).
_BUFFER_COPIES = 100 << 20
#: Steps in flight at once: the one awaited and the next, already encoded.
_STEPS_IN_FLIGHT = 2
#: The two-pass kernel's blocks per query head up to so many keys
#: (``turboquant.decode_attention``, doubled for even GQA repeats).
_PASS1_BLOCKS = ((2048, 0), (8192, 128), (32768, 256), (65536, 512))
#: The small arrays of one layer's step (allocation rounding included).
_COPY_SLACK = 1 << 18
#: Two fp32 arrays, scores and probabilities, per attention score.
_WIDE_SCORE_BYTES = 8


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
      p2s).  Packed TQ4 without the m72 mode, read in tiles (``packed_tile``):
      one tile's scores (three fp32 arrays) and unpacked K and V; one row —
      every copy of a layer's packed state MLX has in flight
      (``lone_copies``; the exception to one layer at a time).  Any
      other packed route: K and V unpacked at the context (``_UNPACK_BYTES``
      per element) plus the scores.  Native layers (a packed layout keeps its
      last layer native): the output and two-pass partials, plus the attention
      scores (``score_charge``).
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
    #: Packed TQ4 with no Metal kernels (the CPU): the host fallback.
    packed_host: bool = False
    #: (keys, queries) of one attention tile of a packed layer without the m72
    #: mode (``packed_tile_from_cache``); (0, 0): its route is not known.
    packed_tile: tuple = (0, 0)
    native_score_cap: Optional[int] = None
    #: Bytes held per attention score (``_score_bytes``): scores and
    #: probabilities as two fp32 arrays, unless the served dtype is known.
    score_bytes: int = _WIDE_SCORE_BYTES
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

    def score_charge(self, rows: int, context: int) -> int:
        """The attention scores of one layer (every query head, row and key).

        Under ``fused_v1`` larger ones are forced through the fused kernel, so
        each of the two arrays is capped at that policy's threshold.
        """
        cells = rows * max(context, rows)
        if self.native_score_cap is not None:
            return 2 * min(cells * self.query_heads * 4, int(self.native_score_cap))
        held = cells * self.query_heads * self.score_bytes
        if self.score_bytes < _WIDE_SCORE_BYTES:
            held += cells * 4  # the causal mask, one for all heads
        return held

    @property
    def copies_state(self) -> bool:
        """Whether a row decoding alone takes the route ``lone_copies`` prices."""
        return self.packed and not self.packed_kernel and not self.packed_host

    def lone_copies(self, context: int) -> int:
        """What the copies of the packed state hold while one row decodes by
        the route without the m72 mode: one per attention layer and step in
        flight, at most what MLX's command buffers in flight can hold."""
        heads, kv, dim = self.query_heads, self.kv_heads, self.head_dim
        blocks = next((b for n, b in _PASS1_BLOCKS if context <= n), _MAX_PASS1_BLOCKS)
        # 4-bit K and V (one byte per pair) with their norms, and the partials.
        copy = kv * context * (dim + 8) + heads * blocks * (dim + 2) * 4 + _COPY_SLACK
        held = max(copy, min(copy, _BUFFER_COPIES) + _BUFFER_COPIES)
        layers = max(1, self.layers - self.recurrent_layers)
        return min(_STEPS_IN_FLIGHT * layers * copy, _BUFFERS_IN_FLIGHT * held)

    def attention_bytes(
        self, rows: int, context: int, *, verify: bool = False, joined: bool = False
    ) -> int:
        heads, kv, dim = self.query_heads, self.kv_heads, self.head_dim
        partials = heads * _MAX_PASS1_BLOCKS * (dim + 2) * 4
        output = 2 * rows * heads * dim * 4
        scores = self.score_charge(rows, context)
        native = output + partials + scores
        if not self.packed:
            return native
        single = 2 * kv * min(context, _SINGLE_PASS_MAX) * dim * 2 + partials
        block = min(rows, _MAX_VERIFY_ROWS)
        matrix = heads * block * (-(-context // _VERIFY_BLOCK_TOKENS)) * (dim + 2) * 4
        if self.packed_host:
            # No Metal kernels: the codec scores and sums on the host, holding
            # per K and V element the unpacked codes (uint32), their int32
            # cast, the fp32 codebook values and their product (measured
            # 9.5-13.3 bytes per element on the CPU, fix round 2).
            packed = 2 * kv * max(context, rows) * dim * 16 + output + scores
        elif not self.packed_kernel and all(self.packed_tile) and not joined:
            keys, queries = self.packed_tile
            if rows == 1:
                packed = self.lone_copies(context)
            else:
                keys, queries = min(keys, context), min(queries, rows)
                packed = 3 * heads * queries * keys * 4 + output
                packed += 2 * kv * keys * dim * _UNPACK_BYTES
        elif not self.packed_kernel:
            # Dequantised: K and V unpacked at the full context.  A joined row
            # takes it, whatever a lone one does.
            packed = 2 * kv * max(context, rows) * dim * _UNPACK_BYTES + output + scores
            if rows == 1 and not joined:  # which route it takes is not known
                packed = max(packed, self.lone_copies(context))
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
        joined: bool = False,
    ) -> int:
        """One step of ``rows`` query tokens attending to ``context`` keys
        (``verify``: a decode / verify step, else a prefill chunk).

        ``verify_rows`` is the verify block's token count when it differs from
        the rows staged (an MTP block stages a wider KV buffer than it
        verifies); unset, a verify step's block is ``rows``.  ``joined``: the
        row decodes in a batch with others (padded, so read unpacked).
        """
        rows = max(1, int(rows))
        context = max(rows, int(context))
        retained = 0
        if verify:
            retained = self.retained_bytes(rows if verify_rows is None else verify_rows)
        return int(
            self.token_bytes(rows, verify=verify)
            + self.attention_bytes(rows, context, verify=verify, joined=joined)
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
        """The larger of one prefill chunk and one token decoded alone, both
        at the full capacity (the after-load check)."""
        return max(
            self.prefill_bytes(self.capacity, self.capacity),
            self.step_bytes(1, self.capacity, verify=True),
        )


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


def _score_bytes(model: Any) -> int:
    """Bytes one attention score holds while a step of ``model`` runs.

    MLX computes the scores in the activations' dtype and the softmax takes
    over their buffer, so a model that computes in fp16 / bf16 holds one array
    of 2 bytes a score (measured).  The dtype is read from the text model's
    tensors that set it: every normalisation weight and every quantised
    layer's scales.  All of them must be 2 bytes wide; otherwise, or when none
    can be read, both arrays count as fp32.
    """
    from mlx.utils import tree_flatten

    text = getattr(model, "language_model", None) or model
    parameters = getattr(text, "parameters", None)
    if not callable(parameters):
        return _WIDE_SCORE_BYTES
    widths = set()
    for name, leaf in tree_flatten(parameters()):
        owner, _, leaf_name = name.rpartition(".")
        sets_dtype = leaf_name == "scales" or (
            leaf_name == "weight" and "norm" in owner.rpartition(".")[2]
        )
        if sets_dtype and mx.issubdtype(leaf.dtype, mx.floating):
            widths.add(leaf.dtype.size)
    return 2 if widths == {2} else _WIDE_SCORE_BYTES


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
    host_kernels: bool = False,
    packed_tile: tuple = (0, 0),
) -> Optional[SerialStepWorkspace]:
    """The step workspace bound of the served model, or None when its config
    lacks a ``WORKSPACE_TEXT_DIMENSIONS`` entry (the served path refuses that
    at load; a pool built directly with ``workspace=None`` charges none).

    ``host_kernels``: TurboQuant's Metal kernels do not run (the engine says
    so), so a packed layout's decode attention takes the host fallback.
    ``packed_tile``: ``measure_packed_tile`` of the served layout."""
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
    host = packed and bool(host_kernels)
    # Native layers compute their scores in the activations' dtype; a packed
    # route that is not known, affine KV and the host codec may not.
    known = all(packed_tile) if packed else not bits
    narrow = known and not host and policy != "fused_v1"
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
        packed_host=host,
        packed_tile=tuple(packed_tile),
        native_score_cap=_FUSED_V1_SCORE_BYTES if policy == "fused_v1" else None,
        score_bytes=_score_bytes(model) if narrow else _WIDE_SCORE_BYTES,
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
# Rewind points (M87 stage 2, scope 1)
# ---------------------------------------------------------------------------

#: The retained states the legacy ring keeps at its default size
#: (``snapshot.DEFAULT_RING_SIZE``); a record keeps as many.
RETAINED_POINTS = 3
#: What a point was captured as.  ``prompt_end`` is a request's guarded prompt
#: end or its retention boundary; ``retained`` a finished turn's boundary.
POINT_KINDS = ("retained", "anchor", "prompt_end", "divergence", "interval")
#: The kinds a turn that did not finish may end at (scope 1).
_END_KINDS = frozenset(("prompt_end", "retained"))
#: Optional points (scope 1): taken where the prefill stops anyway, and only
#: when room is there without dropping a record.
_OPTIONAL_KINDS = frozenset(("interval", "divergence"))


def cache_leaves(cache: Any, path: str = ""):
    """``(path, leaf)`` for every leaf cache, ``CacheList`` members included."""
    from .models.cache import CacheList

    if isinstance(cache, (list, tuple)):
        for i, sub in enumerate(cache):
            yield from cache_leaves(sub, f"{path}[{i}]")
    elif isinstance(cache, CacheList):
        for i, sub in enumerate(cache.caches):
            yield from cache_leaves(sub, f"{path}.caches[{i}]")
    else:
        yield path, cache


def _trimmable(leaf: Any) -> bool:
    check = getattr(leaf, "is_trimmable", None)
    return callable(check) and bool(check())


def _recurrent(leaf: Any) -> bool:
    from .models.cache import ArraysCache

    return isinstance(leaf, ArraysCache)


def needs_points(layers: Any) -> bool:
    """Whether cutting ``layers`` needs a rewind point (a non-trimmable leaf)."""
    return any(not _trimmable(leaf) for _, leaf in cache_leaves(layers))


def cuttable(layers: Any) -> bool:
    """Every leaf is cut by its own ``trim`` or restored from a point (A1).

    Other non-trimmable leaves (a wrapped sliding window) are not covered by
    A1: such a record is used only at its retained boundary.
    """
    return all(_trimmable(leaf) or _recurrent(leaf) for _, leaf in cache_leaves(layers))


def _copy_tree(obj: Any, memo: dict) -> Any:
    """New Python objects all the way down and a new buffer for every array,
    so nothing a later step writes in place is aliased (A1).  The memo holds
    the original so its id cannot be reused by a temporary."""
    from .apc import _copy_mlx_array

    key = id(obj)
    hit = memo.get(key)
    if hit is not None and hit[0] is obj:
        return hit[1]
    if isinstance(obj, mx.array):
        out = _copy_mlx_array(obj)
    elif isinstance(obj, tuple) and hasattr(obj, "_fields"):
        out = type(obj)(*(_copy_tree(o, memo) for o in obj))
    elif isinstance(obj, (tuple, list)):
        out = type(obj)(_copy_tree(o, memo) for o in obj)
    elif isinstance(obj, dict):
        out = {k: _copy_tree(v, memo) for k, v in obj.items()}
    elif hasattr(obj, "__dict__") and not isinstance(obj, type) and not callable(obj):
        out = type(obj).__new__(type(obj))
        memo[key] = (obj, out)
        for name, value in vars(obj).items():
            out.__dict__[name] = _copy_tree(value, memo)
        return out
    else:
        out = obj
    memo[key] = (obj, out)
    return out


def _tree_arrays(obj: Any, out: Optional[list] = None) -> list:
    out = [] if out is None else out
    if isinstance(obj, mx.array):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _tree_arrays(item, out)
    elif isinstance(obj, dict):
        for item in obj.values():
            _tree_arrays(item, out)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type) and not callable(obj):
        _tree_arrays(vars(obj), out)
    return out


@dataclass(eq=False)
class RewindPoint:
    """A boundary plus what a layer cannot get back by cutting its KV: every
    non-trimmable leaf's whole state and metadata, nested leaves included.
    It holds no KV; without recurrent leaves it holds nothing.  Immutable
    once made, so records made from a prefix share it."""

    boundary: int
    states: dict = field(default_factory=dict)  # leaf path -> leaf __dict__ copy
    types: dict = field(default_factory=dict)  # leaf path -> class name
    nbytes: int = 0
    kinds: frozenset = frozenset()
    #: The last request that started from this boundary of another record (a
    #: root's use, scope 4).
    used: int = 0


def capture_point(layers: Any, boundary: int, kind) -> RewindPoint:
    """Capture the rewind point of ``layers`` at ``boundary`` (their offset);
    ``kind`` is one kind or several."""
    kinds = frozenset((kind,) if isinstance(kind, str) else kind)
    if not kinds or not kinds <= set(POINT_KINDS):
        raise ValueError(f"unknown rewind point kind {kind!r}")
    states, types = {}, {}
    for path, leaf in cache_leaves(layers):
        if _trimmable(leaf):
            continue
        if not _recurrent(leaf):
            raise ConversionError(f"{path}: {type(leaf).__name__} cannot be rewound")
        states[path] = _copy_tree(dict(vars(leaf)), {})
        types[path] = type(leaf).__name__
    arrays = _tree_arrays(states)
    if arrays:
        mx.eval(arrays)
    return RewindPoint(
        int(boundary), states, types, sum(int(a.nbytes) for a in arrays), kinds
    )


def cut_layers(layers: Any, boundary: int, point: Optional[RewindPoint], *, path=""):
    """Cut ``layers`` in place to ``boundary``: every trimmable leaf by its own
    ``trim``, every recurrent leaf from ``point`` (A1: the result is the
    checkpoint the same run would have stored at ``boundary``).  ``path`` is
    the leaf-path prefix of a single layer (``"[i]"``).  Raises
    ``ConversionError`` when a leaf cannot be cut there."""
    restored = []
    for name, leaf in cache_leaves(layers, path):
        if _trimmable(leaf):
            current = int(leaf.offset)
            if current < boundary:
                raise ConversionError(f"{name}: offset {current} below {boundary}")
            if current > boundary:
                leaf.trim(current - boundary)
            if int(leaf.offset) != boundary:
                raise ConversionError(f"{name}: trim left offset {leaf.offset}")
            continue
        if (
            point is None
            or point.boundary != boundary
            or name not in point.states
            or point.types[name] != type(leaf).__name__
        ):
            raise ConversionError(f"{name}: no rewind state at {boundary}")
        state = _copy_tree(point.states[name], {})
        leaf.__dict__.clear()
        leaf.__dict__.update(state)
        restored.append(state)
    arrays = _tree_arrays(restored)
    if arrays:
        mx.eval(arrays)


def prefix_layers(
    layers: List[Any],
    boundary: int,
    point: Optional[RewindPoint],
    *,
    capacity: Optional[int] = None,
    compact: bool = False,
    kind: str = "restore",
    windows: Optional[MemoryWindows] = None,
) -> List[Any]:
    """A new cache of the first ``boundary`` positions of ``layers`` (scope 2:
    a floor at ``capacity``, or a ``compact`` copy), layer by layer; the
    source is not changed.  Each layer is cloned, cut (``cut_layers``) and,
    for a compact copy of a longer source, compacted again so only the used
    rows stay -- never by way of a full-length floor."""
    from . import apc as _apc

    longer = _apc.serial_cache_boundary(layers) > boundary
    clone_layer = _clone_layer(capacity, compact)
    index = iter(range(len(layers)))

    def clone(layer, targets):
        i = next(index)
        copied = clone_layer(layer, targets)
        if copied is None or not longer:
            return copied
        if targets:
            mx.eval(targets)
            targets.clear()
        cut_layers(copied, boundary, point, path=f"[{i}]")
        return clone_layer(copied, targets) if compact else copied

    return convert_layers(
        list(layers), clone, release=False, kind=kind, windows=windows
    )


def kept_points(points: dict, boundary: int, roots=()) -> dict:
    """The points a record of ``boundary`` keeps (scope 1): the legacy
    cache's boundaries -- the last ``RETAINED_POINTS`` retained states, the
    latest anchor and prompt end -- then the latest divergence, then interval
    points newest first up to ``RECORD_POINTS``.  Points at ``roots`` stay
    too: without them a root is not materialised (scope 3)."""
    below = [p for b, p in points.items() if b <= boundary]
    keep: dict = {}
    retained = sorted((p for p in below if "retained" in p.kinds), key=_at)
    for p in retained[-RETAINED_POINTS:]:
        keep[p.boundary] = p
    for kind in ("anchor", "prompt_end", "divergence"):
        latest = max((p for p in below if kind in p.kinds), key=_at, default=None)
        if latest is not None:
            keep[latest.boundary] = latest
    for p in below:
        if p.boundary in roots:
            keep[p.boundary] = p
    for p in sorted(below, key=_at, reverse=True):
        if len(keep) >= RECORD_POINTS:
            break
        keep.setdefault(p.boundary, p)
    return dict(sorted(keep.items()))


def _at(point: RewindPoint) -> int:
    return point.boundary


# ---------------------------------------------------------------------------
# Media identity, per boundary (M87 stage 2, scope 5)
# ---------------------------------------------------------------------------

#: Arrays that describe the text, not media: ids, masks and positions.
STRUCTURE_INPUTS = frozenset(
    """input_ids attention_mask mask token_type_ids mm_token_type_ids
    images_seq_mask position_ids rope_deltas""".split()
)
#: What a forward pass reads for each kind of media, by the processor's names
#: (Inkling's ``audio_input_ids`` with its mask included).  An array that is
#: in neither list makes a request uncached (``media_items``).
MEDIA_INPUTS = {
    "image": frozenset("""pixel_values image_grid_thw image_sizes pixel_attention_mask
        spatial_shapes""".split()),
    "video": frozenset("pixel_values_videos video_grid_thw second_per_grid_ts".split()),
    "audio": frozenset("""input_features feature_attention_mask input_features_mask
        audio_input_ids audio_input_ids_mask""".split()),
}
#: The config names of each kind's placeholder ids.
MEDIA_TOKENS = {
    "image": ("image_token_id", "image_token_index"),
    "video": ("video_token_id", "video_token_index", "video_context_token_id"),
    "audio": (
        "audio_token_id",
        "audio_token_index",
        "audio_out_token_id",
        "sound_context_token_id",
    ),
}
#: A packed array whose item rows are its grid's products.
_GRID_OF = {"pixel_values": "image_grid_thw", "pixel_values_videos": "video_grid_thw"}


class MediaItem(NamedTuple):
    """One medium of a request, in positions: its placeholders' half-open
    span and the digest of everything the forward pass reads for it."""

    kind: str
    start: int
    end: int
    digest: int


def _item_rows(present: dict, n: int) -> Optional[List[dict]]:
    """Each of ``n`` items' own rows of every array, or None when an array
    cannot be split by item with certainty."""
    items: List[dict] = [{} for _ in range(n)]
    for name, value in present.items():
        grid = present.get(_GRID_OF.get(name, ""))
        if grid is not None:
            sizes = [math.prod(int(v) for v in row) for row in grid.tolist()]
            if len(sizes) != n or sum(sizes) != int(value.shape[0]):
                return None
            starts = [sum(sizes[:i]) for i in range(n)]
            parts = [value[s : s + k] for s, k in zip(starts, sizes)]
        elif name in _GRID_OF:
            return None  # packed rows without their grid
        elif isinstance(value, (list, tuple)) and len(value) == n:
            parts = list(value)
        elif getattr(value, "shape", None) and int(value.shape[0]) == n:
            parts = [value[i : i + 1] for i in range(n)]
        else:
            return None
        for item, part in zip(items, parts):
            item[name] = part
    return items


def _digest(kind: str, arrays: dict, timing, length: int) -> int:
    from . import apc as _apc

    parts = [_apc._hash_payload(kind) or 0, int(length)]
    for name in sorted(arrays):
        parts += [_apc._hash_payload(name) or 0, _apc._hash_payload(arrays[name]) or 0]
    if timing:
        parts.append(_apc._hash_payload(list(timing)) or 0)
    return _apc._stable_int_hash(*parts)


def media_items(config: Any, ids: Sequence[int], inputs: dict):
    """``(items, reason)``: the request's media in positions, or the reason it
    is served uncached (scope 5).

    Each kind's placeholder spans are its items when every array of the kind
    splits into one part per span (a packed array by its grid); otherwise all
    media of the kind are one item from its first placeholder to its last --
    less reuse, never a wrong match.  Placeholders without media are an item
    too (of nothing), so they match only the same.  Video timing counts for
    every video item.  An input neither known media nor known structure, or
    media without a placeholder, makes the request uncached.  ``inputs`` is
    what the processor returned: a plain list or a number counts like an array.
    """
    from . import apc as _apc

    arrays = {
        name: value
        for name, value in inputs.items()
        if value is not None
        and not (isinstance(value, (str, list, tuple)) and not value)
        # The clips' timing as a list is read below, for every video item.
        and (name != "second_per_grid_ts" or _apc.is_array_payload(value))
    }
    known = set(STRUCTURE_INPUTS).union(*MEDIA_INPUTS.values())
    unknown = sorted(set(arrays) - known)
    if unknown:
        return (), f"unknown_input:{unknown[0]}"
    items: List[MediaItem] = []
    for kind, names in MEDIA_INPUTS.items():
        token_ids = {
            int(getattr(config, attr))
            for attr in MEDIA_TOKENS[kind]
            if getattr(config, attr, None) is not None
        }
        present = {name: arrays[name] for name in sorted(names & set(arrays))}
        spans = _apc.media_token_spans(ids, token_ids)
        if present and not spans:
            return (), f"{kind}_without_placeholder"
        if not spans:
            continue
        timing = _apc.video_timing_key(inputs) if kind == "video" else ()
        rows = _item_rows(present, len(spans)) if len(spans) > 1 else None
        if rows is None:
            start, end = spans[0][0], spans[-1][1]
            items.append(
                MediaItem(kind, start, end, _digest(kind, present, timing, end - start))
            )
            continue
        for (start, end), own in zip(spans, rows):
            items.append(
                MediaItem(kind, start, end, _digest(kind, own, timing, end - start))
            )
    starts = sorted(items, key=lambda m: m.start)
    for a, b in zip(starts, starts[1:]):
        if b.start < a.end:  # kinds share a placeholder id: no certain split
            return (), "overlapping_media"
    return tuple(starts), None


def media_below(items: Sequence[MediaItem], boundary: int) -> Optional[tuple]:
    """The media wholly below ``boundary``, in order; None when one starts
    below it and ends above it (no boundary inside a medium is usable)."""
    below = []
    for item in items:
        if item.start < boundary:
            if item.end > boundary:
                return None
            below.append(item)
    return tuple(below)


# ---------------------------------------------------------------------------
# Chat records (M87 stage 2, scopes 1-4 and 6)
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class ChatRecord:
    """One chat's token ids, ONE KV backing and its rewind points (scope 1).

    The backing is either a hot floor (``state.cache``: a writable
    ``PromptCacheState`` at the full preallocated floor, labelled by
    ``state.token_ids``) or a compact copy (``compact``, labelled by
    ``label``).  ``points`` are keyed by boundary and immutable; records made
    from this one's prefix share them.  ``chat_id`` is the id the record was
    stored under (None: a chat without one, an old branch or a root);
    ``roots`` the boundaries it shares with records made from it or it from
    them (scope 3); ``last_used`` its recency in the drop order (scope 4).
    """

    state: Any = None
    last_used: int = 0
    label: tuple = ()
    extra_hash: Optional[int] = None
    compact: Optional[List[Any]] = None
    points: dict = field(default_factory=dict)
    chat_id: Optional[str] = None
    superseded: bool = False
    root: bool = False
    roots: set = field(default_factory=set)
    #: The whole old record kept on an edit (scope 2), until a request
    #: continues it.
    branch: bool = False
    #: Its media (``MediaItem``s wholly below its boundary), asked per
    #: boundary like its tokens (scope 5).
    media: tuple = ()

    @property
    def kind(self) -> str:
        """The report's kind (scope 1): ``root``, ``branch`` (an old branch or
        a superseded record) or ``chat`` (a chat's current record)."""
        if self.root:
            return "root"
        if self.branch or self.superseded:
            return "branch"
        return "chat"

    @property
    def hot(self) -> bool:
        return self.state is not None and self.state.cache is not None

    @property
    def tokens(self) -> tuple:
        if self.hot:
            return tuple(self.state.token_ids or ())
        return self.label

    @property
    def boundary(self) -> int:
        if self.hot:
            return len(self.state.token_ids or ())
        return len(self.label)

    @property
    def layers(self) -> Optional[List[Any]]:
        return self.state.cache if self.hot else self.compact

    def kv_bytes(self) -> int:
        return cache_nbytes(self.layers)

    def point_bytes(self) -> int:
        return sum(p.nbytes for p in self.points.values())

    def nbytes(self) -> int:
        return self.kv_bytes() + self.point_bytes()

    def prompt_end(self) -> int:
        """The latest prompt end (or retained state) it has a point at; its
        boundary when it has none."""
        ends = [b for b, p in self.points.items() if p.kinds & _END_KINDS]
        return max(ends, default=self.boundary)


def kv_backings(records: Sequence[ChatRecord]) -> int:
    """How many of ``records`` have KV buffers of their own.  Counted by the
    buffers, so two records that share one, in whatever lists, are one."""
    seen, count = set(), 0
    for record in records:
        buffers = {
            id(array)
            for _, leaf in cache_leaves(record.layers)
            for name in ("keys", "values")
            for array in _tree_arrays(getattr(leaf, name, None))
        }
        count += seen.isdisjoint(buffers)
        seen |= buffers
    return count


@dataclass
class SerialLease:
    """What one request holds: the record it writes (``slot``) and how it got it."""

    slot: Optional[ChatRecord] = None
    route: Optional[str] = None
    boundary: int = 0
    written: bool = False
    #: Cancelled, failed or zero-token after the first write (scope 1).
    unfinished: bool = False
    #: ``slot`` is the chat's own record, moved to the request (scope 2).
    moved: bool = False
    #: A floor built for ``slot`` and not yet written.
    restored: Optional[List[Any]] = None
    tokens: Optional[List[int]] = None
    extra_hash: Optional[int] = None
    chat_id: Optional[str] = None
    #: The other record the request copies from (never dropped while leased).
    source: Optional[ChatRecord] = None
    #: The chat's own record kept whole as the old branch (scope 2).
    branch: Optional[ChatRecord] = None
    origin: int = 0  # the moved record's boundary when it was taken (0: none)
    #: The cache the request writes (its floor; a cold one from its first
    #: capture): what an unfinished turn is cut back from.
    cache: Optional[List[Any]] = None
    #: The request's media items (scope 5) and, when it is served uncached,
    #: why: it is then cold, captures nothing and leaves nothing.
    media: tuple = ()
    uncached: Optional[str] = None


@dataclass
class _Candidate:
    record: ChatRecord
    boundary: int

    def key(self):
        record = self.record
        return (
            -self.boundary,
            0 if record.hot else 1,
            0 if self.boundary >= record.boundary else 1,  # keeps its tail
            -record.last_used,
        )


_CANCELLED = object()


def _shared_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


class SerialSlotPool:
    """Chat records under one memory threshold, up to ``max_hot`` of them hot.

    All methods run on the GPU thread.  The pool owns its records; the
    manager's warm store is not used on the serial path.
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
        pinned_floor_bytes: int = 0,
    ):
        self.manager = manager
        #: The part of ``floor_bytes`` on layers whose batch cache keeps the
        #: full floor for every row (``pinned_floor_bytes``, stage 2 scope 7).
        self.pinned_floor_bytes = int(pinned_floor_bytes or 0)
        #: Where the batch engine joins and leaves layer by layer and the floor
        #: is the whole context (M87 stage 3; 0: not): the largest one layer's
        #: floor, and the elements per token a joined decode step dequantises
        #: per TurboQuant layer (``layer_floor_bytes_from_cache``).
        self.layer_floor_bytes = self.decode_kv_elements = 0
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
        # The routed request's prefill (capacity, chunk, total tokens): a
        # capture inside it charges the rest of the prefill.
        self._prefill_plan: Optional[tuple] = None
        self.records: List[ChatRecord] = []
        self.lease: Optional[SerialLease] = None
        self.windows: Optional[MemoryWindows] = None
        self.log: List[dict] = []
        self._tick = 0
        # The routed request's cancel check while it makes room (scope 4).
        self._cancel_check: Optional[Callable[[], bool]] = None
        self._saved_cache_limit: Optional[int] = None
        #: Windows of requests outside the pool, from their admission to their
        #: report (stage 2 scope 7): the allocator-cache limit is held for them.
        self.outside: List[MemoryWindows] = []
        # Stage 2 scope 7: the charges of work outside the pool (``WorkerAdmission``).
        self.admission: Optional["WorkerAdmission"] = None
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
        allowance: what compact records can hold beside one hot floor."""
        return max(
            0,
            self.limit_bytes
            - self.baseline_bytes
            - self.floor_bytes
            - self.reserve_bytes,
        )

    def pending(self) -> int:
        """What admitted work outside the pool can still add (stage 2 scope 7)."""
        return 0 if self.admission is None else self.admission.outstanding()

    def fits(self, charge: int) -> bool:
        """Resident + pending + ``charge`` + the allocator-cache allowance <= threshold.

        ``charge`` is the step's allocation and its transient workspace, so
        the window's active peak plus the cache allowance stays within the
        threshold (the windows' total-resident bound, C462).  ``pending`` is
        the part of running batch rows' charges they have not allocated yet.
        """
        need = self.resident() + self.pending() + max(0, int(charge))
        return need + self.reserve_bytes <= self.limit_bytes

    def step_workspace(
        self,
        rows: int,
        context: int,
        *,
        verify: bool = False,
        verify_rows: Optional[int] = None,
        joined: bool = False,
    ) -> int:
        """Upper bound of one step's transient workspace (0 without a bound)."""
        if self.workspace is None:
            return 0
        options = {} if verify_rows is None else {"verify_rows": int(verify_rows)}
        if joined:
            options["joined"] = True
        return int(self.workspace.step_bytes(rows, context, verify=verify, **options))

    def prefill_workspace(
        self, suffix: int, context: int, chunk: Optional[int] = None
    ) -> int:
        """Upper bound of a prefill chunk's workspace (0 without a bound)."""
        if self.workspace is None or suffix <= 0:
            return 0
        return int(self.workspace.prefill_bytes(suffix, context, chunk))

    def capture_charge(self, size: int, prompt_cache: Any, boundary: int) -> int:
        """The charge of a rewind point of ``size`` bytes captured at ``boundary``.

        The copy and its transient (``2 * size``) while the copy runs;
        afterwards the point stays resident while the rest of the request's
        prefill runs (its next chunk's KV and floor growth plus its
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

    def record_loss(
        self, boundary: int, reason: str, chat_id: Optional[str] = None
    ) -> dict:
        entry = {"chat_boundary": int(boundary), "reason": reason, "chat_id": chat_id}
        self.log.append(entry)
        del self.log[:-256]
        if self.windows is not None:
            self.windows.record_loss(boundary, reason, chat_id)
        return dict(entry)

    def _cancelled(self) -> bool:
        check = self._cancel_check
        return bool(check is not None and check())

    # -- views ---------------------------------------------------------------
    @property
    def leased_slot(self) -> Optional[ChatRecord]:
        return None if self.lease is None else self.lease.slot

    @property
    def slots(self) -> List[ChatRecord]:
        """The hot records (read-only view)."""
        return [r for r in self.records if r.hot]

    def mru_state(self):
        hot = self.slots
        if not hot:
            return None
        return max(hot, key=lambda r: r.last_used).state

    def hot_count(self) -> int:
        return sum(1 for r in self.records if r.hot)

    def _in_use(self) -> set:
        """Records the running request holds: never dropped or converted."""
        lease = self.lease
        if lease is None:
            return set()
        return {id(r) for r in (lease.slot, lease.source) if r is not None}

    def idle_records(self, protect=()) -> List[ChatRecord]:
        """Records no request holds, least recently used first."""
        held = self._in_use() | {id(r) for r in protect}
        return sorted(
            (r for r in self.records if id(r) not in held and r.layers is not None),
            key=lambda r: r.last_used,
        )

    def snapshot(self) -> dict:
        held = [r for r in self.records if r.layers is not None]
        hot = [r for r in held if r.hot]
        points = {id(p): p.nbytes for r in self.records for p in r.points.values()}
        return {
            "hot_count": len(hot),
            "hot_bytes": sum(r.kv_bytes() for r in hot),
            "warm_parked_bytes": sum(r.kv_bytes() for r in held if not r.hot),
            # Stage 2: the interior checkpoints are rewind points (no KV), and
            # no record's KV duplicates another's (scope 1).
            "warm_interior_bytes": sum(points.values()),
            "duplicate_bytes": 0,
            "record_count": len(held),
            "kv_backings": kv_backings(held),
            # Scope 1, "Report": what the pool holds after the request.
            "records": [
                {"chat_id": r.chat_id, "kind": r.kind, "tokens": r.boundary}
                for r in held
            ],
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
        uncached = getattr(windows, "uncached", None)
        return {
            "windows": [w.as_dict() for w in windows.windows],
            "window_count": len(windows.windows),  # C465
            **self.snapshot(),
            "losses": list(windows.losses),
            # Stage 2 scope 5: why a request with media was served uncached.
            **({"uncached": uncached} if uncached else {}),
        }

    # -- conversions -----------------------------------------------------------
    def _new_state(self):
        state = self.state_factory()
        # The record's points replace the session ring on the serial path.
        state.snapshot_ring = None
        return state

    def _convert(self, kind: str, run: Callable[[], Any], boundary: int):
        """Run one conversion in its own window; None when it raised."""
        windows = self.windows
        resume = None
        if windows is not None:
            # The interrupted window (admission, prefill, decode, retire)
            # resumes after the conversion.
            resume = windows.current_kind or "admission"
            windows.begin(kind)
        try:
            return run()
        except Exception as error:
            logger.warning(
                "Serial APC %s failed at boundary %d: %s", kind, boundary, error
            )
            if windows is not None:
                windows.mark("failed", "conversion_failed")
            return None
        finally:
            mx.clear_cache()
            if windows is not None:
                windows.begin(resume)

    def _forget(self, record: ChatRecord) -> None:
        if record in self.records:
            self.records.remove(record)
        if record.state is not None:
            record.state.clear()
        record.compact = None
        # Its points go with it (a record that shares one keeps it), so what
        # it held alone is free before the next decision; a new dict, not a
        # clear: a branch or copy holds its own.
        record.points, record.roots = {}, set()

    def _drop(self, record: ChatRecord, reason: str, *, charge: int = 0) -> None:
        """Drop a whole record (its points with it), leaving its root behind."""
        self._leave_root(record, charge=charge)
        boundary, chat_id = record.boundary, record.chat_id
        self._forget(record)
        self.record_loss(boundary, reason, chat_id)
        mx.clear_cache()

    def _compact_plan(self, record: ChatRecord):
        """``(compact bytes, staging layer, current KV bytes)`` of compacting a
        hot record at its boundary."""
        from .apc_adapters import cache_memory_components
        from .apc_coordinator import PrefillMemoryPlan

        boundary = record.boundary
        compact = PrefillMemoryPlan().serial_snapshot_bytes(record.layers, boundary)
        components = cache_memory_components(record.layers, boundary)
        stage = max(
            (
                c.footprint(boundary) if c.window_size is None else c.source_bytes
                for c in components
            ),
            default=0,
        )
        return compact, stage, record.kv_bytes()

    def _valid(self, record: ChatRecord) -> bool:
        from . import apc as _apc

        layers = record.layers
        return bool(layers) and _apc.serial_cache_boundary(layers) == record.boundary

    def _compacted(self, record: ChatRecord, *, release: bool):
        """Compact a hot record at its boundary (scope 3 of stage 1).

        ``release``: the record itself becomes compact, its floor released
        layer by layer (it keeps its points and recency); False when the
        conversion raised, and the chat is then dropped (``conversion_failed``).
        Without ``release``: a new compact record of the whole chat, a chat of
        its own (the old branch, scope 2), or None; the record is unchanged.
        """
        boundary, tokens = record.boundary, record.tokens
        if not self._valid(record):
            if release:
                self._drop(record, "conversion_failed")
            return False if release else None
        if release:
            layers, record.state = record.state.cache, None
            record.label, record.compact = tokens, None
        else:
            layers = list(record.state.cache)
        compacted = self._convert(
            "compact",
            lambda: compact_layers(layers, release=release, windows=self.windows),
            boundary,
        )
        del layers
        if compacted is None:
            if release:
                self._forget(record)
                self.record_loss(boundary, "conversion_failed", record.chat_id)
            return False if release else None
        if release:
            record.compact = compacted
            return True
        branch = ChatRecord(
            label=tokens,
            extra_hash=record.extra_hash,
            media=record.media,
            compact=compacted,
            points=dict(record.points),
            roots=set(record.roots),
            last_used=record.last_used,  # a compaction does not renew recency
            branch=True,
        )
        self.records.append(branch)
        return branch

    def _holds(
        self, record: ChatRecord, boundary: int, prefix: tuple, media=()
    ) -> bool:
        below = media_below(record.media, boundary)
        return (
            record.layers is not None
            and record.boundary >= boundary
            and (boundary in record.points or boundary == record.boundary)
            and record.tokens[:boundary] == prefix
            and below is not None
            and below == media_below(media, boundary)
        )

    def _leave_root(self, record: ChatRecord, *, below=None, charge=0) -> None:
        """Scope 3: when ``record`` is dropped (or cut below ``below``) and it
        is the last record holding a materialised root, the root stays as a
        compact record, if it fits without dropping another chat and beside
        ``charge`` (the room being made, or the request's admitted charge on
        a cut): it never makes a request fail that fits without it.  Ranked like a chat
        from then on, at the root's last use: leaving it renews nothing."""
        from .apc_adapters import cache_memory_components

        if record.layers is None or not cuttable(record.layers):
            return
        tokens = record.tokens
        unheld = [
            r
            for r in record.roots
            if r in record.points
            and r < record.boundary
            and (below is None or r > below)
            and media_below(record.media, r) is not None
            and not any(
                self._holds(other, r, tokens[:r], record.media)
                for other in self.records
                if other is not record
            )
        ]
        if not unheld:
            return
        boundary = max(unheld)
        point = record.points[boundary]
        components = cache_memory_components(record.layers, boundary)
        size = sum(c.source_bytes for c in components)
        cost = size + max((c.source_bytes for c in components), default=0)
        # Two conditions: the conversion fits while ``record`` is still
        # there, and the root plus ``charge`` (the room being made, or a
        # request's charge already admitted) fit once what ``record`` gives
        # is gone.  A cut gives nothing; a drop gives its KV and the points
        # it alone holds that the root does not keep.
        freed = 0
        if below is None:
            others = list(self.records)
            lease = self.lease
            if lease is not None:
                others += [r for r in (lease.slot, lease.source) if r is not None]
            shared = {
                id(p) for r in others if r is not record for p in r.points.values()
            }
            freed = record.kv_bytes() + sum(
                p.nbytes
                for b, p in record.points.items()
                if b > boundary and id(p) not in shared
            )
        mx.clear_cache()
        if not self.fits(cost):
            return
        after = self.resident() + self.pending() + size + max(0, int(charge)) - freed
        if after + self.reserve_bytes > self.limit_bytes:
            return
        layers = self._convert(
            "compact",
            lambda: prefix_layers(
                record.layers,
                boundary,
                point,
                compact=True,
                kind="compact",
                windows=self.windows,
            ),
            boundary,
        )
        if layers is None:
            return
        self.records.append(
            ChatRecord(
                label=tokens[:boundary],
                extra_hash=record.extra_hash,
                media=media_below(record.media, boundary),
                compact=layers,
                points={b: p for b, p in record.points.items() if b <= boundary},
                root=True,
                roots={r for r in record.roots if r < boundary},
                last_used=point.used,
            )
        )

    # -- the drop order (scope 4) ------------------------------------------
    def _own_old(self, record: ChatRecord) -> bool:
        """The requesting chat's own old record: dropped only last of all."""
        lease = self.lease
        return (
            lease is not None
            and lease.chat_id is not None
            and record.chat_id == lease.chat_id
        )

    def _drop_order(self, protect=(), older_than=None) -> List[ChatRecord]:
        """(d): whole records, least recently used first, hot or compact: old
        branches kept after an edit first, however recent, then chats and
        roots alike; the requesting chat's own old record last."""
        order = [
            r
            for r in self.idle_records(protect)
            if older_than is None or r.branch or r.last_used < older_than
        ]
        return sorted(
            order, key=lambda r: (self._own_old(r), not r.branch, r.last_used)
        )

    def _room_feasible(self, charge, protect, older_than, drops) -> bool:
        need = self.resident() + self.pending() + max(0, int(charge))
        reclaimable = self.reclaimable(protect, older_than, drops)
        return need - reclaimable + self.reserve_bytes <= self.limit_bytes

    def reclaimable(self, protect=(), older_than=None, drops=True) -> int:
        """What ``make_room`` could free: droppable records whole, and the
        saving of compacting the other idle hot records."""
        reclaimable = 0
        droppable = (
            {id(r) for r in self._drop_order(protect, older_than)} if drops else set()
        )
        dropped, points = [], {}
        for record in self.idle_records(protect):
            if id(record) in droppable or (drops and record.superseded):
                dropped.append(record)
                reclaimable += record.kv_bytes()
                points.update((id(p), p.nbytes) for p in record.points.values())
            elif record.hot:
                compact, _, floor = self._compact_plan(record)
                reclaimable += max(0, floor - compact)
        # A point frees only with its last holder: not one a record that
        # stays (the leased ones included) shares.
        gone = {id(r) for r in dropped}
        lease = self.lease
        staying = [r for r in self.records if id(r) not in gone]
        if lease is not None:
            staying += [r for r in (lease.slot, lease.source) if r is not None]
        for record in staying:
            for point in record.points.values():
                points.pop(id(point), None)
        return reclaimable + sum(points.values())

    def make_room(
        self, charge: int, *, protect=(), older_than=None, drops: bool = True
    ) -> bool:
        """Make room for ``charge`` in scope 4's order, the one operation every
        allocation the threshold covers goes through:

        (a) release the allocator cache; (b) drop superseded records, least
        recently used first; (c) compact idle hot chats, least recently used
        first, where that saves memory; (d) drop whole records, old branches
        first, then least recently used first (``_drop_order``).  The running request's record
        and restore source and ``protect`` are never touched; rewind points
        are never dropped alone.  ``older_than``: (d) drops only old
        branches and records last used before it.  ``drops=False``: no record is dropped (room "without
        dropping another chat").  Nothing is changed when even all of that
        could not make the charge fit; a cancel stops between committed steps.
        """
        mx.clear_cache()
        if self.fits(charge):
            return True
        if not self._room_feasible(charge, protect, older_than, drops):
            return False
        if drops:
            for record in self.idle_records(protect):
                if self.fits(charge) or self._cancelled():
                    return self.fits(charge)
                if record.superseded:
                    self._drop(record, "evicted", charge=charge)
        for record in self.idle_records(protect):
            if self.fits(charge) or self._cancelled():
                return self.fits(charge)
            if record.hot:
                compact, stage, floor = self._compact_plan(record)
                if floor - compact > 0 and self.fits(stage):
                    self._compacted(record, release=True)
        if drops:
            for record in self._drop_order(protect, older_than):
                if self.fits(charge) or self._cancelled():
                    break
                self._drop(record, "evicted", charge=charge)
        return self.fits(charge)

    def ensure_room(self, charge: int, *, protect=()) -> bool:
        return self.make_room(charge, protect=protect)

    def evict_for_count(self, protect=(), *, keep: Optional[int] = None) -> None:
        """Leave at most ``keep`` hot records (default: room for one more).

        Scope 4: the least recently used idle hot chat is compacted; room for
        the compaction is made in the drop order, but never at the cost of a
        chat used more recently than that chat -- then the chat is dropped
        itself (``evicted``).
        """
        keep = self.max_hot - 1 if keep is None else keep
        if self.hot_count() <= keep:
            return
        mx.clear_cache()
        while self.hot_count() > keep:
            if self._cancelled():
                return
            idle = [r for r in self.idle_records(protect) if r.hot]
            if not idle:
                return
            victim = idle[0]
            _, stage, _ = self._compact_plan(victim)
            if self.make_room(
                stage, protect=(*protect, victim), older_than=victim.last_used
            ):
                self._compacted(victim, release=True)
            elif self._cancelled():
                return
            else:
                self._drop(victim, "evicted")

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
        if windows is not None:
            self.hold_cache_limit()
            if windows in self.outside:  # it waited: from here it is the pool's
                self.outside.remove(windows)

    def finish_request(self) -> None:
        """End the request's scope: restore the allocator-cache limit."""
        self.windows = None
        self._cancel_check = None
        self._prefill_plan = None
        self.release_cache_limit()

    def begin_outside(self, windows: MemoryWindows) -> None:
        """A request the pool does not serve, or one that waits, opens its
        first window: the allocator-cache limit is held until its last closes
        (a total-resident bound uses the limit in force)."""
        self.outside.append(windows)
        self.hold_cache_limit()

    def finish_outside(self, windows: MemoryWindows) -> None:
        """Its last window has closed."""
        if windows in self.outside:
            self.outside.remove(windows)
        self.release_cache_limit()

    def hold_cache_limit(self) -> None:
        """Hold the allocator-cache limit at the working-set reserve."""
        if self._saved_cache_limit is None:
            previous = int(mx.set_cache_limit(0))
            self._saved_cache_limit = previous
            mx.set_cache_limit(min(previous, max(0, self.reserve_bytes)))

    def release_cache_limit(self) -> None:
        """Restore it, unless a serial request, a charged batch row or a request
        outside the pool with open windows is left (stage 2 scope 7: their
        allowance needs the same limit)."""
        admission = self.admission
        if self.windows is not None or self.outside:
            return
        if admission is not None and admission.charges:
            return
        previous, self._saved_cache_limit = self._saved_cache_limit, None
        if previous is not None:
            mx.set_cache_limit(previous)

    def mark_written(self) -> None:
        """Scope 4 of stage 1: the leased record's first write starts now."""
        lease = self.lease
        if lease is not None and lease.slot is not None:
            lease.written = True

    def mark_unfinished(self) -> None:
        """The request ends without its answer (cancel, error, no token)."""
        if self.lease is not None:
            self.lease.unfinished = True

    def capture(self, boundary: int, prompt_cache: Any, kind) -> bool:
        """Scope 1: a capture is a rewind point on the leased record.

        ``kind`` is one kind or several (a boundary scheduled as divergence,
        anchor and prompt end at once is one point of all three).  Points at
        one boundary are one point (its kinds merge).  A point's copy is
        charged against the threshold first (``capture_charge``); one that
        cannot be admitted is skipped.  An optional point (only ``interval``
        and ``divergence`` kinds) never costs a record: room without drops,
        else it is skipped.
        """
        from . import apc as _apc

        kinds = frozenset((kind,) if isinstance(kind, str) else kind)
        if not kinds or not kinds <= set(POINT_KINDS):
            raise ValueError(f"unknown rewind point kind {kind!r}")
        lease = self.lease
        if (
            lease is None
            or lease.slot is None
            or lease.uncached is not None
            or self._cancelled()
        ):
            return False
        record, boundary = lease.slot, int(boundary)
        if _apc.serial_cache_boundary(prompt_cache) != boundary:
            return False
        lease.cache = prompt_cache
        existing = record.points.get(boundary)
        if existing is not None:
            record.points[boundary] = replace(existing, kinds=existing.kinds | kinds)
            return True
        if not cuttable(prompt_cache):
            return False
        size = sum(
            cache_nbytes(leaf.state)
            for _, leaf in cache_leaves(prompt_cache)
            if not _trimmable(leaf)
        )
        if size and not self.make_room(
            self.capture_charge(size, prompt_cache, boundary),
            drops=not kinds <= _OPTIONAL_KINDS,
        ):
            return False
        record.points[boundary] = capture_point(prompt_cache, boundary, kinds)
        return True

    def end_request(self, completed: bool) -> None:
        """Store what the request leaves (scope 1, "what a turn leaves")."""
        from . import apc as _apc

        self._cancel_check = None  # storing is not a step of the request
        lease, self.lease = self.lease, None
        if lease is None or lease.slot is None:
            return
        record, state = lease.slot, lease.slot.state
        if lease.uncached is not None:
            # Scope 5: served cold, it leaves nothing (its route is cold only).
            lease.restored = None
            self._forget(record)
            mx.clear_cache()
            return
        if not lease.written:
            # Committed but never written: nothing changes.  A moved record
            # goes back intact; a copy that was never written is discarded.
            if lease.moved and state.cache is None and lease.restored is not None:
                state.update(list(record.label), lease.restored)
                state.serial_apc_hash = lease.extra_hash
            lease.restored = None
            if lease.moved and not record.hot:
                self._forget(record)
            return
        lease.restored = None
        # Only a finished turn publishes its cache on the state.
        layers = state.cache if state.cache is not None else lease.cache
        if (
            completed
            and not lease.unfinished
            and layers is not None
            and state.token_ids
            and _apc.serial_cache_boundary(layers) == len(state.token_ids)
        ):
            self._store(record, lease, retained=True)
            return
        # A turn that did not finish leaves its latest prompt end, never a
        # part of the unfinished answer; with no such state the record goes.
        ended = False
        if layers is not None and lease.tokens is not None and cuttable(layers):
            offsets = [
                int(leaf.offset) for _, leaf in cache_leaves(layers) if _trimmable(leaf)
            ]
            reach = min(offsets, default=0)
            ends = [
                p
                for b, p in record.points.items()
                if p.kinds & _END_KINDS and b <= reach
            ]
            point = max(ends, key=_at, default=None)
            if point is not None:
                try:
                    cut_layers(layers, point.boundary, point)
                    state.update(list(lease.tokens[: point.boundary]), layers)
                    state.serial_apc_hash = lease.extra_hash
                    ended = True
                except Exception as error:
                    # Whatever failed (a conversion, an MLX evaluation), the
                    # cache may be half cut: the record goes below, its loss
                    # recorded, its memory freed.
                    logger.warning(
                        "Serial APC: cannot end at a prompt end (%s): %s",
                        type(error).__name__,
                        error,
                    )
        if ended:
            self._store(record, lease, retained=False)
            return
        held = layers is not None
        lease.cache = layers = None
        self._forget(record)
        if lease.origin > 0:
            # The chat's own record was moved to the request and is gone.
            self.record_loss(lease.origin, "abnormal_exit", record.chat_id)
        if held:
            # A cold attempt's allocator cache funds its own replay; keep it.
            mx.clear_cache()

    def _store(self, record: ChatRecord, lease: SerialLease, *, retained: bool):
        """The record is the chat's current one from now: its old one is
        superseded at this moment, not before (scope 2)."""
        state = record.state
        state.snapshot_ring = None
        boundary = record.boundary
        if retained:
            self._capture_retained(record)
        record.roots = {r for r in record.roots if r <= boundary}
        record.points = kept_points(record.points, boundary, record.roots)
        record.extra_hash = lease.extra_hash
        # Scope 5: the request's media wholly below the stored boundary.
        record.media = tuple(m for m in lease.media if m.end <= boundary)
        record.superseded = record.branch = False
        if record not in self.records:
            self.records.append(record)
        if lease.branch is not None:
            # The whole old record stays as a chat of its own (scope 2).
            lease.branch.chat_id = None
            lease.branch.superseded = False
            lease.branch.branch = True
        if lease.chat_id is not None:
            record.chat_id = lease.chat_id
            for other in self.records:
                if other is not record and other.chat_id == lease.chat_id:
                    other.superseded = True
        record.last_used = self._next_tick()
        if self.floor_bytes <= 0:
            self.floor_bytes = cache_nbytes(state.cache)
        # Storing copies no KV.  A record over the count leaves by compaction.
        self.evict_for_count(protect=(record,), keep=self.max_hot)
        # Measuring a leaf (``cache_nbytes``) may leave a lazy view of its state
        # (a TurboQuant leaf caches one); settle it on this thread's stream.
        if record.layers is not None:
            arrays = _tree_arrays(
                [leaf.state for _, leaf in cache_leaves(record.layers)]
            )
            if arrays:
                mx.eval(arrays)

    def _capture_retained(self, record: ChatRecord) -> None:
        """The retained state of a finished turn (the legacy ring's capture)."""
        layers, boundary = record.layers, record.boundary
        if not cuttable(layers):
            return
        if boundary in record.points:
            point = record.points[boundary]
            record.points[boundary] = replace(point, kinds=point.kinds | {"retained"})
            return
        size = sum(
            cache_nbytes(leaf.state)
            for _, leaf in cache_leaves(layers)
            if not _trimmable(leaf)
        )
        if size and not self.make_room(2 * size, protect=(record,), drops=False):
            return
        record.points[boundary] = capture_point(layers, boundary, "retained")

    def retire_turn(
        self,
        cache,
        ids,
        boundary,
        *,
        canonical_ids=None,
        canonical_prefill=None,
        video_timing=(),
    ) -> Optional[int]:
        """Scope 1: a turn with a retention plan ends at its planned boundary.

        The leased record is cut to the request's prompt end (its point,
        captured in this run) and the canonical echo replayed on it; a replay
        that fails is cut back.  None when no point exists there: the turn
        then ends as an unfinished one (the best point below it).
        """
        lease = self.lease
        record = None if lease is None else lease.slot
        point = None if record is None else record.points.get(int(boundary))
        if record is None or (point is None and needs_points(cache)):
            self.mark_unfinished()
            return None
        try:
            cut_layers(cache, boundary, point)
        except ConversionError as error:
            logger.warning("Prompt-end retention: %s; the turn did not finish.", error)
            self.mark_unfinished()
            return None
        stored = list(ids[:boundary])
        if canonical_ids:
            canonical = [int(t) for t in canonical_ids]
            try:
                canonical_prefill(canonical)
                stored += canonical
            except Exception as error:  # the optional part never costs the turn
                logger.warning(
                    "Prompt-end retention: canonical prefill failed (%s: %s); "
                    "retiring at prompt end %d.",
                    type(error).__name__,
                    error,
                    boundary,
                )
                cut_layers(cache, boundary, point)
        record.state.update(stored, cache, video_timing=video_timing)
        return len(stored)

    def clear(self, reason: str = "reset") -> List[dict]:
        """Clear every record (GPU thread, no lease out).

        Returns the losses recorded (one per record, with ``reason``) so the
        caller can publish them.
        """
        losses: List[dict] = []
        for record in list(self.records):
            if record.layers is not None:
                losses.append(self.record_loss(record.boundary, reason, record.chat_id))
            self._forget(record)
        self.records.clear()
        self.manager.clear()
        mx.clear_cache()
        return losses

    # -- routing (scopes 2 and 6) -----------------------------------------------
    def divergence(self, tokens: Sequence[int], extra_hash: int) -> int:
        """The longest prefix ``tokens`` share with a record they then leave:
        where this request's divergence point goes (scope 1)."""
        best = 0
        for record in self.records:
            if record.layers is None or record.extra_hash != extra_hash:
                continue
            ids = record.tokens
            shared = _shared_prefix(ids, tokens)
            if shared < min(len(ids), len(tokens)):
                best = max(best, shared)
        return best

    def identical_below(
        self,
        record: ChatRecord,
        tokens: Sequence[int],
        extra_hash,
        boundary: int,
        media: Sequence[MediaItem] = (),
    ) -> bool:
        """Identity, asked per boundary: everything the model read to compute
        the rows below ``boundary`` is equal -- the tokens, the request's salt
        and (scope 5) the media wholly below it, in order, with their sizes,
        masks and timing.  Media above it do not count; a boundary inside a
        medium, the record's or the request's, is not usable."""
        if record.extra_hash != extra_hash or record.tokens[:boundary] != tuple(
            tokens[:boundary]
        ):
            return False
        below = media_below(record.media, boundary)
        return below is not None and below == media_below(media, boundary)

    def _usable(self, record, shared, tokens, extra_hash, suffix_ok, media=()) -> int:
        """The longest boundary ``record`` can serve below ``shared``: its
        retained boundary, a point, or -- without recurrent state -- any cut."""
        from .generate.common import _rotating_rewind_safe

        layers = record.layers
        options = {b for b in record.points if b <= shared}
        if shared >= record.boundary:
            options.add(record.boundary)
        elif not needs_points(layers):
            options.add(shared)
        for boundary in sorted(options, reverse=True):
            if boundary <= 0:
                break
            if boundary < record.boundary and not (
                cuttable(layers) and _rotating_rewind_safe(layers, boundary)
            ):
                continue
            if suffix_ok(boundary) and self.identical_below(
                record, tokens, extra_hash, boundary, media
            ):
                return boundary
        return 0

    def _candidates(self, tokens, *, extra_hash, maximum, suffix_ok, media=()):
        """Every record's longest usable boundary; probing changes nothing.
        The longest wins, then a hot record, then one whose tail the use
        keeps, then the most recently used (stage 1's ties)."""
        found = []
        for record in self.records:
            if record.layers is None or not self._valid(record):
                continue
            shared = _shared_prefix(record.tokens, tokens)
            if maximum is not None:
                shared = min(shared, int(maximum))
            boundary = self._usable(
                record, shared, tokens, extra_hash, suffix_ok, media
            )
            if boundary > 0:
                found.append(_Candidate(record, boundary))
        return sorted(found, key=_Candidate.key)

    def owns(self, record: ChatRecord, chat_id: Optional[str], boundary: int) -> bool:
        """Scope 6: whether ``record`` is the requesting chat's own.  It is
        when it was stored under the request's id; for a request without an
        id, by stage 1's lineage rule (a record without an id, used hot or at
        or above its latest prompt end).  The id never makes a match."""
        if record.root:
            return False
        if chat_id is not None:
            return record.chat_id == chat_id
        return record.chat_id is None and (
            record.hot or boundary >= record.prompt_end()
        )

    def select(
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
        cancelled: Optional[Callable[[], bool]] = None,
        cold_retry=None,
        request_id: Any = None,
        chat_id: Optional[str] = None,
        media: Sequence[MediaItem] = (),
        uncached: Optional[str] = None,
    ):
        """Route one request; returns ``(restored_cache_or_None, prefix_len)``.

        ``media``: the request's items, asked at every boundary (scope 5).
        ``uncached``: why the request may neither use nor leave a record; it
        is then routed cold, and the reason is in its memory line.

        The lease (``self.lease``) names the record the request writes.
        Probing changes nothing; every committing step re-checks the cancel
        first, and room-making re-checks it between its committed steps.  The
        request's cancel check stays active for every later reclamation step
        (captures, decode admission, retire) until ``end_request``.

        Every route's charge (scope 5 of stage 1, C462) is its allocation
        (floor growth, the chunk's KV, a conversion's destination and staging)
        plus the prefill's chunk workspace at the request's context.
        """
        manager = self.manager
        is_cancelled = cancelled if cancelled is not None else (lambda: False)
        self._cancel_check = cancelled
        lease = SerialLease(
            tokens=list(tokens),
            extra_hash=extra_hash,
            chat_id=chat_id,
            media=tuple(media),
            uncached=uncached,
        )
        self.lease = lease
        total = len(tokens)
        self._prefill_plan = (capacity, chunk_size, total)
        if self.windows is not None and self.windows.current_kind != "admission":
            self.windows.begin("admission")
        if self.windows is not None:
            self.windows.uncached = uncached
        if is_cancelled():
            return None, 0
        route = _Route(self, lease, tokens, capacity, chunk_size, report)
        if cold_retry is not None:
            return route.cold_retry(cold_retry, request_id)
        if uncached is not None:
            return route.cold(f"uncached:{uncached}")
        candidates = self._candidates(
            tokens,
            extra_hash=extra_hash,
            maximum=maximum,
            suffix_ok=suffix_is_text_only,
            media=lease.media,
        )
        reason = "pressure" if candidates else "no_match"
        if candidates and not prime_rope():
            return route.cold("rope")
        for candidate in candidates:
            if is_cancelled():
                return None, 0
            record = candidate.record
            if record not in self.records or record.layers is None:
                continue
            if self.owns(record, chat_id, candidate.boundary):
                result = route.own(record, candidate.boundary)
            else:
                result = route.copy(record, candidate.boundary)
            if result is _CANCELLED:
                return None, 0
            if result is not None:
                return result
            with manager.lock:
                manager.stats.memory_skips += 1
        return route.cold(reason)

    def admit_working_set(self, charge: int) -> bool:
        """Charge a working-set allocation on the leased record (e.g. a replay)."""
        return self.make_room(charge)

    def admit_replay(
        self, replay_end: int, write_limit: Optional[int], charge: Callable[[], int]
    ) -> bool:
        """Scope 8: a canonical replay checks its write limit before it makes
        room, so an over-long replay drops no chat; where the limit cannot be
        determined (``None``: a nested layout) there is no replay.  Otherwise
        the replay is a working-set allocation (``charge()``, its chunk KV and
        workspace) on the leased record."""
        if write_limit is None or int(replay_end) > int(write_limit):
            return False
        return self.admit_working_set(charge())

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
        step = self.step_workspace(
            rows, int(offset) + rows, verify=True, verify_rows=verify_rows
        )
        if getattr(self.workspace, "copies_state", False):
            # Single tokens are decoded too (between verify blocks), and what
            # they copy grows with the reply: charged at the request's end.
            end = int(capacity)
            if budget is not None:
                end = min(end, int(offset) + int(budget) + rows)
            step = max(step, self.step_workspace(1, end, verify=True))
        charge += step
        if drafter and self.drafter is not None:
            # The MTP drafter's own cache (outside the record and the plan).
            block = rows if verify_rows is None else verify_rows
            charge += self.drafter.request_bytes(offset, capacity, block, budget)
        if not self.admit_working_set(charge):
            raise _apc.APCAdmissionError(
                "Insufficient memory for the serial decode / verify working set"
            )
        return charge


class _Route:
    """One request's routing steps (``SerialSlotPool.select``)."""

    def __init__(self, pool, lease, tokens, capacity, chunk_size, report):
        self.pool, self.lease, self.tokens = pool, lease, tokens
        self.capacity, self.chunk_size, self.report = capacity, chunk_size, report

    def cancelled(self) -> bool:
        return self.pool._cancelled()

    def workspace(self, boundary: int) -> int:
        total = len(self.tokens)
        return self.pool.prefill_workspace(total - boundary, total, self.chunk_size)

    def _new_record(self, boundary: int, **fields) -> ChatRecord:
        pool = self.pool
        return ChatRecord(
            state=pool._new_state(),
            label=tuple(int(t) for t in self.tokens[:boundary]),
            extra_hash=self.lease.extra_hash,
            chat_id=self.lease.chat_id,
            last_used=pool._next_tick(),
            **fields,
        )

    def _below_prompt_end(self, record: ChatRecord, boundary: int) -> bool:
        """An edit or a regenerate: a cut at or below the latest prompt end."""
        return boundary < record.boundary and boundary <= record.prompt_end()

    def _cut_to(self, record: ChatRecord, layers, boundary: int) -> bool:
        """Cut ``layers`` (the record's) to ``boundary``; a cut that raises
        leaves a half-cut cache, so the record is dropped."""
        pool = self.pool
        try:
            cut_layers(layers, boundary, record.points.get(boundary))
        except Exception as error:
            logger.warning("Serial APC cut to %d failed: %s", boundary, error)
            pool._forget(record)
            pool.record_loss(record.boundary, "conversion_failed", record.chat_id)
            return False
        record.points = {b: p for b, p in record.points.items() if b <= boundary}
        record.roots = {r for r in record.roots if r <= boundary}
        return True

    # A hot record of the chat: taken in place.
    def own(self, record: ChatRecord, boundary: int):
        pool, lease = self.pool, self.lease
        below = self._below_prompt_end(record, boundary)
        if not record.hot:
            if below and self._branch_fits(record, boundary):
                return self.copy(record, boundary, branch=record)
            return self.move(record, boundary, rewound=below)
        memory = pool.manager.memory_plan
        need = memory.serial_bytes(
            record.state.cache,
            boundary,
            self.capacity,
            min(self.chunk_size, len(self.tokens) - boundary),
            live=True,
        ) + self.workspace(boundary)
        lease.source = record  # protected while the room is made
        admitted = pool.make_room(need) and pool.manager.serial_headroom(need)
        lease.source = None
        if not admitted:
            return None  # the record is left as it was
        if self.cancelled():
            return _CANCELLED
        kept = not below
        if below:
            # Scope 2: the whole old record is first kept as a compact copy,
            # a chat of its own, if that drops no other chat.
            compact, stage, _ = pool._compact_plan(record)
            lease.source = record
            room = pool.make_room(compact + stage + need, drops=False)
            lease.source = None
            if self.cancelled():
                return _CANCELLED
            branch = pool._compacted(record, release=False) if room else None
            if self.cancelled():
                if branch is not None:
                    pool._forget(branch)  # the chat stays held once
                return _CANCELLED
            kept = branch is not None
        retained = record.boundary
        pool._leave_root(record, below=boundary, charge=need)
        lease.slot, lease.route, lease.boundary = record, "live", boundary
        lease.moved, lease.origin, lease.cache = True, retained, record.state.cache
        # A cut is the first write (stage 1 scope 4); a continuation at the
        # retained boundary writes first with its first prefill chunk.
        lease.written = boundary < retained
        if boundary < retained:
            if not self._cut_to(record, record.state.cache, boundary):
                lease.slot = None
                lease.moved = lease.written = False
                return None
            record.state.token_ids = list(self.tokens[:boundary])
            if not kept:
                pool.record_loss(retained, "rewound", record.chat_id)
        record.last_used = pool._next_tick()
        self.report("live", boundary, len(record.state.cache))
        return record.state.cache, boundary

    def _branch_fits(self, record: ChatRecord, boundary: int) -> bool:
        """Whether a prefix copy fits while the compact record stays whole,
        without dropping another chat."""
        lease = self.lease
        lease.source = record
        try:
            return self.pool.make_room(self._copy_charge(record, boundary), drops=False)
        finally:
            lease.source = None

    def _copy_charge(self, record: ChatRecord, boundary: int) -> int:
        from .apc_adapters import cache_memory_components

        components = cache_memory_components(record.layers, boundary)
        floor = sum(c.footprint(self.capacity) for c in components)
        stage = max((c.source_bytes for c in components), default=0)
        chunk_kv = sum(
            c.footprint(min(self.chunk_size, len(self.tokens) - boundary))
            for c in components
        )
        return floor + stage + chunk_kv + self.workspace(boundary)

    # A compact record of the chat: moved to a floor (it leaves the store).
    def move(self, record: ChatRecord, boundary: int, *, rewound: bool):
        from .apc_adapters import cache_memory_components

        pool, lease = self.pool, self.lease
        components = cache_memory_components(record.layers, record.boundary)
        floor = sum(c.footprint(self.capacity) for c in components)
        source = sum(c.source_bytes for c in components)
        stage = max((c.source_bytes for c in components), default=0)
        chunk_kv = sum(
            c.footprint(min(self.chunk_size, len(self.tokens) - boundary))
            for c in components
        )
        charge = floor - source + 2 * stage + chunk_kv + self.workspace(boundary)
        lease.source = record
        pool.evict_for_count()
        admitted = (
            not self.cancelled()
            and pool.make_room(charge)
            and pool.manager.serial_headroom(charge)
        )
        lease.source = None
        if self.cancelled():
            return _CANCELLED
        if not admitted:
            return None
        retained = record.boundary
        pool._leave_root(record, below=boundary, charge=charge)
        layers, record.compact = record.compact, None
        restored = pool._convert(
            "restore",
            lambda: self._expanded(layers, retained),
            retained,
        )
        del layers
        if restored is None:
            pool._forget(record)
            pool.record_loss(retained, "conversion_failed", record.chat_id)
            return None
        record.state = pool._new_state()
        if boundary < retained:
            if not self._cut_to(record, restored, boundary):
                return None
            if rewound:
                pool.record_loss(retained, "rewound", record.chat_id)
        record.label = tuple(int(t) for t in self.tokens[:boundary])
        with pool.manager.lock:
            pool.manager.stats.exact_hits += 1
            pool.manager.stats.hits += 1
            pool.manager.stats.matched_tokens += boundary
            pool.manager.stats.restored_tokens += boundary
        lease.slot, lease.route, lease.boundary = record, "apc", boundary
        lease.moved, lease.origin, lease.restored = True, retained, restored
        lease.cache = restored
        record.last_used = pool._next_tick()
        self.report("apc", boundary, len(restored))
        return restored, boundary

    def _expanded(self, layers, boundary):
        from . import apc as _apc

        restored = expand_layers(
            layers, self.capacity, move=True, windows=self.pool.windows
        )
        if _apc.serial_cache_boundary(restored) != boundary:
            raise ConversionError("restored boundary differs from the record")
        return restored

    # Any other record: a new record is made from its prefix.
    def copy(self, source: ChatRecord, boundary: int, *, branch=None):
        from . import apc as _apc

        pool, lease = self.pool, self.lease
        charge = self._copy_charge(source, boundary)
        lease.source = source  # stays as it was, whatever happens here
        pool.evict_for_count()
        admitted = (
            not self.cancelled()
            and pool.make_room(charge)
            and pool.manager.serial_headroom(charge)
        )
        if self.cancelled() or not admitted:
            lease.source = None
            return _CANCELLED if self.cancelled() else None

        def build():
            layers = prefix_layers(
                source.layers,
                boundary,
                source.points.get(boundary),
                capacity=self.capacity,
                windows=pool.windows,
            )
            if _apc.serial_cache_boundary(layers) != boundary:
                raise ConversionError("copied boundary differs from the cut")
            return layers

        restored = pool._convert("restore", build, boundary)
        tick = pool._next_tick()
        source.last_used = tick  # the source is used, whether or not the copy is made
        if restored is None:
            lease.source = None
            return None  # nothing half done is reachable; the source is intact
        roots = {r for r in source.roots if r <= boundary}
        if boundary < source.boundary:
            source.roots.add(boundary)
            roots.add(boundary)
            point = source.points.get(boundary)
            if point is not None:
                point.used = tick  # a root is used when a request starts from it
        lease.slot = self._new_record(
            boundary,
            points={b: p for b, p in source.points.items() if b <= boundary},
            roots=roots,
        )
        lease.route, lease.boundary, lease.restored = "copy", boundary, restored
        lease.cache = restored
        lease.branch = branch
        with pool.manager.lock:
            pool.manager.stats.exact_hits += 1
            pool.manager.stats.hits += 1
            pool.manager.stats.matched_tokens += boundary
            pool.manager.stats.restored_tokens += boundary
        self.report("copy", boundary, len(restored))
        return restored, boundary

    def cold(self, reason: str):
        from . import apc as _apc

        pool, lease = self.pool, self.lease
        manager, memory, total = (
            pool.manager,
            pool.manager.memory_plan,
            len(self.tokens),
        )
        if self.cancelled():
            return None, 0
        pool.evict_for_count()
        if self.cancelled():
            return None, 0
        required = (
            memory.serial_bytes(None, 0, self.capacity, min(self.chunk_size, total))
            if memory.has_serial_layout()
            else 0
        )
        workspace = self.workspace(0)
        charge = max(required, pool.floor_bytes) + workspace
        if not pool.make_room(charge):
            if self.cancelled():
                return None, 0
            # The new floor cannot fit under the threshold: today's
            # rejection (retryable once the attempt unwinds).
            self.report("rejected", 0, reason="pressure")
            raise _apc.APCColdCapacityError(
                "Insufficient memory for serial prefill",
                stage="known_layout",
                required_bytes=charge,
            )
        admitted = manager.prepare_serial_cold(
            required + workspace if required > 0 else 0
        )
        if self.cancelled():
            return None, 0
        if not admitted:
            self.report("rejected", 0, reason="pressure")
            if required > 0:
                raise _apc.APCColdCapacityError(
                    "Insufficient memory for serial prefill",
                    stage="known_layout",
                    required_bytes=required + workspace,
                )
            raise _apc.APCAdmissionError("Insufficient memory for serial prefill")
        lease.slot, lease.route = self._new_record(0), "cold"
        self.report("cold", 0, reason=reason)
        return None, 0

    def cold_retry(self, cold_retry, request_id):
        from . import apc as _apc
        from .generate.dispatch import _check_serial_cold_replay

        pool, lease = self.pool, self.lease
        manager, memory, total = (
            pool.manager,
            pool.manager.memory_plan,
            len(self.tokens),
        )
        stage, required = cold_retry
        workspace = self.workspace(0)
        if stage == "known_layout":
            required = max(
                required,
                memory.serial_bytes(None, 0, self.capacity, min(self.chunk_size, total))
                + workspace,
            )
            if not _check_serial_cold_replay(manager, required, request_id, stage):
                self.report("rejected", 0, reason="pressure")
                raise _apc.APCColdCapacityError(
                    "Insufficient memory for serial prefill",
                    stage=stage,
                    required_bytes=required,
                )
        elif not manager.serial_headroom(workspace):
            self.report("rejected", 0, reason="pressure")
            raise _apc.APCColdCapacityError(
                "Insufficient memory for serial prefill",
                stage="reserve",
                required_bytes=0,
            )
        lease.slot, lease.route = self._new_record(0), "cold"
        self.report("cold", 0, reason="capacity_retry")
        return None, 0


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
    "ChatRecord",
    "MemoryWindows",
    "RECORD_POINTS",
    "RewindPoint",
    "REASON_CODES",
    "SERIAL_CAPACITY_INPUTS",
    "SerialSlotPool",
    "SerialDrafterCache",
    "SerialStepWorkspace",
    "capture_point",
    "compact_layers",
    "convert_layers",
    "cut_layers",
    "expand_layers",
    "prefix_layers",
    "measure_conversion",
    "process_peak_memory",
    "missing_drafter_dimensions",
    "missing_text_dimensions",
    "recurrent_layer_count",
    "serial_drafter_cache",
    "process_peak_memory_gb",
    "serial_step_workspace",
]
