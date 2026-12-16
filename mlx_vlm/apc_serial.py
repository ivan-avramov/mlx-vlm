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

#: Fixed margin kept free under the threshold for transients the byte plan
#: does not model (kernel temporaries, allocator rounding).
SERIAL_WORKING_SET_RESERVE_BYTES = 1 << 30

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
        active = int(mx.get_active_memory())
        cached = int(mx.get_cache_memory())
        raw = reset_window_peak()
        return active, cached, raw, fenced, cache_limit_in_force()

    @property
    def current_kind(self) -> Optional[str]:
        return None if self._open is None else self._open.kind

    def _close_open(self, edge) -> None:
        window = self._open
        if window is None:
            return
        active, cached, raw, fenced, limit = edge
        window.end_active, window.end_cache = active, cached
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
            kind, edge[0], edge[1], cache_limit=int(edge[4]), fence_failed=not edge[3]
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
# The hot set
# ---------------------------------------------------------------------------


@dataclass
class HotSlot:
    state: Any
    last_used: int = 0
    sid: int = 0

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
    ):
        self.manager = manager
        self.max_hot = parse_max_hot(max_hot)
        self.limit_bytes = int(limit_bytes)
        self.reserve_bytes = int(reserve_bytes)
        self.state_factory = state_factory
        self.reader = reader
        self.floor_bytes = int(floor_bytes or 0)
        self.slots: List[HotSlot] = []
        self.lease: Optional[SerialLease] = None
        self.windows: Optional[MemoryWindows] = None
        self.log: List[dict] = []
        self._tick = 0
        self._sid = 0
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
    def warm_budget(self) -> int:
        return max(
            0,
            self.limit_bytes
            - self.baseline_bytes
            - self.floor_bytes
            - self.reserve_bytes,
        )

    def fits(self, charge: int) -> bool:
        return self.resident() + max(0, int(charge)) + self.reserve_bytes <= (
            self.limit_bytes
        )

    def check_feasible(self, floor_bytes: Optional[int] = None) -> None:
        floor = self.floor_bytes if floor_bytes is None else int(floor_bytes)
        need = self.baseline_bytes + floor + self.reserve_bytes
        if self.limit_bytes < need:
            raise APCSerialFeasibilityError(
                f"apc_memory_limit_gb={self.limit_bytes / (1 << 30):.2f} is below "
                f"weights {self.baseline_bytes / (1 << 30):.2f} GiB + one floor "
                f"{floor / (1 << 30):.2f} GiB + working-set reserve "
                f"{self.reserve_bytes / (1 << 30):.2f} GiB"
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
            **self.snapshot(),
            "losses": list(windows.losses),
        }

    # -- warm store helpers --------------------------------------------------
    def _warm_bytes(self) -> int:
        with self.manager.lock:
            return sum(
                cache_nbytes(e.prompt_cache) for e in self.manager._exact_cache.values()
            )

    def _drop_lru_warm(self, protect_keys=()) -> bool:
        manager = self.manager
        with manager.lock:
            victim = next(
                (
                    (key, entry)
                    for key, entry in manager._exact_cache.items()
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

    def _evictable_warm_bytes(self, protect_keys=()) -> int:
        manager = self.manager
        with manager.lock:
            return sum(
                cache_nbytes(entry.prompt_cache)
                for key, entry in manager._exact_cache.items()
                if key not in protect_keys and id(entry) not in manager._exact_leases
            )

    def _warm_room_feasible(self, cost: int, protect_keys=(), credit: int = 0) -> bool:
        """Whether LRU drops (never of ``protect_keys``) can make the warm room."""
        need = self._warm_bytes() + cost - max(0, int(credit)) - self.warm_budget
        return need <= 0 or self._evictable_warm_bytes(protect_keys) >= need

    def _warm_room(self, cost: int, protect_keys=(), credit: int = 0) -> bool:
        """Make warm room for ``cost`` bytes by LRU drops, never of ``protect_keys``.

        ``credit`` is the bytes of a protected parked source that leaves the
        warm store in the same swap (it is moved out right after), so the
        swap is not refused for room that source itself returns.  Nothing is
        dropped unless dropping every eligible entry would make the room.
        """
        if not self._warm_room_feasible(cost, protect_keys, credit):
            return False
        while self._warm_bytes() + cost - max(0, int(credit)) > self.warm_budget:
            if self._cancelled() or not self._drop_lru_warm(protect_keys):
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
        manager.store_parked(tokens, compacted, extra_hash=extra)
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
        the warm bytes it adds (LRU drops, never of ``protect_keys``); its
        saving (the released floor) counts only after it ran.  A cancel seen
        while making the warm room leaves the slot as it was.
        """
        compact, stage, floor = self._compact_plan(slot)
        if room_driven and floor - compact <= 0:
            return False  # the saving does not cover the compaction's cost
        if self.fits(stage):
            if self._warm_room(compact, protect_keys, credit):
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

    def _room_feasible(self, charge: int, protect=(), protect_keys=()) -> bool:
        """Upper bound of what ``ensure_room`` can reclaim, against the charge.

        A room-driven compaction can release at most its slot's bytes (its
        parked copy can be dropped later in the same pass); a warm drop its
        entry's bytes.  A slot whose saving does not cover its cost is never
        compacted for room, so it counts nothing.
        """
        reclaimable = self._evictable_warm_bytes(protect_keys)
        for slot in self.idle_slots(protect):
            compact, _, floor = self._compact_plan(slot)
            if floor - compact > 0:
                reclaimable += floor
        return (
            self.resident() - reclaimable + max(0, int(charge)) + self.reserve_bytes
            <= self.limit_bytes
        )

    def ensure_room(self, charge: int, *, protect=(), protect_keys=()) -> bool:
        """Make room for ``charge`` in the admission order (scope 5).

        Release the allocator cache; compact idle hot slots (LRU first) whose
        net saving covers their cost; drop warm entries in LRU order (never
        ``protect_keys`` or a leased entry).  A cancel between these committed
        steps stops making room (the steps already taken stand).  Nothing is
        converted or dropped when even reclaiming every eligible slot and
        entry could not make the charge fit.
        """
        mx.clear_cache()
        if self.fits(charge):
            return True
        if not self._room_feasible(charge, protect, protect_keys):
            return False
        for slot in list(self.idle_slots(protect)):
            if self.fits(charge) or self._cancelled():
                return self.fits(charge)
            self._evict_hot(slot, room_driven=True, protect_keys=protect_keys)
        while not self.fits(charge):
            if self._cancelled() or not self._drop_lru_warm(protect_keys):
                break
        return self.fits(charge)

    # -- request lifecycle ---------------------------------------------------
    def begin_request(self, windows: Optional[MemoryWindows]) -> None:
        """Start one serial request (GPU thread).

        With windows (the served path) the allocator-cache limit is held at
        the working-set reserve until ``finish_request``: the windows' total-
        resident bound uses the limit in force, and the threshold's reserve
        is what admission keeps free for the allocator cache.
        """
        self.windows = windows
        self.lease = None
        self._cancel_check = None
        if windows is not None and self._saved_cache_limit is None:
            previous = int(mx.set_cache_limit(0))
            self._saved_cache_limit = previous
            mx.set_cache_limit(min(previous, max(0, self.reserve_bytes)))

    def finish_request(self) -> None:
        """End the request's scope: restore the allocator-cache limit."""
        self.windows = None
        self._cancel_check = None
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
        """
        from . import apc as _apc
        from .apc_adapters import cache_memory_components

        manager = self.manager
        memory = manager.memory_plan
        is_cancelled = cancelled if cancelled is not None else (lambda: False)
        # Room-making loops re-check it between their committed steps, here
        # and through decode admission and retire (cleared by end_request).
        self._cancel_check = cancelled
        lease = SerialLease(tokens=list(tokens), extra_hash=extra_hash)
        self.lease = lease
        if self.windows is not None and self.windows.current_kind != "admission":
            self.windows.begin("admission")
        if is_cancelled():
            return None, 0

        def take_cold(reason):
            if is_cancelled():
                return None, 0
            self.evict_for_count()
            if is_cancelled():
                return None, 0
            required = (
                memory.serial_bytes(None, 0, capacity, min(chunk_size, len(tokens)))
                if memory.has_serial_layout()
                else 0
            )
            charge = max(required, self.floor_bytes)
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
            admitted = manager.prepare_serial_cold(required)
            if is_cancelled():
                return None, 0
            if not admitted:
                report("rejected", 0, reason="pressure")
                if required > 0:
                    raise _apc.APCColdCapacityError(
                        "Insufficient memory for serial prefill",
                        stage="known_layout",
                        required_bytes=required,
                    )
                raise _apc.APCAdmissionError("Insufficient memory for serial prefill")
            lease.slot = HotSlot(self.state_factory())
            lease.route = "cold"
            report("cold", 0, reason=reason)
            return None, 0

        if cold_retry is not None:
            stage, required = cold_retry
            from .generate.dispatch import _check_serial_cold_replay

            if stage == "known_layout":
                required = max(
                    required,
                    memory.serial_bytes(
                        None, 0, capacity, min(chunk_size, len(tokens))
                    ),
                )
                if not _check_serial_cold_replay(manager, required, request_id, stage):
                    report("rejected", 0, reason="pressure")
                    raise _apc.APCColdCapacityError(
                        "Insufficient memory for serial prefill",
                        stage=stage,
                        required_bytes=required,
                    )
            elif not manager.serial_headroom(0):
                report("rejected", 0, reason="pressure")
                raise _apc.APCColdCapacityError(
                    "Insufficient memory for serial prefill",
                    stage="reserve",
                    required_bytes=0,
                )
            lease.slot = HotSlot(self.state_factory())
            lease.route = "cold"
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
                need = memory.serial_bytes(
                    state.cache,
                    boundary,
                    capacity,
                    min(chunk_size, len(tokens) - boundary),
                    live=True,
                )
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
                    # Feasibility first: an infeasible copy evicts nothing
                    # (the tail is then recorded ``rewound``).
                    if not kept and (
                        self._warm_room_feasible(compact)
                        and self.ensure_room(compact + stage + need, protect=(slot,))
                        and self._warm_room(compact)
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
            floor = sum(c.footprint(capacity) for c in components)
            source = sum(c.source_bytes for c in components)
            stage = max((c.source_bytes for c in components), default=0)
            workspace = sum(
                c.footprint(min(chunk_size, len(tokens) - warm.prefix_len))
                for c in components
            )
            charge = (floor - source + 2 * stage if parked else floor + stage) + (
                workspace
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
            lease.slot = HotSlot(self.state_factory())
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

    def admit_decode(self, prompt_cache, offset: int, capacity: int, rows: int) -> int:
        """Charge the decode / verify working set before decode starts (scope 5).

        ``rows`` is what one step stages (1 for plain decode, the verify block
        for speculative decoding, MTP included).  The charge comes from the same
        memory plan as the routing charges: any floor growth up to ``capacity``
        plus the step's rows.  Room is made in the admission order; when it
        cannot be, the request is refused before the allocation is made.
        """
        from . import apc as _apc

        charge = self.manager.memory_plan.serial_bytes(
            prompt_cache, offset, capacity, max(1, int(rows)), live=True
        )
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
    "compact_layers",
    "convert_layers",
    "expand_layers",
    "measure_conversion",
    "process_peak_memory",
    "process_peak_memory_gb",
]
