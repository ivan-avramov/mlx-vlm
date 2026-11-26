"""Joint MTP verification scan policy for qwen3_5 native-KV verification blocks.

Fork-only (M58). ``joint_v1`` replaces the verifier's per-query attention calls
(one call per query over a physically shortened key/value prefix) with ONE call
over the full keys/values (``mask="causal"``, or the AND of an incoming 4-D
boolean mask with the per-query step mask) when ALL of:

1. ``length >= 2`` (verification block, ``output is None``);
2. native cache (no ``bits`` attribute, not TurboQuant), plain 4-D keys/values,
   batch 1;
3. ``mask`` is None, ``"causal"`` or a 4-D boolean array covering the block;
4. ``key_length - length >= 0``;
5. ``length * (n_q // n_kv) <= VECTOR_QUERY_BOUND`` (the fused vector kernel's
   query bound, STEP 1);
6. inside the qualified domain (dtype, head dim, GQA, device class);
7. no MLX key-length threshold straddle: ``_qwen3_5_sdpa_vector_plan`` of the
   shortest and the longest per-query key length agree.

Otherwise the existing per-query code runs with its exact arguments. The
constants, thresholds and domain belong to the version name. ``per_query`` is
today's behaviour and never creates a policy object.
"""

import contextlib
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from typing import Optional, Tuple

import mlx.core as mx

from .models.base import (
    BatchTurboQuantKVCache,
    TurboQuantKVCache,
    kv_sequence_length,
    scaled_dot_product_attention,
    slice_kv_sequence,
)

POLICY_NAMES = ("per_query", "joint_v1")
ENV_SCAN = "MLX_VLM_MTP_VERIFY_SCAN"
ENV_AB = "MLX_VLM_MTP_VERIFY_AB"
MIN_LENGTH = 2
VECTOR_QUERY_BOUND = 32  # STEP 1: 36 > 32 leaves the vector kernel (applegpu_g17s)
SELF_TEST_KEYS = 2048
SELF_TEST_STRADDLE_PREFIX = 1022  # keys 1023..1025 cross the 1024 threshold
SELF_TEST_BUDGET_S = 30.0
SELF_TEST_SEED = 58
SABLE_RETRY_ENV = "SABLE_MTP_VERIFY_RETRY"
SABLE_PROBE_TIMEOUT_EXIT = 76
SABLE_PROBE_TIMEOUT_LINE = "SABLE_MTP_VERIFY_PROBE_TIMEOUT"
_SABLE_REASONS = frozenset(
    {
        "disabled",
        "qualified",
        "experimental",
        "unsupported_device",
        "dispatch_override",
        "quantized_cache",
        "unsupported_geometry",
        "probe_mismatch",
        "probe_invalid",
        "probe_unsupported",
        "probe_timeout",
    }
)

BLOCK_KEYS = (
    "verify_blocks_joint_v1",
    "verify_blocks_per_query",
    "verify_blocks_straddle",
    "verify_blocks_len1",
    # subset of verify_blocks_straddle: length-2 blocks that straddled a threshold. Under joint_v1
    # they run per-query (C120) while `per_query` serves the shipped length-2 joint call, so they
    # may legitimately differ from a per_query row; G1b lists such rows separately.
    "verify_blocks_straddle_len2",
)
AB_KEYS = (
    "verify_ab_blocks",
    "verify_ab_mismatch",
    "verify_ab_straddle_blocks",
    "verify_ab_straddle_mismatch",
    # an INVALID output (shape/dtype/non-finite) on any AB block, straddling or not: counted here
    # AND in verify_ab_mismatch; never satisfies the straddle known positive
    "verify_ab_invalid",
)
REASONS_KEY = "verify_fallback_reasons"


class VerifyScanError(RuntimeError):
    """The requested scan policy cannot be served by this model/device."""


@dataclass(frozen=True)
class Domain:
    """The shapes STEP 1 measured; outside it the per-query path runs."""

    dtypes: Tuple = (mx.bfloat16,)
    head_dim: int = 256
    gqa: Tuple = (6,)
    device_classes: Tuple = ("applegpu_g17s",)


QUALIFIED_DOMAIN = Domain()


def _gpu_enabled() -> bool:
    return mx.default_device() == mx.gpu


def _device_class() -> Optional[str]:
    if not _gpu_enabled():
        return None
    try:
        info = (
            mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        )
        architecture = info.get("architecture", "")
        return architecture if isinstance(architecture, str) else None
    except MemoryError:
        raise
    except (
        Exception
    ):  # noqa: BLE001 - undiscoverable device: fail closed (not in any domain)
        return None


def _mirror_matches_live_device(live_class) -> bool:
    """The plan mirror reads a process-cached architecture suffix (`language.py`); the domain check
    reads the device live. They must agree, else the mirror could model a different device class
    than the one serving: fail closed."""
    from .models.qwen3_5 import language as _language

    try:
        cached = _language._qwen3_5_device_arch_suffix()
    except Exception:  # noqa: BLE001
        return False
    return bool(live_class) and live_class[-1:] == cached


def _fail(message: str):
    line = f"mtp-verify-scan joint_v1: {message}"
    print(line, file=sys.stderr, flush=True)
    raise VerifyScanError(line)


def step_mask(length: int, key_length: int) -> mx.array:
    """The per-query key prefixes as a mask: query i sees keys [0, prefix + i]."""
    prefix_length = key_length - length
    return (
        mx.arange(key_length)[None, None, None, :]
        < (prefix_length + mx.arange(length) + 1)[None, None, :, None]
    )


def joint_attention(queries, keys, values, *, cache, scale, mask):
    """The one joint call, shared by the production path and the AB instrument."""
    return scaled_dot_product_attention(
        queries, keys, values, cache=cache, scale=scale, mask=mask
    )


def per_query_attention(queries, keys, values, *, cache, scale, mask):
    """The verifier's per-query decomposition (the AB reference and the served
    path for straddling blocks); mirrors the verifier branch's arguments."""
    length = queries.shape[2]
    prefix_length = kv_sequence_length(keys) - length
    return mx.concatenate(
        [
            scaled_dot_product_attention(
                queries[:, :, index : index + 1, :],
                slice_kv_sequence(keys, prefix_length + index + 1),
                slice_kv_sequence(values, prefix_length + index + 1),
                cache=cache,
                scale=scale,
                mask=(
                    mask[..., index : index + 1, : prefix_length + index + 1]
                    if isinstance(mask, mx.array) and mask.ndim >= 4
                    else None
                ),
            )
            for index in range(length)
        ],
        axis=2,
    )


def _bits(array):
    return array.view(
        {1: mx.uint8, 2: mx.uint16, 4: mx.uint32, 8: mx.uint64}[array.dtype.size]
    )


def _invalid(a, b):
    """True or a lazy bool scalar: shape/dtype inequality or any non-finite value in either."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return True
    return ~mx.all(mx.isfinite(a)) | ~mx.all(mx.isfinite(b))


def _bits_differ(a, b):
    """Lazy bool scalar: any representation-level difference (array_equal is not enough:
    -0 == +0, NaN != NaN). Only meaningful when shapes and dtypes are equal."""
    return mx.any(_bits(a) != _bits(b))


def _differs(a, b):
    """True or a lazy bool scalar: invalid (shape/dtype/non-finite) or any bit difference."""
    invalid = _invalid(a, b)
    if invalid is True:
        return True
    return _bits_differ(a, b) | invalid


@dataclass
class Decision:
    route: str  # joint | straddle | per_query | len1
    reason: Optional[str] = None
    joint_mask: object = None


@dataclass
class _Pending:
    straddle: bool
    invalid: object  # True or lazy bool: shape/dtype/non-finite
    differ: object  # True/False or lazy bool: representation-level difference (valid outputs)
    layer: int
    length: int
    key_length: int
    joint: object
    other: object


SELF_TEST_EXIT_CODE = 75


def _hard_exit(code):  # indirection so tests can observe the expiry without dying
    os._exit(code)


@contextlib.contextmanager
def deadline(budget_s, what="self-test", *, optional_sweep=False):
    """Worker-level deadline: if the guarded block has not finished after ``budget_s`` seconds
    (a hung Metal call cannot be interrupted from Python), a watchdog thread prints one stderr
    line and terminates the whole process with a nonzero code, so the router's readiness timeout
    is never the only guard. Cancelled on normal exit."""

    def expire():
        if optional_sweep:
            print(SABLE_PROBE_TIMEOUT_LINE, file=sys.stderr, flush=True)
            _hard_exit(SABLE_PROBE_TIMEOUT_EXIT)
            return
        print(
            f"mtp-verify-scan joint_v1: {what} exceeded its {budget_s:.0f}s deadline; "
            f"terminating the worker (exit {SELF_TEST_EXIT_CODE})",
            file=sys.stderr,
            flush=True,
        )
        _hard_exit(SELF_TEST_EXIT_CODE)

    timer = threading.Timer(budget_s, expire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


class SelfTestResult:
    def __init__(self, ran=0, elapsed_s=0.0):
        self.ran = ran
        self.elapsed_s = elapsed_s


class JointV1Policy:
    name = "joint_v1"

    def __init__(self, ab: bool = False, domain: Optional[Domain] = None):
        self.ab = bool(ab)
        self.domain = domain
        self._counts = {k: 0 for k in BLOCK_KEYS + (AB_KEYS if ab else ())}
        self._reasons = {}
        self._pending = []
        self._ordinal = 0
        self._logged_shapes = set()
        self._device = (
            None  # (live class, mirror agrees) resolved ONCE, never on the hot path
        )

    def refresh_device(self):
        """Resolve the live device class and the mirror agreement once (load / self-test)."""
        live = _device_class()
        self._device = (live, _mirror_matches_live_device(live))
        return self._device

    def _device_state(self):
        return self._device if self._device is not None else self.refresh_device()

    # ------------------------------------------------------------ decision
    def classify(self, queries, keys, values, cache, mask) -> Decision:
        """Pure decision (rules 1-7); nothing is counted or computed."""
        length = queries.shape[2]
        if length < MIN_LENGTH:
            return Decision("len1")
        if (
            hasattr(cache, "bits")
            or isinstance(cache, (TurboQuantKVCache, BatchTurboQuantKVCache))
            or not (isinstance(keys, mx.array) and isinstance(values, mx.array))
            or keys.ndim != 4
            or values.ndim != 4
        ):
            return Decision("per_query", "cache")
        if queries.shape[0] != 1 or keys.shape[0] != 1:
            return Decision("per_query", "batch")
        key_length = keys.shape[-2]
        causal = mask is None or (isinstance(mask, str) and mask == "causal")
        array_mask = (
            isinstance(mask, mx.array)
            and mask.ndim == 4
            and mask.dtype == mx.bool_
            and mask.shape[-2] >= length
            and mask.shape[-1] >= key_length
        )
        if not (causal or array_mask):
            return Decision("per_query", "mask_form")
        if key_length - length < 0:
            return Decision("per_query", "prefix")
        n_q, n_kv = queries.shape[1], keys.shape[1]
        gqa = n_q // n_kv
        if length * gqa > VECTOR_QUERY_BOUND:
            return Decision("per_query", "gqa_bound")
        domain = self.domain or QUALIFIED_DOMAIN
        live_class, mirror_ok = self._device_state()
        if (
            queries.dtype not in domain.dtypes
            or keys.dtype != queries.dtype
            or values.dtype != queries.dtype
            or queries.shape[-1] != domain.head_dim
            or keys.shape[-1] != domain.head_dim
            or values.shape[-1] != domain.head_dim
            or n_q % n_kv != 0
            or gqa not in domain.gqa
            or live_class not in domain.device_classes
            or not mirror_ok
        ):
            return Decision("per_query", "domain")
        joint_mask = "causal"
        if array_mask:
            joint_mask = step_mask(length, key_length) & mask[..., :length, :key_length]
            if not _rows_are_contiguous_runs(joint_mask):
                return Decision("per_query", "mask_rows")
        from .models.qwen3_5 import language as _language

        plan = _language._qwen3_5_sdpa_vector_plan
        if plan(key_length - length + 1, n_q, n_kv) != plan(key_length, n_q, n_kv):
            return Decision("straddle", None, joint_mask)
        return Decision("joint", None, joint_mask)

    # -------------------------------------------------------------- dispatch
    def attend(self, *, queries, keys, values, cache, scale, mask):
        """Joint output, per-query output (straddle), or None (the verifier's
        existing code runs, call-for-call, with its exact arguments)."""
        decision = self.classify(queries, keys, values, cache, mask)
        route = decision.route
        if route == "len1":
            self._counts["verify_blocks_len1"] += 1
            return None
        if route == "per_query":
            self._counts["verify_blocks_per_query"] += 1
            self._reasons[decision.reason] = self._reasons.get(decision.reason, 0) + 1
            return None
        args = dict(cache=cache, scale=scale)
        if route == "joint":
            self._counts["verify_blocks_joint_v1"] += 1
            joint = joint_attention(
                queries, keys, values, mask=decision.joint_mask, **args
            )
            if self.ab:
                other = per_query_attention(queries, keys, values, mask=mask, **args)
                self._shadow(False, joint, other, queries, keys)
            return joint
        self._counts["verify_blocks_straddle"] += 1
        if queries.shape[2] == 2:
            self._counts["verify_blocks_straddle_len2"] += 1
        served = per_query_attention(queries, keys, values, mask=mask, **args)
        if self.ab:
            joint = joint_attention(
                queries, keys, values, mask=decision.joint_mask, **args
            )
            self._shadow(True, joint, served, queries, keys)
        return served

    def _shadow(self, straddle, joint, other, queries, keys):
        # AB counters advance only in end_block(), after the flags are materialised.
        self._ordinal += 1
        invalid = _invalid(joint, other)
        differ = False if invalid is True else _bits_differ(joint, other)
        self._pending.append(
            _Pending(
                straddle,
                invalid,
                differ,
                self._ordinal,
                queries.shape[2],
                keys.shape[-2],
                joint,
                other,
            )
        )

    def end_block(self):
        """Materialise the round's AB flags once, then advance the counters."""
        self._ordinal = 0
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        flags = [
            f for p in pending for f in (p.invalid, p.differ) if isinstance(f, mx.array)
        ]
        if flags:
            mx.eval(flags)  # ONE batched materialisation per round
        for entry in pending:
            self._counts[
                "verify_ab_straddle_blocks" if entry.straddle else "verify_ab_blocks"
            ] += 1
            invalid = (
                entry.invalid
                if isinstance(entry.invalid, bool)
                else bool(entry.invalid.item())
            )
            differ = (
                entry.differ
                if isinstance(entry.differ, bool)
                else bool(entry.differ.item())
            )
            if (
                invalid
            ):  # validity is separate from a bit difference: never a known positive
                self._counts["verify_ab_invalid"] += 1
                self._counts["verify_ab_mismatch"] += 1
                self._log_mismatch(entry)
            elif differ:
                if entry.straddle:
                    self._counts["verify_ab_straddle_mismatch"] += 1
                else:
                    self._counts["verify_ab_mismatch"] += 1
                    self._log_mismatch(entry)

    def discard_pending(self):
        """Drop this round's unmaterialised comparisons (an exception aborted the round): no
        counter advances and no array references are retained."""
        self._pending = []
        self._ordinal = 0

    def _log_mismatch(self, entry):
        shape = (entry.length, entry.key_length, str(entry.joint.dtype))
        if shape in self._logged_shapes:
            return
        self._logged_shapes.add(shape)
        try:
            max_abs = float(
                mx.max(
                    mx.abs(
                        entry.joint.astype(mx.float32) - entry.other.astype(mx.float32)
                    )
                ).item()
            )
        except Exception:  # noqa: BLE001 - shape mismatch: no elementwise diff
            max_abs = float("nan")
        line = (
            "mtp_verify_scan joint_v1 AB mismatch: "
            f"layer={entry.layer} length={entry.length} key_length={entry.key_length} "
            f"dtype={entry.joint.dtype} max_abs={max_abs:g}"
        )
        import logging

        logging.getLogger(__name__).warning(line)
        print(line, file=sys.stderr, flush=True)

    # ------------------------------------------------------------- counters
    def counters(self) -> dict:
        self.end_block()
        out = dict(self._counts)
        out[REASONS_KEY] = dict(self._reasons)
        return out

    snapshot = counters

    def since(self, snapshot: dict) -> dict:
        now = self.counters()
        out = {k: now[k] - snapshot.get(k, 0) for k in now if k != REASONS_KEY}
        before = snapshot.get(REASONS_KEY, {})
        out[REASONS_KEY] = {
            k: n - before.get(k, 0)
            for k, n in now[REASONS_KEY].items()
            if n - before.get(k, 0)
        }
        return out


def _rows_are_contiguous_runs(mask) -> bool:
    """Every row non-empty and a single contiguous run of True (rare path: only
    an incoming 4-D boolean mask reaches it; synchronises once)."""
    non_empty = mx.all(mx.any(mask, axis=-1))
    runs = mask[..., :1].astype(mx.int32).sum(-1) + (
        mask[..., 1:] & ~mask[..., :-1]
    ).astype(mx.int32).sum(-1)
    return bool((non_empty & mx.all(runs <= 1)).item())


def resolve_policy(scan: Optional[str], ab: bool = False):
    """``None`` for absent/``per_query`` (today's behaviour); a policy otherwise."""
    if scan in (None, "", "per_query"):
        if ab:
            raise ValueError("--mtp-verify-ab requires --mtp-verify-scan joint_v1")
        return None
    if scan == "joint_v1":
        return JointV1Policy(ab=ab)
    raise ValueError(
        f"unknown mtp verify scan {scan!r}; expected one of {POLICY_NAMES}"
    )


def _qualified_class():
    from .models.qwen3_5.language import Qwen3_5Attention

    return Qwen3_5Attention


def require_gpu():
    if not _gpu_enabled():
        _fail(f"default device is {mx.default_device()}, not the GPU; refusing")


def require_environment(
    *, draft_kind, kv_bits, kv_quant_scheme=None, tq4_mode=None
):  # scheme: informational only (unless tq4_mode)
    if draft_kind != "mtp":
        _fail(f"requires --draft-kind mtp (got {draft_kind!r}); refusing")
    # Effective-cache predicate (kv_quant.from_legacy / turboquant_enabled): with kv_bits None or 0
    # the worker builds a NATIVE cache whatever kv_quant_scheme says (the shipped first pick declares
    # scheme turboquant with kv_bits 0). Refuse only when the resolved cache WOULD be quantized.
    # Fork (M72): a resolved TQ4 mode serves the TQ4 layers itself; joint_v1 then serves only the
    # native last layer, so TurboQuant kv_bits 4 is accepted with it (and only with it).
    if (
        kv_bits
        and tq4_mode in ("m72_v1", "m72_exact")
        and str(kv_bits) in ("4", "4.0")
        and kv_quant_scheme == "turboquant"
    ):
        pass
    elif kv_bits:
        _fail(
            "quantized KV (kv_bits > 0, uniform or TurboQuant) is not supported; refusing"
        )
    if os.environ.get("MLX_SDPA_BLOCKS"):
        _fail("MLX_SDPA_BLOCKS is set (libmlx honours it, the plan mirror does not)")


def require_loaded_mtp_drafter(policy, draft_model, draft_kind):
    """After drafter resolution/compatibility handling: ``joint_v1`` serves only with a LOADED
    MTP drafter. A drafter that resolved to another kind, or the incompatibility fallback
    ``(None, None)``, must stop the load before READY (the verifier also serves suffix decoding).
    """
    if policy is not None and (draft_model is None or draft_kind != "mtp"):
        _fail(
            f"requires a loaded MTP drafter after resolution (draft_model "
            f"{'loaded' if draft_model is not None else 'absent'}, kind {draft_kind!r}); refusing"
        )


def apply_to_model(model, policy) -> int:
    """Stamp ``policy`` on ``model``, its language model and every qwen3_5
    attention module (the verifier reads the module). Refuses an unsupported
    family. Returns the number of stamped modules."""
    target, model_type, targets = _model_attention(model)
    if model_type != "qwen3_5" or not targets:
        _fail(
            f"no qualified verifier call sites (model_type={model_type!r}); "
            "only the qwen3_5 family is supported"
        )
    for module in targets:
        module.mtp_verify_policy = policy
    model.mtp_verify_policy = policy
    target.mtp_verify_policy = policy
    return len(targets)


def _model_attention(model):
    qualified = _qualified_class()
    target = getattr(model, "language_model", model)
    config = getattr(model, "config", None) or getattr(target, "config", None)
    modules = [m for _, m in target.named_modules() if type(m) is qualified]
    return target, getattr(config, "model_type", None), modules


class _SableProbeRejected(Exception):
    """A classified failure of the optional optimization."""

    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def log_sable_runtime_versions():
    from .version import __version__

    def safe(value):
        return value if re.fullmatch(r"[A-Za-z0-9._+-]{1,40}", value) else "unknown"

    try:
        mlx_version = version("mlx")
    except PackageNotFoundError:
        mlx_version = "unknown"
    print(
        f"SABLE_MTP_RUNTIME mlx_vlm={safe(__version__)} mlx={safe(mlx_version)}",
        file=sys.stderr,
        flush=True,
    )


def apply_sable_preference(model, *, preference, draft_model, draft_kind, kv_bits):
    """Select verification for a managed Sable worker after drafter resolution."""
    requested = {"joint-first": "joint-first", "per-query": "per_query"}[preference]
    # The drafter is required even when the joint optimization is disabled.
    require_loaded_mtp_drafter(True, draft_model, draft_kind)
    experimental = False

    def report(effective, reason):
        if reason not in _SABLE_REASONS:
            raise ValueError("Unclassified Sable verification result")
        print(
            f"SABLE_MTP_VERIFY requested={requested} effective={effective} "
            f"reason={reason} experimental={str(experimental).lower()}",
            file=sys.stderr,
            flush=True,
        )

    if preference == "per-query":
        report("per_query", "disabled")
        return None

    policy = JointV1Policy()
    live, mirror_ok = policy.refresh_device()
    identified = bool(re.fullmatch(r"applegpu_g[0-9]+[a-z]", live or ""))
    experimental = identified and live not in QUALIFIED_DOMAIN.device_classes
    if os.environ.get(SABLE_RETRY_ENV) == "probe_timeout":
        report("per_query", "probe_timeout")
        return None
    if not identified or not mirror_ok:
        report("per_query", "unsupported_device")
        return None
    if os.environ.get("MLX_SDPA_BLOCKS"):
        report("per_query", "dispatch_override")
        return None
    if kv_bits:
        report("per_query", "quantized_cache")
        return None
    policy.domain = replace(QUALIFIED_DOMAIN, device_classes=(live,))
    try:
        _run_sable_probe(model, policy)
    except _SableProbeRejected as rejected:
        report("per_query", rejected.reason)
        return None

    apply_to_model(model, policy)
    report("joint_v1", "experimental" if experimental else "qualified")
    return policy


def _sable_probe_cells(heads, kv_heads):
    """Sample stable regions and straddles through the initial dispatch transitions."""
    from .models.qwen3_5.language import _qwen3_5_sdpa_vector_plan as plan

    longest = VECTOR_QUERY_BOUND // (heads // kv_heads)
    # The pinned dispatch mirror first changes by key 4096 on every supported suffix.
    # Include changes to the two-pass block count, e.g. at key 1025 on suffix s.
    boundaries = []
    previous = plan(1, heads, kv_heads)
    for keys in range(2, 4097):
        current = plan(keys, heads, kv_heads)
        if current != previous:
            boundaries.append(keys)
            previous = current
    if not boundaries:
        raise _SableProbeRejected("unsupported_geometry")
    cells = []
    for length in range(MIN_LENGTH, longest + 1):
        cells.append((length, boundaries[0] - 1, "joint"))
        for i, boundary in enumerate(boundaries):
            cells.append((length, boundary + length - 2, "straddle"))
            if i == len(boundaries) - 1:
                keys = max(SELF_TEST_KEYS, boundary + length - 1)
                cells.append((length, keys, "joint"))
            elif boundary + length - 1 < boundaries[i + 1]:
                cells.append((length, boundary + length - 1, "joint"))
    return tuple(cells)


def _run_sable_probe(model, policy):
    from . import attention_policy as ap

    target, model_type, modules = _model_attention(model)
    if model_type != "qwen3_5" or not modules:
        raise _SableProbeRejected("unsupported_geometry")
    geometry = []
    for module in modules:
        heads, kv_heads = module.num_attention_heads, module.num_key_value_heads
        if (
            kv_heads <= 0
            or heads % kv_heads
            or heads // kv_heads not in policy.domain.gqa
            or module.head_dim != policy.domain.head_dim
        ):
            raise _SableProbeRejected("unsupported_geometry")
        geometry.append((heads, kv_heads, module.head_dim))

    # This ordinary model forward proves the loaded dtype. A failure here belongs to
    # model startup, and its watchdog must never request an optimization retry.
    with deadline(SELF_TEST_BUDGET_S, what="model dtype probe"):
        dtypes = ap._observe_query_dtypes(target, modules)
    if len(dtypes) != len(geometry) or any(
        dtype not in policy.domain.dtypes for dtype in dtypes
    ):
        raise _SableProbeRejected("unsupported_geometry")

    # The probe's dispatch counters are separate from the newly installed policy.
    probe = JointV1Policy(domain=policy.domain)
    probe._device = policy._device_state()
    with deadline(
        SELF_TEST_BUDGET_S, what="synthetic verification sweep", optional_sweep=True
    ):
        for (heads, kv_heads, head_dim), dtype in dict.fromkeys(zip(geometry, dtypes)):
            _compare_sable_probe_cells(probe, heads, kv_heads, head_dim, dtype)


def _compare_sable_probe_cells(policy, heads, kv_heads, head_dim, dtype):
    cache = _SelfTestCache()
    args = dict(cache=cache, scale=head_dim**-0.5)
    qualified = policy._device_state()[0] in QUALIFIED_DOMAIN.device_classes

    def compare(a, b, expected):
        if a.shape != expected.shape or a.dtype != expected.dtype:
            raise _SableProbeRejected("probe_invalid")
        bad = _invalid(a, b)
        if bad is True or bool(bad.item()):
            raise _SableProbeRejected("probe_invalid")
        return bool(_bits_differ(a, b).item())

    def check_managed_route(q, k, v, reference, mask, route, known_positive):
        if policy.classify(q, k, v, cache, mask).route != route:
            raise _SableProbeRejected("probe_unsupported")
        try:
            served = policy.attend(queries=q, keys=k, values=v, mask=mask, **args)
            if served is None:
                raise _SableProbeRejected("probe_unsupported")
            mx.eval(served)
            if known_positive:
                joint = joint_attention(q, k, v, mask=mask, **args)
                if not compare(joint, reference, q):
                    raise _SableProbeRejected("probe_mismatch")
        except (RuntimeError, ValueError) as exc:
            if (route == "joint" or known_positive) and str(exc).startswith(
                (
                    "[scaled_dot_product_attention] Received unsupported type ",
                    "[scaled_dot_product_attention] force_fused=True but no fused kernel is available: ",
                )
            ):
                raise _SableProbeRejected("probe_unsupported") from exc
            raise
        if compare(served, reference, q):
            raise _SableProbeRejected("probe_mismatch")

    for length, keys, route in _sable_probe_cells(heads, kv_heads):
        kq, kk, kv = mx.random.split(
            mx.random.key(SELF_TEST_SEED + length * 7919 + keys), 3
        )
        q = mx.random.normal((1, heads, length, head_dim), key=kq).astype(dtype)
        k = mx.random.normal((1, kv_heads, keys, head_dim), key=kk).astype(dtype)
        v = mx.random.normal((1, kv_heads, keys, head_dim), key=kv).astype(dtype)
        # Exercise the same mask forms admitted by the serve-time policy.
        contiguous = step_mask(length, keys) & (mx.arange(keys) >= 2)
        for mask in ("causal", contiguous):
            reference = per_query_attention(q, k, v, mask=mask, **args)
            mx.eval(reference)
            if (
                reference.shape != q.shape
                or reference.dtype != q.dtype
                or not bool(mx.all(mx.isfinite(reference)).item())
            ):
                raise VerifyScanError("MTP per-query probe returned invalid output")
            # Keep the qualified M58 straddle's known positive. On other devices,
            # straddles must take the reference path regardless of numerical agreement.
            known_positive = (
                qualified
                and keys == SELF_TEST_STRADDLE_PREFIX + 3
                and length == 3
                and isinstance(mask, str)
            )
            check_managed_route(q, k, v, reference, mask, route, known_positive)


def self_test(
    policy, *, heads, kv_heads, head_dim, dtype, force_calls=None
) -> SelfTestResult:
    """Identity and known-positive proof on synthetic arrays at the model's shape.

    (1) joint vs per-query bitwise identical at the largest eligible length on
    2048 keys; (2) one straddling cell (keys 1023..1025): the mirror must
    PREDICT the mismatch and it must occur. A raise, an unpredicted mismatch, or
    a predicted mismatch that does not occur is a failure; so is a non-GPU
    default device (no skip). Counters are untouched. Nothing here can interrupt a Metal
    call that never returns, so the whole test runs under a watchdog `deadline()` that
    terminates the worker with a nonzero exit; the router's readiness timeout is only the
    second guard.
    """
    with deadline(SELF_TEST_BUDGET_S):
        return _self_test(policy, heads, kv_heads, head_dim, dtype, force_calls)


def _self_test(policy, heads, kv_heads, head_dim, dtype, force_calls):
    started = time.perf_counter()
    policy.refresh_device()  # once per self-test, never per classify
    if force_calls is None:
        force_calls = _gpu_enabled()
    if not force_calls:
        _fail(f"default device is {mx.default_device()}, not the GPU; refusing")
    gqa = heads // kv_heads
    longest = VECTOR_QUERY_BOUND // gqa
    cache = _SelfTestCache()
    scale = head_dim**-0.5

    def cell(length, key_length):
        # a fixed LOCAL key: the global RNG state is never read or advanced (D7), so workers
        # under either policy start serving from identical RNG state
        kq, kk, kv_ = mx.random.split(
            mx.random.key(SELF_TEST_SEED + length * 7919 + key_length), 3
        )
        q = mx.random.normal((1, heads, length, head_dim), key=kq).astype(dtype)
        k = mx.random.normal((1, kv_heads, key_length, head_dim), key=kk).astype(dtype)
        v = mx.random.normal((1, kv_heads, key_length, head_dim), key=kv_).astype(dtype)
        decision = policy.classify(q, k, v, cache, "causal")
        return q, k, v, decision

    def both(q, k, v, length, key_length):
        """True when the two paths differ at the representation level on VALID outputs. A shape or
        dtype error or any non-finite value ALWAYS rejects (never a "difference")."""
        try:
            joint = joint_attention(q, k, v, cache=cache, scale=scale, mask="causal")
            other = per_query_attention(q, k, v, cache=cache, scale=scale, mask=None)
            mx.eval(joint, other)
        except Exception as exc:  # noqa: BLE001 - any raise is fatal
            _fail(f"self-test failed at length={length} keys={key_length}: {exc}")
        bad = _invalid(joint, other)
        if bad is True or bool(bad.item()):
            _fail(
                f"self-test: invalid output (shape/dtype/non-finite) at length={length} "
                f"keys={key_length}"
            )
        return bool(_bits_differ(joint, other).item())

    q, k, v, decision = cell(max(longest, MIN_LENGTH), SELF_TEST_KEYS)
    if longest < MIN_LENGTH or decision.route != "joint":
        _fail(
            "self-test: no eligible cell for this model shape "
            f"(heads={heads} kv_heads={kv_heads} head_dim={head_dim} dtype={dtype}; "
            f"route={decision.route} reason={decision.reason})"
        )
    if both(q, k, v, longest, SELF_TEST_KEYS):
        _fail(
            f"self-test: joint vs per-query NOT bitwise identical at length={longest} "
            f"keys={SELF_TEST_KEYS}"
        )
    length = min(3, longest)
    key_length = SELF_TEST_STRADDLE_PREFIX + length
    q, k, v, decision = cell(length, key_length)
    predicted = decision.route == "straddle"
    occurred = both(q, k, v, length, key_length)
    if predicted and not occurred:
        _fail("self-test: straddle predicted but the mismatch did not occur")
    if occurred and not predicted:
        _fail("self-test: unpredicted mismatch at the straddle cell (mirror wrong)")
    if not predicted:
        _fail("self-test: the straddle cell is not a known positive on this device")
    elapsed = time.perf_counter() - started
    if elapsed > SELF_TEST_BUDGET_S:
        _fail(f"self-test took {elapsed:.1f}s (budget {SELF_TEST_BUDGET_S:.0f}s)")
    return SelfTestResult(2, elapsed)


class _SelfTestCache:
    """A native cache stand-in: no `bits`, not TurboQuant."""


def self_test_model(model, policy, **kwargs) -> list:
    """Run the self-test once per distinct (heads, kv_heads, head_dim, dtype),
    with the query dtype read where the attention computes it (M57 probe)."""
    from . import attention_policy as ap

    qualified = _qualified_class()
    target = getattr(model, "language_model", model)
    modules = [m for _, m in target.named_modules() if type(m) is qualified]
    with deadline(
        SELF_TEST_BUDGET_S
    ):  # the dtype probe AND every cell share one deadline
        dtypes = ap._observe_query_dtypes(target, modules)
        dims = []
        for module, dtype in zip(modules, dtypes):
            if dtype is None:
                _fail(
                    "self-test dtype probe saw no attention call on a qualified module"
                )
            cell = (
                module.num_attention_heads,
                module.num_key_value_heads,
                module.head_dim,
                dtype,
            )
            if cell not in dims:
                dims.append(cell)
        return [
            self_test(policy, heads=h, kv_heads=kv, head_dim=hd, dtype=dt, **kwargs)
            for h, kv, hd, dt in dims
        ]
