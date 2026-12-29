#!/usr/bin/env python3
"""M87 stage 3, acceptance A2: rows joining and leaving a batch, measured.

Loads a model and runs the batch engine in-process on one schedule fixed by
step counts: rows of ordinary text (fixed seeds, greedy), each inserted at a
fixed engine step and leaving after a fixed number of tokens.  Every join and
leave of the decode batch (``GenerationBatch.extend`` / ``filter``) opens a
window, with no wait for the GPU: what is still in flight (a decode step, a
prefill chunk) belongs to it, as on a server.  The window has two phases, the
change (until it returns, the pending work it drains included) and the step
(until the first decode step after it has completed); for each it writes the
raw peak, the memory and cache bytes around it and the charge
``apc_admission.WorkerAdmission`` holds in that phase for the same rows.

It uses only what the released commit has too (``PYTHONPATH`` decides which
``mlx_vlm`` runs), so the same file measures the base and the repair::

    python dev/m87s3_join_check.py --model <path> --out base.json [--limit-gb 45]
    python dev/m87s3_join_check.py --compare base.json repair.json

``--compare`` prints the verdict of A2: token ids equal; in every phase of
every window of the second file the peak above the larger group (both sides
of a join, or the group before or after) within one layer of that group's
rows plus one row of it plus 64 MiB, and its raw peak above the base (the
memory before any row, workspace included) within the charge in force in
that phase; a missing window, phase or charge fails; and the first file has
to break the bound (else the comparison proves nothing).  Exit 0 only when
all hold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from types import MethodType, SimpleNamespace

#: A2: the slack beside one layer of the larger group's rows plus one row.
SLACK_BYTES = 64 << 20

#: The group key of an ordinary request (the server's ``_ordinary_key``).
_KEY = ("ordinary",)

#: Words of the generated prompts (any ordinary text would do; fixed).
_WORDS = (
    "the of and to in a is that for it as was with be by on not he this are or "
    "his from at which but have an they you were her she there been one all we "
    "their can has more when will would no if so what up out about into than "
    "them only other new some could time these two may first then do any like "
    "my now over such our man me even most made after also did many before must "
    "through back years where much your way well down should because each just "
    "those people how too little state good very make world still own see men "
    "work long get here between both life being under never day same another "
    "know while last might us great old year off come since against go came "
    "right used take three river garden letter morning window market winter"
).split()


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model")
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2, metavar=("BASE", "REPAIR"))
    p.add_argument("--limit-gb", type=float, default=None, help="mx memory limit")
    p.add_argument(
        "--cache-limit-gb", type=float, default=2.0, help="the served allowance"
    )
    p.add_argument("--lengths", default="2048,8192,32768")
    p.add_argument("--insert-steps", default="0,4,8")
    p.add_argument("--max-tokens", default="320,200,16", help="tokens per row")
    p.add_argument("--seed", type=int, default=87)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--state-digests", action="store_true")
    # The worker's own option names (``mlx_vlm.server.cli``).
    p.add_argument("--kv-bits", type=float, default=None)
    p.add_argument("--kv-key-bits", type=float, default=None)
    p.add_argument("--kv-value-bits", type=float, default=None)
    p.add_argument("--kv-quant-scheme", default="turboquant")
    p.add_argument("--kv-quant-mode", default="mse")
    p.add_argument("--kv-group-size", type=int, default=64)
    p.add_argument("--kv-prealloc-tokens", type=int, default=None)
    p.add_argument("--max-kv-size", type=int, default=None)
    p.add_argument("--quantized-kv-start", type=int, default=0)
    p.add_argument("--prefill-step-size", type=int, default=2048)
    p.add_argument("--attention-policy", default="auto")
    p.add_argument("--tq4-attention", default="off")
    return p.parse_args(argv)


def _ints(text):
    return [int(x) for x in str(text).split(",") if x.strip()]


def _environment(args) -> None:
    """The worker's environment for the options that it reads from there."""
    os.environ["MLX_VLM_ATTENTION_POLICY"] = args.attention_policy
    os.environ["MLX_VLM_TQ4_ATTENTION"] = args.tq4_attention
    os.environ["TQ_KV_QUANT_MODE"] = args.kv_quant_mode
    if args.max_kv_size is not None:
        os.environ["MAX_KV_SIZE"] = str(args.max_kv_size)
    if args.kv_prealloc_tokens is not None:
        os.environ["KV_PREALLOC_TOKENS"] = str(args.kv_prealloc_tokens)


def prompts_from_text(tokenizer, lengths, seed):
    """Token ids of ordinary text, ``lengths[i]`` each, from fixed seeds."""
    out = []
    for i, n in enumerate(lengths):
        rnd, ids = random.Random(seed + i), []
        while len(ids) < n:
            words = [rnd.choice(_WORDS) for _ in range(200)]
            text = ". ".join(" ".join(words[j : j + 12]) for j in range(0, 200, 12))
            ids += list(tokenizer.encode(text + ". "))
        out.append(ids[:n])
    return out


# -- what the caches hold ---------------------------------------------------
def _arrays(obj, seen, depth=0):
    import mlx.core as mx

    if id(obj) in seen or depth > 12:
        return
    seen.add(id(obj))
    if isinstance(obj, mx.array):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _arrays(item, seen, depth + 1)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _arrays(item, seen, depth + 1)
    elif hasattr(obj, "__dict__") and type(obj).__name__.endswith(
        ("Cache", "CacheList")
    ):
        yield from _arrays(vars(obj), seen, depth + 1)


def cache_bytes(prompt_cache) -> int:
    """Bytes of every array a prompt-cache list holds, each buffer once."""
    return sum(int(a.nbytes) for a in _arrays(list(prompt_cache or ()), set()))


def layer_bytes(prompt_cache):
    return [cache_bytes([entry]) for entry in prompt_cache or ()]


def capacities(prompt_cache):
    """(rows, tokens of storage) of every TurboQuant and plain KV entry."""
    from mlx_vlm import turboquant as tq
    from mlx_vlm.models import cache

    out = []
    for entry in prompt_cache or ():
        keys = getattr(entry, "keys", None)
        if isinstance(entry, tq.BatchTurboQuantKVCache) and keys is not None:
            out.append((entry.batch_size, tq._state_length(keys)))
        elif isinstance(entry, cache.BatchKVCache) and keys is not None:
            out.append((int(keys.shape[0]), int(keys.shape[2])))
    return out


def row_digests(batch):
    """Per uid: a digest of the row's used state and its next token."""
    import mlx.core as mx
    import numpy as np

    from mlx_vlm import turboquant as tq

    def leaves(x):
        if isinstance(x, mx.array):
            return [x]
        if isinstance(x, (list, tuple)):
            return [y for z in x for y in leaves(z)]
        return []

    def digest(h, a):
        a = mx.contiguous(a)
        if a.dtype == mx.bfloat16:
            a = a.astype(mx.float32)
        mx.eval(a)
        h.update(str(a.shape).encode())
        h.update(np.array(a).tobytes())

    out = {}
    tokens = getattr(batch, "_next_tokens", None)
    for b, uid in enumerate(batch.uids):
        h = hashlib.sha256()
        for entry in batch.prompt_cache:
            if isinstance(entry, tq.BatchTurboQuantKVCache):
                if entry.keys is None:
                    continue
                left = int(entry.left_padding[b].item())
                for state in (entry.keys, entry.values):
                    for a in leaves(tq._slice_state(state, entry._idx)):
                        digest(h, a[b : b + 1, :, left:])
                digest(h, entry.offset[b : b + 1])
                h.update(str(entry._idx - left).encode())
            else:
                for a in leaves(getattr(entry, "cache", None) or ()):
                    digest(h, a[b : b + 1])
        if tokens is not None:
            digest(h, tokens[b : b + 1])
        out[str(uid)] = h.hexdigest()
    return out


# -- the ledger -------------------------------------------------------------
class _Ledger:
    """``WorkerAdmission`` over a stub pool sized from the served layout."""

    def __init__(self, model, capacity, kv_options, prefill_step):
        from mlx_vlm import apc_admission, apc_serial

        floor = apc_serial.measure_floor_bytes(model, capacity, **kv_options)
        pinned = apc_serial.measure_pinned_floor_bytes(model, capacity, **kv_options)
        measure_layer = getattr(apc_serial, "measure_layer_floor_bytes", None)
        layer = measure_layer(model, capacity, **kv_options) if measure_layer else 0
        layer, elements = layer if isinstance(layer, tuple) else (layer, 0)
        workspace = None
        try:
            from mlx_vlm.turboquant import _metal_available

            workspace = apc_serial.serial_step_workspace(
                model,
                capacity,
                prefill_step,
                kv_bits=kv_options.get("kv_bits"),
                kv_key_bits=kv_options.get("kv_key_bits"),
                kv_value_bits=kv_options.get("kv_value_bits"),
                kv_quant_scheme=kv_options.get("kv_quant_scheme"),
                tq4_mode=os.environ.get("MLX_VLM_TQ4_ATTENTION"),
                attention_policy=os.environ.get("MLX_VLM_ATTENTION_POLICY"),
                host_kernels=not _metal_available(),
            )
        except Exception as error:  # recorded: the charge is KV only then
            print(f"no step workspace bound: {error}", file=sys.stderr)
        pool = SimpleNamespace(
            floor_bytes=floor,
            pinned_floor_bytes=pinned,
            layer_floor_bytes=layer,
            decode_kv_elements=elements,
            workspace=workspace,
            limit_bytes=1 << 62,
            reserve_bytes=0,
            make_room=lambda nbytes: True,
            hold_cache_limit=lambda: None,
            release_cache_limit=lambda: None,
            windows=None,
        )
        for name in ("step_workspace", "prefill_workspace"):
            method = getattr(apc_serial.SerialSlotPool, name)
            setattr(pool, name, MethodType(method, pool))
        self.sizes = {"floor": floor, "pinned": pinned, "layer": layer}
        self.sizes.update(decode_kv_elements=elements)
        self.sizes["workspace_bound"] = workspace is not None
        self.ledger = apc_admission.WorkerAdmission(pool, model)
        self.active, self.charges = {}, {}
        self.ledger.groups = {_KEY: (None, self.active)}

    def admit(self, uid, prompt_tokens, max_tokens):
        charge = self.ledger.charge_for(
            prompt_tokens=prompt_tokens, max_tokens=max_tokens, key=_KEY
        )
        assert self.ledger.decide(charge, None) == "admit"
        self.active[uid] = {}
        charge.bind(uid, self.active[uid])
        self.charges[uid] = charge

    def first_token(self, uid):
        """The server gives a row's prompt part back at its first token."""
        given_back = getattr(self.ledger, "first_token", None)
        if given_back is not None and uid in self.charges:
            given_back(self.charges[uid])

    def leave(self, uid):
        self.active.pop(uid, None)

    def held(self) -> int:
        led = self.ledger
        return sum(c.nbytes for c in led.charges) + sum(e[1] for e in led.lingering)


# -- the run ----------------------------------------------------------------
def run(
    model,
    processor,
    prompts,
    insert_steps,
    max_tokens,
    *,
    kv_options,
    floor,
    prefill_step_size,
    max_steps=5000,
    digests=False,
    ledger=True,
):
    """Run the schedule; returns the record (JSON-ready)."""
    import mlx.core as mx

    from mlx_vlm.generate import ar

    lm = getattr(model, "language_model", model)
    tokenizer = getattr(processor, "tokenizer", processor)

    class _Never:  # rows end by their budget only
        def __call__(self, token):
            return False

        def add_eos_token_ids(self, ids):
            pass

    saved_stop = getattr(tokenizer, "stopping_criteria", None)
    tokenizer.stopping_criteria = _Never()
    mx.synchronize()
    base = int(mx.get_active_memory())
    led = None
    if ledger:
        widest = max(len(p) + m for p, m in zip(prompts, max_tokens))
        capacity = max(int(floor or 0), widest)
        led = _Ledger(model, capacity, kv_options, prefill_step_size)
        mx.synchronize()
        base = int(mx.get_active_memory())
    engine = ar.BatchGenerator(
        lm,
        processor,
        stop_tokens=set(),
        kv_prealloc_tokens=floor,
        prefill_step_size=prefill_step_size,
        greedy_sampling=True,
        manage_wired_limit=False,
        **kv_options,
    )
    record = {
        "base_active": base,
        "windows": [],
        "tokens": {},
        "rows": [],
        "row_bytes": None,
        "layer_bytes": None,
        "lone_capacity": None,
        "sizes": None if led is None else led.sizes,
    }
    state = {"window": None, "decode": 0}
    cls = ar.GenerationBatch
    orig_extend, orig_filter = cls.extend, cls.filter

    def opened(kind, batch, other=None):
        # No wait for the GPU: what is in flight (the pending decode step, the
        # joiner's last prefill chunk) belongs to the window, as on a server.
        held = None if led is None else led.held()
        w = state["window"]
        if w is not None:  # a second change before the next decode step
            w["kinds"].append(kind)
            if held is not None:
                w["charge_change"] = min(w["charge_change"], held)
            return w
        kv_before = cache_bytes(batch.prompt_cache)
        rows_before = len(batch.uids)
        if other is not None:
            kv_before += cache_bytes(other.prompt_cache)
            rows_before += len(other.uids)
        w = {
            "kinds": [kind],
            "decode_step": state["decode"],
            "active_before": int(mx.get_active_memory()),
            "kv_before": kv_before,
            "rows_before": rows_before,
            "charge_change": held,
        }
        mx.reset_peak_memory()
        state["window"] = w
        return w

    def changed(w, batch):
        if digests:
            w["digests_change"] = row_digests(batch)
        mx.synchronize()  # the phase ends when its work has completed
        w["peak_change"] = max(w.get("peak_change", 0), int(mx.get_peak_memory()))
        w["kv_change_end"] = cache_bytes(batch.prompt_cache)
        mx.reset_peak_memory()

    def extend(self, other):
        if not (len(self.uids) and len(other.uids)):
            return orig_extend(self, other)
        w = opened("join", self, other)
        out = orig_extend(self, other)
        changed(w, self)
        return out

    def filter(self, keep):
        if not (len(keep) < len(self.uids) and len(keep)):
            return orig_filter(self, keep)
        w = opened("leave", self)
        out = orig_filter(self, keep)
        changed(w, self)
        return out

    cls.extend, cls.filter = extend, filter
    uids = {}
    started = time.perf_counter()
    try:
        for step in range(max_steps):
            for i, at in enumerate(insert_steps):
                if at == step:
                    # As the server's ``_gpu_embed``: the engine reads embeddings.
                    embed = model.get_input_embeddings(mx.array([prompts[i]]), None)
                    kwargs = {k: v for k, v in embed.to_dict().items() if v is not None}
                    (uid,) = engine.insert(
                        [prompts[i]], max_tokens=[max_tokens[i]], prompt_kwargs=[kwargs]
                    )
                    uids[uid] = i
                    record["rows"].append(
                        {
                            "row": i,
                            "uid": uid,
                            "tokens": len(prompts[i]),
                            "max_tokens": max_tokens[i],
                            "insert_step": step,
                        }
                    )
                    if led is not None:
                        led.admit(uid, len(prompts[i]), max_tokens[i])
            state["decode"] = step
            w = state["window"]
            in_force = None if led is None else led.held()  # during this step
            responses = engine.decode_step()
            for r in responses:
                if getattr(r, "token", None) is not None:
                    row = record["tokens"].setdefault(str(uids[r.uid]), [])
                    if not row and led is not None:
                        led.first_token(r.uid)
                    row.append(int(r.token))
                if r.finish_reason is not None and led is not None:
                    led.leave(r.uid)
            if w is not None and w is state["window"] and "peak_change" in w:
                # The step phase: from the change's end until the first decode
                # step on the changed group has completed (it runs in flight).
                mx.synchronize()
                batch = engine._generation_batch
                w["peak_step"] = int(mx.get_peak_memory())
                w["active_after"] = int(mx.get_active_memory())
                w["kv_after"] = cache_bytes(batch.prompt_cache)
                w["rows_after"] = len(batch.uids)
                w["capacities"] = capacities(batch.prompt_cache)
                w["charge_step"] = in_force
                if digests:
                    w["digests_step"] = row_digests(batch)
                state["window"] = None
                record["windows"].append(w)
            engine.prefill_step()
            if led is not None:  # the server's order after each step
                led.ledger.stepped(_KEY)
                led.ledger.settle()
            batch = engine._generation_batch
            if record["row_bytes"] is None and len(batch.uids) == 1:
                mx.synchronize()
                record["row_bytes"] = cache_bytes(batch.prompt_cache)
                record["layer_bytes"] = max(layer_bytes(batch.prompt_cache))
                record["lone_capacity"] = capacities(batch.prompt_cache)
            if not engine.has_work and step > max(insert_steps):
                break
        record["steps"] = step + 1
    finally:
        cls.extend, cls.filter = orig_extend, orig_filter
        tokenizer.stopping_criteria = saved_stop
        engine.close()
    record["seconds"] = round(time.perf_counter() - started, 2)
    record["floor"] = floor
    return record


def provenance():
    import mlx.core as mx

    import mlx_vlm

    path = os.path.dirname(os.path.abspath(mlx_vlm.__file__))
    commit = None
    try:
        commit = (
            subprocess.run(
                ["git", "-C", path, "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            or None
        )
    except Exception:
        pass
    return {
        "mlx": getattr(mx, "__version__", None),
        "mlx_vlm": getattr(mlx_vlm, "__version__", None),
        "mlx_vlm_path": path,
        "mlx_vlm_commit": commit,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


# -- the verdict ------------------------------------------------------------
_PHASES = ("change", "step")


def phase_above(w, phase):
    """A phase's peak above everything outside the caches at the window's
    start and above the larger group (both sides of a join, or the group
    before or after a change)."""
    outside = w["active_before"] - w["kv_before"]
    group = max(w["kv_before"], w["kv_change_end"], w["kv_after"])
    return w["peak_" + phase] - outside - group


def window_bound(record, w, slack=SLACK_BYTES) -> int:
    """A1: one layer of the larger group's rows, plus one row of it, plus
    ``slack``."""
    rows = max(w["rows_before"], w["rows_after"])
    return int(record["layer_bytes"]) * (rows + 1) + slack


def phase_short(record, w, phase):
    """How far a phase's raw peak (above the memory before any row,
    workspace included) is above the charge in force in it (<= 0: covered)."""
    return w["peak_" + phase] - record["base_active"] - w["charge_" + phase]


def missing(record):
    """What the verdict cannot read (each one fails it)."""
    out = [] if record.get("windows") else ["no window"]
    if not record.get("layer_bytes"):
        out.append("no layer size")
    for i, w in enumerate(record.get("windows") or ()):
        keys = ["peak_" + p for p in _PHASES] + ["charge_" + p for p in _PHASES]
        keys += ["active_before", "kv_before", "kv_change_end", "kv_after"]
        out += [f"window {i}: {k}" for k in keys if w.get(k) is None]
    return out


def compare(base, repair, slack=SLACK_BYTES):
    """(ok, lines): the verdict of A2."""
    lines, ok = [], True
    same = base["tokens"] == repair["tokens"]
    lines.append(f"token ids equal: {same}")
    ok &= same
    gaps = {"base": missing(base), "repair": missing(repair)}
    for name, gap in gaps.items():
        if gap:
            lines.append(f"{name} lacks: {', '.join(gap)}")
    ok &= not any(gaps.values())
    if any(gaps.values()):
        lines.append("A2: FAIL")
        return False, lines
    mib = 2**20
    for name, rec in (("base", base), ("repair", repair)):
        for w in rec["windows"]:
            bound = window_bound(rec, w, slack)
            for phase in _PHASES:
                lines.append(
                    f"{name} step {w['decode_step']} {'+'.join(w['kinds'])} "
                    f"rows {w['rows_before']}->{w['rows_after']} {phase}: above the "
                    f"group {phase_above(w, phase) / mib:.1f} MiB (bound "
                    f"{bound / mib:.1f}), raw peak beyond the charge "
                    f"{phase_short(rec, w, phase) / mib:.1f} MiB"
                )

    def phases(rec):
        return [(w, p) for w in rec["windows"] for p in _PHASES]

    within = all(
        phase_above(w, p) <= window_bound(repair, w, slack) for w, p in phases(repair)
    )
    covered = all(phase_short(repair, w, p) <= 0 for w, p in phases(repair))
    old = any(phase_above(w, p) > window_bound(base, w, slack) for w, p in phases(base))
    lines.append(f"repair within the bound in every phase: {within}")
    lines.append(f"repair's charge covers the raw peak in every phase: {covered}")
    lines.append(f"base breaks the bound (the known positive): {old}")
    ok &= within and covered and old
    lines.append("A2: PASS" if ok else "A2: FAIL")
    return ok, lines


def main(argv=None):
    args = _parse(argv)
    if args.compare:
        with open(args.compare[0]) as f:
            base = json.load(f)
        with open(args.compare[1]) as f:
            repair = json.load(f)
        ok, lines = compare(base, repair)
        print("\n".join(lines))
        return 0 if ok else 1
    if not args.model or not args.out:
        print("--model and --out are required (or --compare)", file=sys.stderr)
        return 2
    _environment(args)
    import mlx.core as mx

    from mlx_vlm import load

    if args.limit_gb is not None:
        mx.set_memory_limit(int(args.limit_gb * (1 << 30)))
    mx.set_cache_limit(int(args.cache_limit_gb * (1 << 30)))
    model, processor = load(args.model)
    tokenizer = getattr(processor, "tokenizer", processor)
    lengths = _ints(args.lengths)
    prompts = prompts_from_text(tokenizer, lengths, args.seed)
    kv_options = {
        "kv_bits": args.kv_bits,
        "kv_key_bits": args.kv_key_bits,
        "kv_value_bits": args.kv_value_bits,
        "kv_quant_scheme": args.kv_quant_scheme,
        "kv_group_size": args.kv_group_size,
        "quantized_kv_start": args.quantized_kv_start,
    }
    record = run(
        model,
        processor,
        prompts,
        _ints(args.insert_steps),
        _ints(args.max_tokens),
        kv_options=kv_options,
        floor=args.kv_prealloc_tokens,
        prefill_step_size=args.prefill_step_size,
        max_steps=args.max_steps,
        digests=args.state_digests,
    )
    record["options"] = vars(args)
    record["provenance"] = provenance()
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)
    windows, steps = len(record["windows"]), record["steps"]
    print(f"wrote {args.out}: {windows} windows, {steps} steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
