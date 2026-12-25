"""M87 stage 2, scope 7: the memory limit covers every request of the worker.

Under the serial policy the batch engine runs without an APC manager, so its
rows used to allocate outside the pool's limit.  ``WorkerAdmission`` is the one
ledger both routes ask:

* work outside the pool (a batch row, an inline chat the pool cannot take) is
  charged, before its first model work, the most it can add until it ends
  (``charge_for``), and room is made in scope 4's order (``decide``);
* the pool's own checks count the part of those charges the rows have not
  allocated yet (``outstanding``, through ``SerialSlotPool.pending``);
* what does not fit now but would fit once the running rows end waits; what
  would not fit even then is refused with stage 1's capacity error.

All methods run on the GPU thread.
"""

from dataclasses import dataclass
from typing import Any, List, Optional

import mlx.core as mx

#: A batch row's KV is resident twice at the moments the engine rebuilds its
#: batch cache: joining a row concatenates (the merged cache and both inputs
#: live at once), a row that ends is filtered out by a copy, and a cache
#: without a full floor grows by concatenation.  Each copy is at most the
#: rows' steady size, so twice the steady size bounds them.
ROW_TRANSIENT = 2

#: Bytes per activation: every tower activation is counted as fp32 (the served
#: towers run in fp16 / bf16).
_ACTIVATION = 4

#: A medium whose tower config names no width or depth: charged this many times
#: the bytes of the arrays it reads (no bound can be derived; see the report).
UNBOUNDED_TOWER_FACTOR = 64

#: Copies of the input array a tower's patch embedding holds at once (a cast
#: and a reshape for the convolution).
_INPUT_COPIES = 2

#: Allocation rounding and small temporaries of a tower call.
_TOWER_SLACK = 4 << 20

_VISION_ARRAYS = ("pixel_values", "pixel_values_videos")
_GRIDS = {"pixel_values": "image_grid_thw", "pixel_values_videos": "video_grid_thw"}
_AUDIO_ARRAYS = ("input_features", "input_values", "audio_input_ids")


def _int(config: Any, *names: str) -> int:
    for name in names:
        value = getattr(config, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return 0


def _items(array: Any, grid: Any, patch: int) -> Optional[List[int]]:
    """Patch count per medium a tower attends within (None: unknown)."""
    if grid is not None:
        rows = [[int(v) for v in row] for row in grid.tolist()]
        return [t * h * w for t, h, w in rows]
    shape = tuple(int(n) for n in array.shape)
    if len(shape) == 4 and patch:  # (B, C, H, W)
        b, _, h, w = shape
        return [-(-h // patch) * -(-w // patch) + 1] * b
    if len(shape) == 5 and patch:  # (B, T, C, H, W)
        b, t, _, h, w = shape
        return [t * (-(-h // patch) * -(-w // patch) + 1)] * b
    if len(shape) == 3:  # (B, patches, dim) or (B, mel, frames)
        return [max(shape[1], shape[2])] * shape[0]
    if len(shape) == 2:  # packed patches (N, dim), or ids (B, L)
        return [max(shape)]
    return None


def _tower_bytes(tower: Any, items: List[int], out_width: int) -> int:
    """An upper bound of one tower call over ``items`` (patches per medium).

    Every layer's output is kept (a tower may keep any of them for feature
    selection), one layer is in flight (its projections and MLP), each medium
    attends within itself (scores and probabilities), and the merged output
    lands in a text-width copy.
    """
    width = _int(tower, "hidden_size", "embed_dim", "d_model", "width")
    layers = _int(tower, "depth", "num_hidden_layers", "encoder_layers", "num_layers")
    if not width or not layers:
        return -1
    heads = _int(tower, "num_heads", "num_attention_heads", "encoder_attention_heads")
    inter = _int(tower, "intermediate_size", "encoder_ffn_dim") or 4 * width
    out = max(_int(tower, "out_hidden_size", "projection_dim"), out_width, width)
    n = sum(items)
    kept = (layers + 8) * n * width
    flight = n * (8 * width + 3 * inter)
    scores = 2 * max(1, heads) * sum(i * i for i in items)
    merged = 2 * n * out
    return _ACTIVATION * (kept + flight + scores + merged) + _TOWER_SLACK


def media_bytes(model: Any, inputs: Optional[dict]) -> int:
    """The towers' workspace for the media in ``inputs`` (0: none).

    Derived from the model config and the admitted arrays only: the patch
    count per medium (grids where the processor gives them, else the pixel
    shape and the patch size), the tower's width, heads, MLP width and depth.
    A tower whose config names no width or depth is charged
    ``UNBOUNDED_TOWER_FACTOR`` times the bytes of the arrays it reads.
    """
    if not inputs:
        return 0
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    out_width = _int(text, "hidden_size")
    total = 0
    for names, tower in (
        (_VISION_ARRAYS, getattr(config, "vision_config", None)),
        (_AUDIO_ARRAYS, getattr(config, "audio_config", None)),
    ):
        for name in names:
            array = inputs.get(name)
            if not isinstance(array, mx.array):
                continue
            patch = _int(tower, "patch_size", "spatial_patch_size")
            items = _items(array, inputs.get(_GRIDS.get(name, "")), patch)
            bound = -1 if items is None else _tower_bytes(tower, items, out_width)
            if bound < 0:
                bound = UNBOUNDED_TOWER_FACTOR * int(array.nbytes) + _TOWER_SLACK
            else:
                # The patch embedding reads the array as fp32 and reshapes it.
                bound += _INPUT_COPIES * _ACTIVATION * int(array.size)
            total += bound
    return total


def engine_bytes(engine: Any) -> int:
    """What a batch engine's caches hold now: every array of its decode batch's
    and its prompt batch's cache leaves, each buffer once.  Reads ``nbytes``
    only, so nothing is evaluated."""
    from .apc_serial import cache_leaves

    seen, total = set(), 0

    def walk(obj, depth=0):
        nonlocal total
        if id(obj) in seen or depth > 8:
            return
        seen.add(id(obj))
        if isinstance(obj, mx.array):
            total += int(obj.nbytes)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                walk(item, depth + 1)
        elif isinstance(obj, dict):
            for item in obj.values():
                walk(item, depth + 1)
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            if not callable(obj):
                walk(vars(obj), depth + 1)

    for name in ("_generation_batch", "_prompt_batch"):
        cache = getattr(getattr(engine, name, None), "prompt_cache", None)
        if cache:
            for _, leaf in cache_leaves(cache):
                walk(leaf)
    return total


@dataclass(eq=False)
class Charge:
    """One admitted request's reservation: the most it can add until it ends."""

    nbytes: int
    #: The row's KV width in tokens (prompt + budget, at least its batch's).
    width: int
    #: The batch group's key; None for inline work (it runs to its end at once).
    key: Any = None
    uid: Any = None
    info: Optional[dict] = None
    #: The server's per-request state (windows and report).
    owner: Any = None

    def bind(self, uid, info) -> None:
        self.uid, self.info = uid, info


class WorkerAdmission:
    """The charges of the worker's work outside the pool, under the pool's limit.

    ``groups`` is the worker's ``{key: (engine, active)}``: a charge holds
    while its row is in its group's ``active``, and the bytes the group's
    engine holds are the part of the group's charges already allocated.
    """

    def __init__(self, pool, model: Any):
        self.pool = pool
        self.model = model
        self.charges: List[Charge] = []
        self.groups: dict = {}
        #: Paused continuations' server state, by session: their charge ended at
        #: the pause, and resuming is admitted like new work.
        self.paused: dict = {}
        #: Bumped whenever a charge is admitted or released: a waiter is
        #: retried only then (room appears when a charge ends).
        self.version = 0
        pool.admission = self

    # -- the charge ---------------------------------------------------------
    def row_bytes(self, tokens: int) -> int:
        """One row's KV at ``tokens``: the pool's measured floor at the
        capacity, scaled up for a row wider than it (rounded to the step)."""
        floor = int(self.pool.floor_bytes)
        workspace = self.pool.workspace
        capacity = int(getattr(workspace, "capacity", 0) or 0)
        width = -(-max(1, int(tokens)) // 256) * 256
        if capacity and width > capacity:
            return -(-floor * width // capacity)
        return floor

    def charge_for(
        self,
        *,
        prompt_tokens: int,
        max_tokens: Optional[int],
        inputs: Optional[dict] = None,
        key: Any = None,
        media: bool = True,
    ) -> Charge:
        """The most a request adds until it ends.

        KV as the engine allocates it: ``ROW_TRANSIENT`` rows at its width
        (the full-capacity floor where it is set, whatever the row's length;
        the batch's widest row otherwise, since rows are padded), plus the
        widening of the rows beside it when it is the widest; the larger of
        its prefill chunk's and its decode step's workspace; its prompt
        embeddings; and its towers (``media_bytes``) when ``media``.
        """
        pool = self.pool
        prompt = max(1, int(prompt_tokens or 0))
        tokens = prompt + max(0, int(max_tokens or 0))
        peers = [c for c in self.charges if key is not None and c.key == key]
        width = max([tokens] + [c.width for c in peers])
        row = self.row_bytes(width)
        widen = sum(max(0, row - self.row_bytes(c.width)) for c in peers)
        work = max(
            pool.prefill_workspace(prompt, prompt),
            pool.step_workspace(1, tokens),
        )
        config = getattr(self.model, "config", None)
        text = getattr(config, "text_config", None) or config
        embeds = 3 * prompt * _int(text, "hidden_size") * _ACTIVATION
        towers = media_bytes(self.model, inputs) if media else 0
        nbytes = ROW_TRANSIENT * (row + widen) + work + embeds + towers
        return Charge(nbytes=int(nbytes), width=width, key=key)

    # -- the ledger ---------------------------------------------------------
    def _held(self, key: Any) -> int:
        engine = self.groups.get(key, (None, None))[0] if key is not None else None
        return 0 if engine is None else engine_bytes(engine)

    def outstanding(self) -> int:
        """What the charged work can still add: per batch group, its charges
        less what its engine holds; an inline charge whole."""
        totals: dict = {}
        for charge in self.charges:
            totals[charge.key] = totals.get(charge.key, 0) + charge.nbytes
        return sum(max(0, total - self._held(key)) for key, total in totals.items())

    def fits_after_rows(self, nbytes: int) -> bool:
        """Whether ``nbytes`` would fit once every charged row has ended and
        everything idle was dropped (paused state stays resident)."""
        pool = self.pool
        held = sum(self._held(k) for k in {c.key for c in self.charges})
        need = pool.resident() - held - pool.reclaimable() + max(0, int(nbytes))
        return need + pool.reserve_bytes <= pool.limit_bytes

    def decide(self, charge: Charge, windows=None) -> str:
        """``admit`` (room was made in scope 4's order and the charge holds),
        ``wait`` (running rows hold the room) or ``refuse``.  A losing chat is
        recorded in ``windows``; nothing is dropped for a charge that waits or
        is refused."""
        pool = self.pool
        saved = pool.windows
        if saved is None:
            pool.windows = windows  # the losses are this request's
        try:
            fitted = pool.make_room(charge.nbytes)
        finally:
            pool.windows = saved
        if fitted:
            self.charges.append(charge)
            self.version += 1
            pool.hold_cache_limit()
            return "admit"
        if self.charges and self.fits_after_rows(charge.nbytes):
            return "wait"
        return "refuse"

    def release(self, charge: Charge) -> None:
        if charge in self.charges:
            self.charges.remove(charge)
            self.version += 1
        self.pool.release_cache_limit()

    def serial_may_start(self, worst: int) -> bool:
        """A serial request starts unless running rows hold the room it may
        need (``worst``) and their end would make it: then it waits.  When it
        would not fit even then, it starts and its own admission decides."""
        pool = self.pool
        if not self.charges or pool._room_feasible(worst, (), None, True):
            return True
        return not self.fits_after_rows(worst)

    def settle(self) -> List[Charge]:
        """Release every batch charge whose row has left its group (finished,
        cancelled, failed, paused, or its engine failed); returns them."""
        ended = []
        for charge in list(self.charges):
            if charge.key is None:
                continue
            active = self.groups.get(charge.key, (None, {}))[1]
            if charge.uid is not None and active.get(charge.uid) is charge.info:
                continue
            ended.append(charge)
            self.charges.remove(charge)
        if ended:
            self.version += 1
            self.pool.release_cache_limit()
        return ended
