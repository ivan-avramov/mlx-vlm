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

from dataclasses import dataclass, field
from typing import Any, List, Optional

import mlx.core as mx

#: Copies of a cache that has left its floor (merged by a join, grown past the
#: floor, restored from a checkpoint) a decode step holds beside it, measured
#: on the engine: the cache grown by a step (concatenation) and the step's
#: copy of it.  A lone row that stays in its floor holds one row (a join with
#: an empty batch, its decode and ``filter([])`` copy nothing); whoever joins
#: rows pays for the join's peak (``WorkerAdmission._join_peak``) and raises
#: its peers to ``ROW_COPIES`` rows each, which also covers a later filter's
#: copy of the survivors.
ROW_TRANSIENT = 2
ROW_COPIES = 1 + ROW_TRANSIENT

#: The pinned part of a row (layers whose batch cache keeps the full floor
#: for every row: ``BatchTurboQuantKVCache.extend`` and ``filter`` end in
#: ``_reserve_capacity``).  Measured on the engine (fix round 2): a group of N
#: such rows holds N floors; a join into n rows peaks at most at the old
#: group, the incoming row and the new group (2n + 2 floors, 2.9 measured for
#: n = 1); a filter of N rows to N - 1 whose survivors are shorter than the
#: leaver gathers the survivors, trims them and reserves their floors again
#: while the old group lives (3N - 2 floors: 4.0 at N = 2, 7.0 at N = 3); a
#: decode step writes in place.  So a group that reaches N rows is charged
#: ``(PINNED_COPIES * N - 2)`` floors on this part (``_pinned_need``).
PINNED_COPIES = 3

#: M87 stage 3 (A 4): an ordinary batch row where the engine joins and leaves
#: one layer at a time into exactly one floor per row and the floor is the
#: whole context (``SerialSlotPool.layer_floor_bytes``, measured at load only
#: then) is priced on its own (``WorkerAdmission._layered_charge``): for as
#: long as it runs, its floor plus the larger of one row of the largest layer
#: (what a join or a leave copies beside the group, per row) and its share of
#: a decode step at its group's width; until its first token also its prompt
#: part (a prefill chunk's workspace, its embeddings, its towers).  The layer
#: and the step never add up: a join or a leave drains the pending step first
#: (``GenerationBatch._eval_pending_state``).  A decode step of joined rows
#: dequantises every TurboQuant layer's keys and values over the padded width
#: (``BatchTurboQuantKVCache.dequantize``: fp32, then the attention's dtype);
#: measured on the first model, the steps hold at once what two layers'
#: copies in fp32 and one in that dtype take (20.5 KB per token and row
#: there: one layer's chain of dequantisation).  Where those arrays are small,
#: what MLX keeps in flight across the pipelined steps dominates: flat near
#: ``_IN_FLIGHT`` (0.74 to 0.98 GB measured on a tiny model, two rows of 150
#: to 7,000 tokens of width); it is the engine's, so each joined row carries
#: half of it (a joined group has two rows or more).  A lone row with no
#: padding takes the fused kernels (``_turboquant_attention_applies``), so it
#: is charged today's step workspace until a peer joins and raises it.
_DEQUANT_F32_LAYERS = 2
#: Copies of the prompt embeddings, in the model's dtype (measured 1.5).
_EMBED_COPIES = 2

#: The KV cache's allocation step (tokens).
_STEP = 256

#: Steps of its group a left row's KV stays counted for (``lingering``): the
#: first evaluates the filter's copy; a pass that only prefills a newcomer
#: may not, so one more.
_LINGER_STEPS = 2

#: Bytes per text activation (the prompt embeddings); also a tower's when the
#: dtype it computes in cannot be read (the safe side).
_ACTIVATION = 4

#: A medium whose tower config names no width or depth: charged this many times
#: the bytes of the arrays it reads (no bound can be derived; see the report).
UNBOUNDED_TOWER_FACTOR = 64

#: Copies of the input array a tower's patch embedding holds at once (a cast
#: and a reshape for the convolution), in the tower's dtype.
_INPUT_COPIES = 2

#: Allocation rounding and small temporaries of a tower call.
_TOWER_SLACK = 4 << 20

#: The work MLX evaluates at once in a tower call: the lazy graph holds
#: several layers' intermediates together.  Measured flat near 0.9 GB on a
#: 27-layer, width-1152 tower from 1024 to 8160 patches; never charged above
#: what every layer's intermediates together can be (``_tower_bytes``).
_IN_FLIGHT = 1 << 30

#: Head dimensions MLX's fused attention kernel takes (``ensure_fused_sdpa``
#: pads up to the next one; a direct call outside them falls back to the
#: unfused path, which holds the score matrix).
_FUSED_HEAD_DIMS = (64, 80, 128)

_TOWER_ATTRS = ("vision_tower", "vision_model", "visual", "vision_encoder")
_AUDIO_ATTRS = ("audio_tower", "audio_model", "audio_encoder", "audio")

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


_TOWER_FACTS: dict = {}


def _sources(module: Any) -> str:
    """The source of every class a module tree is built from (its own
    attention included); "" where it cannot be read."""
    import inspect

    classes = set()
    try:
        modules = module.modules()
    except Exception:
        return ""
    for sub in modules:
        for cls in type(sub).__mro__:
            if cls.__module__.startswith("mlx_vlm") or "Attention" in cls.__name__:
                classes.add(cls)
    texts = []
    for cls in classes:
        try:
            texts.append(inspect.getsource(cls))
        except (OSError, TypeError):
            return ""
    return "\n".join(texts)


def _tower_facts(module: Any, head_dim: int) -> tuple:
    """(activation bytes, fused) of a tower module, read from the module.

    The activation bytes are the dtype its floating weights hold (the dtype it
    computes in); 4 when there is none to read.  ``fused``: its attention calls
    MLX's fused kernel at a head dimension that kernel takes (through
    ``ensure_fused_sdpa``, which pads up to one, or directly at one) and
    nothing in it computes a softmax over scores itself.  Anything else, or a
    module whose source cannot be read, is the unfused case (the safe side).
    """
    import weakref

    if module is None:
        return _ACTIVATION, False
    key = (id(module), head_dim)
    cached = _TOWER_FACTS.get(key)
    if cached is not None and cached[0]() is module:
        return cached[1]
    act = _ACTIVATION
    try:
        from mlx.utils import tree_flatten

        for _, value in tree_flatten(module.parameters()):
            if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating):
                act = int(value.dtype.size)
                break
    except Exception:
        act = _ACTIVATION
    text = _sources(module) if head_dim else ""
    fused = False
    if text and "softmax(" not in text and head_dim:
        padded = "ensure_fused_sdpa(" in text
        direct = "scaled_dot_product_attention(" in text
        fused = (padded or direct) and head_dim <= max(_FUSED_HEAD_DIMS)
        if direct and head_dim not in _FUSED_HEAD_DIMS:
            fused = False
    facts = (act, fused)
    try:
        _TOWER_FACTS[key] = (weakref.ref(module), facts)
    except TypeError:
        pass
    return facts


def _fused_device() -> bool:
    """MLX's fused attention kernel runs on the GPU; on the CPU the call
    falls back to the unfused path, which holds the score matrix."""
    try:
        return bool(mx.metal.is_available()) and (
            mx.default_device().type == mx.DeviceType.gpu
        )
    except Exception:
        return False


def _module(model: Any, names) -> Any:
    for name in names:
        module = getattr(model, name, None)
        if module is not None and callable(getattr(module, "modules", None)):
            return module
    return None


def _tower_bytes(
    tower: Any, items: List[int], out_width: int, module: Any = None
) -> int:
    """An upper bound of one tower call over ``items`` (patches per span).

    In the tower's own dtype: every layer's output is kept (a tower may keep
    any of them for feature selection), the work MLX has in flight at once
    (at least one layer's projections and MLP, at most every layer's, and
    not above ``_IN_FLIGHT`` beyond one layer), the merged output in a
    text-width copy, and, for a tower whose attention is not fused, each
    span's scores and probabilities.
    """
    width = _int(tower, "hidden_size", "embed_dim", "d_model", "width")
    layers = _int(tower, "depth", "num_hidden_layers", "encoder_layers", "num_layers")
    if not width or not layers:
        return -1
    heads = _int(tower, "num_heads", "num_attention_heads", "encoder_attention_heads")
    heads = max(1, heads)
    head_dim = _int(tower, "head_dim") or width // heads
    act, fused = _tower_facts(module, head_dim)
    fused = fused and _fused_device()
    inter = _int(tower, "intermediate_size", "encoder_ffn_dim") or 4 * width
    out = max(_int(tower, "out_hidden_size", "projection_dim"), out_width, width)
    n = sum(items)
    kept = (layers + 2) * n * width
    layer = n * (8 * width + 3 * inter)
    flight = max(layer, min(_IN_FLIGHT // act, layers * layer))
    scores = 0 if fused else 2 * heads * sum(i * i for i in items)
    merged = 2 * n * out
    return act * (kept + flight + scores + merged) + _TOWER_SLACK


def media_bytes(model: Any, inputs: Optional[dict]) -> int:
    """The towers' workspace for the media in ``inputs`` (0: none).

    Derived from the model config and the admitted arrays only: the patch
    count per medium (grids where the processor gives them, else the pixel
    shape and the patch size), the tower's width, heads, MLP width and depth.
    A tower whose config names no width or depth is charged
    ``UNBOUNDED_TOWER_FACTOR`` times the bytes of the arrays it reads.  The
    tower module (``model.vision_tower`` and its kin) says the dtype it
    computes in and whether its attention is fused (``_tower_facts``).

    A video is one span of all its frames' patches and an audio clip one
    span of its frames: a tower that attends per frame holds less, but which
    one does is not read from its config.
    """
    if not inputs:
        return 0
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    out_width = _int(text, "hidden_size")
    total = 0
    for names, tower, module in (
        (
            _VISION_ARRAYS,
            getattr(config, "vision_config", None),
            _module(model, _TOWER_ATTRS),
        ),
        (
            _AUDIO_ARRAYS,
            getattr(config, "audio_config", None),
            _module(model, _AUDIO_ATTRS),
        ),
    ):
        for name in names:
            array = inputs.get(name)
            if not isinstance(array, mx.array):
                continue
            patch = _int(tower, "patch_size", "spatial_patch_size")
            items = _items(array, inputs.get(_GRIDS.get(name, "")), patch)
            bound = (
                -1 if items is None else _tower_bytes(tower, items, out_width, module)
            )
            if bound < 0:
                bound = UNBOUNDED_TOWER_FACTOR * int(array.nbytes) + _TOWER_SLACK
            else:
                # The patch embedding casts the array to its dtype and reshapes it.
                act = _tower_facts(module, 0)[0]
                bound += _INPUT_COPIES * act * int(array.size)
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


def _embedding_bytes(model: Any) -> int:
    """Bytes per element of the dtype the model computes its input embeddings
    in (the embedding table's, or its scales' when quantized); ``_ACTIVATION``
    where it cannot be read (M87 stage 3)."""
    lm = getattr(model, "language_model", model)
    embed = getattr(getattr(lm, "model", lm), "embed_tokens", None)
    for name in ("scales", "weight"):
        value = getattr(embed, name, None)
        if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating):
            return int(value.dtype.size)
    return _ACTIVATION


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
    #: Bytes already resident that the row brings into its group (a resumed
    #: continuation's checkpoint): not charged again, but once the row is in
    #: the engine they are part of what its group holds against its charges.
    holds: int = 0
    #: What it would be charged with no other row in its group: what it
    #: needs once the running rows have ended (``decide``'s ``wait``).
    alone: int = 0
    #: The KV part of ``nbytes`` (the rest is workspace, embeddings, towers).
    kv: int = 0
    #: A join's raise of its peers' KV parts, applied when it is admitted:
    #: ``[(peer, bytes)]``, included in ``nbytes`` until then.
    raises: list = field(default_factory=list)
    #: The part of ``kv`` on pinned layers (``PINNED_COPIES``); never raised.
    pinned: int = 0
    #: M87 s3: priced by ``_layered_charge``; ``prompt`` is its prompt part,
    #: part of ``nbytes`` until the row's first token (``first_token``).
    layered: bool = False
    prompt: int = 0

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
        #: A row that left a group with survivors: the engine filters lazily,
        #: so the old group's cache (this row's part of it included) lives
        #: until the group's next steps evaluate the copy.  Its KV stays
        #: counted, ``[key, bytes, steps]``, until the group has stepped
        #: ``_LINGER_STEPS`` times or has no row left; it is not a charge.
        self.lingering: List[list] = []
        #: Bumped whenever a charge is admitted or released: a waiter is
        #: retried only then (room appears when a charge ends).
        self.version = 0
        pool.admission = self

    # -- the charge ---------------------------------------------------------
    def _pinned_floor(self) -> int:
        """The part of the floor on pinned layers (read from the served
        layout at load, ``SerialSlotPool.pinned_floor_bytes``)."""
        floor = int(self.pool.floor_bytes)
        return max(0, min(floor, int(getattr(self.pool, "pinned_floor_bytes", 0))))

    def _floor(self) -> int:
        """The part of the floor the batch cache sizes to its tokens once rows
        are merged (every layer that is not pinned)."""
        return int(self.pool.floor_bytes) - self._pinned_floor()

    def _scaled(self, floor: int, tokens: int) -> int:
        width = -(-max(1, int(tokens)) // _STEP) * _STEP
        capacity = self._capacity()
        if capacity and width > capacity:
            return -(-floor * width // capacity)
        return floor

    def row_bytes(self, tokens: int) -> int:
        """One row's KV at ``tokens`` on the unpinned layers: the floor at the
        capacity, scaled up for a row wider than it (rounded to the step)."""
        return self._scaled(self._floor(), tokens)

    def _pinned_need(self, rows: int, width: int, holds: int) -> int:
        """What a group of ``rows`` rows needs on the pinned layers, charged
        to all of them together (``PINNED_COPIES``): one floor for a lone
        row (it writes in place), ``3N - 2`` floors for N rows; a lone row
        wider than the floor grows by a copy, and a lone resumed row copies
        its checkpoint (``holds``) into a new floor."""
        floor = self._scaled(self._pinned_floor(), width)
        if rows > 1:
            return (PINNED_COPIES * rows - 2) * floor
        if holds or self._grows(width):
            return 2 * floor
        return floor

    def charge_for(
        self,
        *,
        prompt_tokens: int,
        max_tokens: Optional[int],
        inputs: Optional[dict] = None,
        key: Any = None,
        media: bool = True,
        holds: int = 0,
    ) -> Charge:
        """The most a request adds until it ends.

        KV as the engine allocates it (measured on the real engine, see
        ``_join_peak``):

        * alone in its group, fresh: its floor (a join with an empty batch
          copies nothing, its decode writes into the floor in place, and
          ``filter([])`` copies nothing); a row wider than the floor leaves
          it, and is charged like a merged row (``_merged_kv``);
        * alone, resumed: the checkpoint it holds is not charged again; it
          grows from the checkpoint like a merged row;
        * joining rows: the group's peak at the join less what the peers are
          charged once raised to a merged row's need each (the raises are
          part of this charge until it is admitted, then the peers' own, so
          the survivors stay covered when it leaves first).

        These rules price the unpinned layers.  The pinned layers (a batch
        cache that keeps every row's full floor, ``PINNED_COPIES``) are
        priced per group: what the group needs with this row
        (``_pinned_need``) less what its peers are charged there, at least
        one floor; a group that loses a row keeps what it needs for its
        smaller size, so nothing is raised there.

        ``holds``: what a resumed continuation's checkpoint already holds
        resident (it decodes on, so no prefill or embeddings).  Plus the
        larger of its prefill chunk's and decode step's workspace, its prompt
        embeddings, and its towers (``media_bytes``) when ``media``.
        """
        pool = self.pool
        holds = max(0, int(holds or 0))
        prompt = max(1, int(prompt_tokens or 0))
        tokens = prompt + max(0, int(max_tokens or 0))
        peers = [c for c in self.charges if key is not None and c.key == key]
        width = max([tokens] + [c.width for c in peers])
        if self._layered(key, holds, width):  # Fork (M87 s3, A 4)
            return self._layered_charge(
                prompt, tokens, width, peers, inputs, media, key
            )
        # A row that can be joined pays a joined row's step from the start: it
        # may be left alone but padded, when the peer that raised it has gone.
        joined = key is not None and bool(self._pinned_floor())
        if holds:
            work = self._row_step(tokens, joined)
            embeds = 0
        else:
            work = max(
                pool.prefill_workspace(prompt, prompt),
                self._row_step(tokens, joined),
            )
            config = getattr(self.model, "config", None)
            text = getattr(config, "text_config", None) or config
            embeds = 3 * prompt * _int(text, "hidden_size") * _ACTIVATION
        towers = media_bytes(self.model, inputs) if media else 0
        extra = work + embeds + towers
        widen = 0
        if peers and self._pinned_floor():
            # A batch attends over its padded width in every row: on the
            # pinned layout the join pays its own step and its peers' growth
            # at that width (measured: a short row beside one near the floor).
            step = self._row_step(width, joined)
            widen = max(0, step - work) + sum(
                max(0, step - self._row_step(c.width, joined)) for c in peers
            )
        # A checkpoint holds its pinned floor whole; the rest of it counts
        # against the unpinned layers' need.
        pinned_holds = min(holds, self._scaled(self._pinned_floor(), tokens))
        holds_rest = holds - pinned_holds
        lone_pinned = max(0, self._pinned_need(1, tokens, holds) - pinned_holds)
        resumed = bool(holds)
        alone = self._lone_kv(tokens, holds_rest, resumed) + lone_pinned + extra
        raises = []
        if peers:
            merged = self._merged_kv(width)
            raises = [
                (c, merged - c.kv + c.pinned) for c in peers if c.kv - c.pinned < merged
            ]
            after = sum(max(c.kv - c.pinned, merged) for c in peers)
            peak = self._join_peak(width, peers, holds_rest or self.row_bytes(tokens))
            kv = max(merged, peak - holds_rest - after) if self._floor() else 0
            # The pinned layers: what the group of n + 1 needs less what its
            # rows are charged there already (never less than a floor).
            group = self._pinned_need(len(peers) + 1, width, 0)
            share = max(
                self._scaled(self._pinned_floor(), width),
                group - sum(c.pinned for c in peers),
            )
            pinned = max(0, share - pinned_holds)
        else:
            kv = self._lone_kv(width, holds_rest, resumed)
            pinned = max(0, self._pinned_need(1, width, holds) - pinned_holds)
        if not self._floor():
            raises = []
        lift = sum(amount for _, amount in raises)
        return Charge(
            nbytes=int(kv + pinned + extra + widen + lift),
            width=width,
            key=key,
            holds=holds,
            alone=int(alone),
            kv=int(kv + pinned),
            raises=raises,
            pinned=int(pinned),
        )

    def _row_step(self, width: int, joined: bool) -> int:
        """A row's decode step; one that can be joined may also be left alone,
        so it pays the larger of the two routes."""
        step = self.pool.step_workspace(1, width, joined=joined)
        return max(step, self.pool.step_workspace(1, width)) if joined else step

    # -- Fork (M87 s3, A 4): the price where joins and leaves go layer by layer
    def _layered(self, key: Any, holds: int, width: int) -> bool:
        """An ordinary group (it never pauses) on a layout whose engine joins
        and leaves layer by layer, its floor the whole context
        (``layer_floor_bytes``), the row within it.  Continuations and
        resumed rows keep stage 2's price."""
        ordinary = isinstance(key, tuple) and key[:1] == ("ordinary",)
        layer = int(getattr(self.pool, "layer_floor_bytes", 0) or 0)
        return ordinary and bool(layer) and not holds and not self._grows(width)

    def _activation_bytes(self) -> int:
        if getattr(self, "_act", None) is None:
            self._act = _embedding_bytes(self.model)
        return self._act

    def _layered_kv(self, width: int, joined: bool) -> int:
        """One row's part while it runs: its floor plus the larger of one row
        of the largest layer and its share of a decode step at ``width`` (a
        joined row's step dequantises the TurboQuant layers; a lone one takes
        the fused kernels and is charged the step workspace alone)."""
        pool = self.pool
        step = pool.step_workspace(1, width, joined=joined)
        if joined:
            # One layer's keys and values dequantised over the padded width
            # (``_DEQUANT_F32_LAYERS``), or half of what MLX keeps in flight
            # (a joined group has two rows or more).
            tokens = -(-max(1, int(width)) // _STEP) * _STEP
            elements = int(getattr(pool, "decode_kv_elements", 0) or 0)
            chain = (_DEQUANT_F32_LAYERS * 4 + self._activation_bytes()) * elements
            share = max(chain * tokens, _IN_FLIGHT // 2)
            # Its peers may leave: never less than a lone row's step.
            lone = pool.step_workspace(1, width)
            step = max(int(pool.layer_floor_bytes), step + share, lone)
        return int(pool.floor_bytes) + step

    def _layered_charge(self, prompt, tokens, width, peers, inputs, media, key):
        """The row's floor and step share at its group's width, peers raised
        to the same (the raise is theirs afterwards); plus its prompt part
        until its first token: a prefill chunk's workspace, its embeddings
        (``_EMBED_COPIES`` in the model's dtype) and its towers."""
        config = getattr(self.model, "config", None)
        text = getattr(config, "text_config", None) or config
        part = self.pool.prefill_workspace(prompt, prompt)
        part += (
            _EMBED_COPIES
            * prompt
            * _int(text, "hidden_size")
            * self._activation_bytes()
        )
        part += media_bytes(self.model, inputs) if media else 0
        kv = self._layered_kv(width, bool(peers))
        raises = [(c, kv - c.kv) for c in peers if c.kv < kv]
        return Charge(
            nbytes=int(kv + part + sum(amount for _, amount in raises)),
            width=width,
            key=key,
            alone=int(self._layered_kv(tokens, False) + part),
            kv=int(kv),
            raises=raises,
            layered=True,
            prompt=int(part),
        )

    def first_token(self, charge: Charge) -> None:
        """A layered row's first token: its prompt part is given back, and
        whoever waits is looked at again."""
        if charge.prompt and charge in self.charges:
            charge.nbytes -= charge.prompt
            charge.prompt = 0
            self.version += 1

    def _capacity(self) -> int:
        return int(getattr(self.pool.workspace, "capacity", 0) or 0)

    def _tokens_bytes(self, tokens: int) -> int:
        """KV at ``tokens`` (rounded up to the allocation step) as a merged or
        grown cache holds it: sized to its tokens, not to the floor."""
        capacity = self._capacity()
        if not capacity:
            return self._floor()  # no capacity: the floor
        width = -(-max(1, int(tokens)) // _STEP) * _STEP
        return -(-self._floor() * width // capacity)

    def _merged_kv(self, width: int) -> int:
        """A row of a cache that has left its floor (merged by a join, grown
        past the floor, or restored from a checkpoint): it grows by
        concatenation one step at a time, and the engine writes each decode
        step into a copy of it, so the old cache, the grown one and the copy
        are resident together: three rows at its width plus a step."""
        if not self._capacity():
            return self.row_bytes(width)
        return ROW_COPIES * self._tokens_bytes(width + _STEP)

    def _join_peak(self, width: int, peers: list, incoming: int) -> int:
        """The group's KV at its peak when a row joins ``peers``: measured on
        the engine, the step after a join holds at once the peers' caches,
        the incoming row's (``incoming``), the padded copy of the shorter side
        (at most the peers), the merged cache, its growth by a step and the
        decode step's copy of it."""
        n = len(peers)
        held = sum(self.row_bytes(c.width) for c in peers)
        row = self._tokens_bytes(width) if self._capacity() else self.row_bytes(width)
        grown = self._tokens_bytes(width + _STEP) if self._capacity() else row
        merged = (n + 1) * row + ROW_TRANSIENT * (n + 1) * grown
        return held + incoming + n * row + merged

    def _grows(self, width: int) -> bool:
        """A row wider than the floor leaves it (it grows by concatenation)."""
        capacity = self._capacity()
        return bool(capacity) and -(-max(1, int(width)) // _STEP) * _STEP > capacity

    def _lone_kv(self, width: int, holds: int, resumed: bool = False) -> int:
        """A row alone in its group: its floor if it stays inside it, else a
        merged row's need; a resumed checkpoint grows from what it holds like
        a merged row (with no capacity known: its row less what it holds).
        The unpinned layers only."""
        if holds or resumed:
            if not self._capacity():
                return max(0, self.row_bytes(width) - holds)
            return max(0, self._merged_kv(width) - holds)
        if self._grows(width):
            return self._merged_kv(width)
        return self.row_bytes(width)

    # -- the ledger ---------------------------------------------------------
    def _held(self, key: Any) -> int:
        engine = self.groups.get(key, (None, None))[0] if key is not None else None
        return 0 if engine is None else engine_bytes(engine)

    def outstanding(self) -> int:
        """What the charged work can still add: per batch group, its charges
        (with what a resumed row brought in, once it is in the engine) less
        what its engine holds; an inline charge whole.  A row that left
        survivors behind counts its KV until its group has stepped
        (``lingering``)."""
        totals: dict = {}
        for charge in self.charges:
            brought = charge.holds if charge.uid is not None else 0
            totals[charge.key] = totals.get(charge.key, 0) + charge.nbytes + brought
        for key, nbytes, _ in self.lingering:
            totals[key] = totals.get(key, 0) + nbytes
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
            # The join's raises become the peers' own (they outlive it).
            for peer, amount in charge.raises:
                if peer in self.charges:
                    peer.kv += amount
                    peer.nbytes += amount
                    charge.nbytes -= amount
            charge.raises = []
            self.charges.append(charge)
            self.version += 1
            pool.hold_cache_limit()
            return "admit"
        # Once the rows have ended it joins no row: what it needs alone.
        running = self.charges or self.lingering
        if running and self.fits_after_rows(charge.alone or charge.nbytes):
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
        running = self.charges or self.lingering
        if not running or pool._room_feasible(worst, (), None, True):
            return True
        return not self.fits_after_rows(worst)

    def stepped(self, key: Any) -> None:
        """The group ``key`` has run a step (the GPU thread, after each)."""
        for entry in self.lingering:
            if entry[0] == key:
                entry[2] += 1

    def settle(self) -> List[Charge]:
        """Release every batch charge whose row has left its group (finished,
        cancelled, failed, paused, or its engine failed); returns them.

        A row that left rows behind leaves its KV counted (``lingering``)
        until the group has stepped ``_LINGER_STEPS`` times or has no row."""
        ended = []
        for charge in list(self.charges):
            if charge.key is None:
                continue
            active = self.groups.get(charge.key, (None, {}))[1]
            if charge.uid is not None and active.get(charge.uid) is charge.info:
                continue
            ended.append(charge)
            self.charges.remove(charge)
            # Fork (M87 s3): a leave layer by layer has freed the row already.
            if active and charge.uid is not None and not charge.layered:
                self.lingering.append([charge.key, max(0, charge.kv), 0])
        kept = [
            entry
            for entry in self.lingering
            if entry[2] < _LINGER_STEPS and self.groups.get(entry[0], (None, {}))[1]
        ]
        gone = len(kept) != len(self.lingering)
        self.lingering = kept
        if ended or gone:
            self.version += 1
            self.pool.release_cache_limit()
        return ended

    def clear(self) -> None:
        """Release everything (the worker stops)."""
        for charge in list(self.charges):
            self.release(charge)
        if self.lingering:
            self.lingering = []
            self.version += 1
