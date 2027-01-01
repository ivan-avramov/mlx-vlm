# Upstream bugs found here — our own record of what comes from where

Bugs that live in `Neywa-Labs/mlx-vlm` (formerly `Blaizzy/mlx-vlm`) itself, not in
this fork. Each was found while resolving a merge or draining an audit, and each is
reproducible against `upstream/main` with no fork code involved. Item 4 is resolved
upstream since v0.8.5, and the chat-template part of item 21 since `b408b717`.
Items 25 to 28 came with the 2026-12-30 sync (`d2fb697a`) or were found in its review.

**This file is bookkeeping, and that is the whole of its purpose.** Its job is to
stop each of these being re-investigated as a fork problem every time it surfaces in
an audit, to record which `.symbol-exclusions` entries exist *because* upstream has a
defect, and to explain the divergences we carry *because* upstream is wrong. Two consequences, both deliberate:

* **These are not to be filed with upstream.** Engaging upstream's issue tracker is
  out of scope for this fork (decided 2026-08-10). An earlier handoff invented that
  task; it was never asked for and nothing else in `AGENTS.md`, `upstream-gaps.md` or
  `memory.md` ever proposed it. Don't re-propose it. The one exception so far: the
  fixes for items 20 to 23 were offered upstream as pull requests #3057, #3056, #3055
  and #3054. As of the 2026-12-30 sync (`d2fb697a`) #3056 is merged and the other
  three are open. Where one is merged, the fork takes upstream's version and retires
  its own.
* **Patched here only when something downstream needs it** (rule changed 2026-10-22 by
  the operator, the desktop app decision P600). A local fix to upstream code is a new permanent conflict
  site, so items 1-3, 5, 10, 11, 13, 18, 27 and 28, which block nothing, stay byte-identical to upstream. Items
  6, 7, 8 and 12 are deliberate divergences: each carries a `# Fork:` marker, a test, and an
  entry below saying what upstream does wrong. A fix that a the desktop app candidate or the
  stack needs goes in the same way, as ordinary fork work; it is not avoided as a
  one-off and never patched in a downstream repository.

So the correct action on an entry below is: read it, understand why our tree looks
the way it does, and move on; add a fix only with a marker, a test and an entry.

Line numbers are `upstream/main` at base `ffd7aeff` unless stated. Verified
2026-08-10; none had been filed by anyone else as of that date
(`gh search issues --repo Blaizzy/mlx-vlm`), which is recorded only because it
confirms they are genuinely unreported rather than known-and-wontfix.

---

## 1. `BatchTurboQuantKVCache.zero_row_tail` is defined twice; the first copy is dead

`mlx_vlm/turboquant.py`, `class BatchTurboQuantKVCache`:

* lines **6230-6244** — a `_map_state`-based version with a nested `_z(arr, ndim)`
  helper that indexes 3-D and 4-D state differently.
* lines **6271-6273** — a `_zero_state_row_tail`-based version.

Python binds the later definition, so the first is unreachable, and with it the
nested `_z`. Nothing else in the file references either.

Not to be confused with the `state`/`meta_state` pairs in `TurboQuantKVCache`,
`BatchTurboQuantKVCache` and `HybridQuantKVCache`, which are also two defs each and
are legitimate `@property` / `@x.setter` pairs. `zero_row_tail` carries no decorators
on either copy — this is real shadowing.

```python
import ast, subprocess
from collections import Counter
src = subprocess.run(["git","show","upstream/main:mlx_vlm/turboquant.py"],
                     capture_output=True, text=True).stdout
for n in ast.walk(ast.parse(src)):
    if isinstance(n, ast.ClassDef):
        for m in n.body:
            if getattr(m, "name", "") == "zero_row_tail":
                print(n.name, m.lineno, m.end_lineno,
                      [ast.unparse(d) for d in m.decorator_list])
# BatchTurboQuantKVCache 6230 6244 []
# BatchTurboQuantKVCache 6271 6273 []
```

This fork carries only the live copy, byte-identical to upstream's second one, which
is why `.symbol-exclusions` has entries for the dead sibling and its `_z`. Deleting
the dead copy upstream would let both entries be pruned here.

## 2. `TestLagunaProcessor` is defined twice, so one of its tests never runs

`mlx_vlm/tests/test_processors.py`, lines **2323-2330** and **2770-2851**. Our copy
of this file is byte-identical to upstream's, so this is upstream's bug.

The first class holds one test, `test_chat_template_owns_laguna_special_tokens`. The
second shadows it, so that test is never collected — confirmed by
`pytest --collect-only`, which reports only the second class's two tests:

```
tests/test_processors.py::TestLagunaProcessor::test_auto_processor_patch_intercepts_laguna
tests/test_processors.py::TestLagunaProcessor::test_from_pretrained_loads_fast_tokenizer_directly
```

Renaming the first class (say to `TestLagunaChatTemplate`) collects all three.

A green suite is what makes this durable: nothing fails, and the count looks right.
It is also why a symbol the shadowed test exercises can go missing without any test
noticing. (`utils.should_add_special_tokens` was the example when this was first
recorded; it is present in both trees today, so the shadowing is currently costing
coverage rather than hiding a missing symbol.)

## 3. `skip_special_tokens` is inert on the normal text path

Three call sites set it for tool-calling requests:

* `mlx_vlm/server/openai.py:994`
* `mlx_vlm/server/openai.py:1704`
* `mlx_vlm/server/anthropic.py:489`

all of the form `gen_args.skip_special_tokens = False`, so that tool-call and channel
markers survive detokenisation and the tool parser can see them.

But `args.skip_special_tokens` is read in exactly two places in
`mlx_vlm/server/generation.py` — lines **1906** and **1971** — and both are inside
`ResponseGenerator._generate_diffusion`. The autoregressive text path never reads it,
so all three assignments are no-ops for every non-diffusion model. The field defaults
to `True` at `generation.py:734`.

```python
# enclosing scope of every `args.skip_special_tokens` read, upstream/main
# generation.py:1906 -> ResponseGenerator._generate_diffusion
# generation.py:1971 -> ResponseGenerator._generate_diffusion
```

Confirmed identical in this fork (our `anthropic.py:489` is byte-identical to
upstream's), so `gen_args.skip_special_tokens = False` does nothing in **both**
trees. Recorded as `docs/upstream-gaps.md` item 9(b) and deliberately not patched
here.

## 4. Uniform KV quantization raises on any sliding-window model

`mlx_vlm/generate/common.py::maybe_quantize_kv_cache`'s final loop — the uniform,
non-hybrid, non-TurboQuant path — is:

```python
for index, layer_cache in enumerate(prompt_cache):
    if (
        hasattr(layer_cache, "to_quantized")
        and layer_cache.offset >= quantized_kv_start
    ):
        prompt_cache[index] = layer_cache.to_quantized(...)
```

`hasattr(..., "to_quantized")` is the wrong gate. `RotatingKVCache` **has** that
method, and it is a stub:

```python
def to_quantized(self, group_size: int = 64, bits: int = 4) -> QuantizedKVCache:
    raise NotImplementedError("RotatingKVCache Quantization NYI")
```

So the call is made and raises. Every other branch of the same function guards
`RotatingKVCache` explicitly (`if isinstance(entry, cache.RotatingKVCache): return
entry` in both `hybridize` and `quantize_entry`) — only the uniform path does not,
which is what makes this look like an oversight rather than a design choice.

Reachable for any sliding-window model (Gemma-family SWA layers produce a
`RotatingKVCache`) run with `--kv-bits` set on the default `uniform` scheme.
Reproduced directly against upstream's function:

```python
import ast, subprocess, textwrap
import mlx.core as mx
from mlx_vlm.generate import common as ourmod
from mlx_vlm.models import cache

src = subprocess.run(["git", "show", "upstream/main:mlx_vlm/generate/common.py"],
                     capture_output=True, text=True).stdout
tree, lines = ast.parse(src), src.splitlines()
fn = next(textwrap.dedent("\n".join(lines[n.lineno - 1:n.end_lineno]))
          for n in tree.body if getattr(n, "name", "") == "maybe_quantize_kv_cache")
ns = dict(vars(ourmod)); exec(fn, ns)

entry = cache.RotatingKVCache(max_size=32, keep=4)
entry.update_and_fetch(mx.zeros((1, 2, 8, 4)), mx.zeros((1, 2, 8, 4)))
ns["maybe_quantize_kv_cache"]([entry], quantized_kv_start=0, kv_group_size=64, kv_bits=4)
# NotImplementedError: RotatingKVCache Quantization NYI
```

**Resolved upstream in v0.8.5** (`a2301acb`, #2941). Its `quantize_uniform` leaves a
`RotatingKVCache` in full precision, and walks nested `CacheList` entries. The
2026-12-22 sync takes upstream's function and retires the fork's own `continue` in the
uniform loop. `TestUniformKvQuantSkipsRotatingCaches` in
`tests/test_dropped_upstream_guards.py` still covers the behaviour.

## 5. Anthropic streaming leaks the stop sequence; non-streaming does not

`mlx_vlm/server/anthropic.py`'s streaming path emits every text delta verbatim and
applies `_apply_stop_sequences` only at the very end, **discarding the truncated
text**:

```python
stop_sequence = None
if not parsed_tool_calls:
    _, stop_sequence = _apply_stop_sequences(      # line 782 — note the `_,`
        text_output, request.stop_sequences
    )
```

Only the matched sequence name survives, for `message_delta.stop_reason`. The
non-streaming path at line 953 keeps both halves and does truncate:

```python
response_text, stop_sequence = _apply_stop_sequences(
    response_text, request.stop_sequences
)
```

So the same request returns different text depending on `stream`. Demonstrated against
this tree with `stop_sequences: ["END"]` and a generation of `"keep" + "END" + "drop"`:

| | text | stop_reason | stop_sequence |
|---|---|---|---|
| non-streaming | `'keep'` | `stop_sequence` | `END` |
| streaming | `'keepENDdrop'` | `stop_sequence` | `END` |

The streaming client is told a stop sequence fired *and* handed the sequence plus
everything after it. `stop_sequences` exists precisely to prevent that.

**This fork carries `anthropic.py` byte-identical to upstream** — `check_body_divergence.py
--file` reports 21 of 21 shared bodies identical and 28 of 28 module statements
identical — and `git log -S` puts the block in upstream's #1203. So it is not patched
here, per this file's header: a local fix would turn a perfectly aligned file into a
permanent conflict site.

Reproduce (drives the real endpoint through `TestClient`):

```python
import json
from types import SimpleNamespace
from unittest.mock import patch
from fastapi.testclient import TestClient
import mlx_vlm.server as server
import mlx_vlm.server.anthropic as anth
from mlx_vlm.generate import GenerationResult

BODY = {"model": "demo", "max_tokens": 32, "stop_sequences": ["END"],
        "messages": [{"role": "user", "content": "hi"}]}
fake = lambda: (SimpleNamespace(), SimpleNamespace(), SimpleNamespace(model_type="qwen2_vl"))
toks = [GenerationResult(text=t, prompt_tokens=5, generation_tokens=1,
                         finish_reason=("stop" if t == "drop" else None))
        for t in ["keep", "END", "drop"]]

with TestClient(server.app) as c:
    server.runtime.response_generator = None
    with (patch.object(anth, "get_cached_model", return_value=fake()),
          patch.object(anth, "apply_chat_template", return_value="p"),
          patch.object(anth, "stream_generate", side_effect=lambda **k: iter(toks))):
        r = c.post("/v1/messages", json={**BODY, "stream": True})
    print("".join(json.loads(l[6:])["delta"]["text"]
                  for l in r.text.splitlines()
                  if l.startswith("data: ")
                  and json.loads(l[6:]).get("type") == "content_block_delta"))
    # keepENDdrop  — expected: keep
```

The fix upstream is to truncate the accumulated text before emitting each delta and
hold back a trailing *partial* sequence, which is what
`responses_state._partial_tag_start_pos` already does for thinking markers. **The
fork's own `/v1/completions` endpoint had the partial half of this same bug** — see
the `# Fork:` comment on its streaming stop hold-back and
`tests/test_completions_endpoint.py`.

---

## 6. ModernBERT masks overflow to `-inf` in float16 and NaN short texts in a padded batch

`mlx_vlm/models/modernbert/modernbert.py::Model._masks` fills the additive mask with
`-1e9` and then casts it to the compute dtype. float16 tops out at 65504, so the cast
yields `-inf`. A padding query position whose whole sliding window (`local_attention
// 2` on each side, 64 for the published configs) is also padding gets a row of
`-inf` scores, and `mx.fast.scaled_dot_product_attention` softmaxes that row to NaN.
The NaN sits in a padding position, but mean pooling multiplies the hidden state by
the zero mask and `NaN * 0` is NaN, so the whole embedding of the short text is NaN.
Single-text embedding and float32 compute are unaffected; bfloat16 represents `-1e9`
and is unaffected.

Reproduced with `Alibaba-NLP/gte-modernbert-base` (float16 weights) on sixteen
retrieval chunks batched together, token lengths 66 to 448: every row padded by more
than 64 tokens (six of sixteen) came back NaN. `tests/test_modernbert_fp16_mask.py`
reproduces it on a tiny random model and fails against upstream's `_masks`.

**This fork diverges deliberately here**, the second load-bearing divergence after
item 4: `_masks` uses `mx.finfo(dtype).min` instead of `-1e9`, as `bert.py` and
`xlm_roberta.py` already do, marked `# Fork:`. The fused kernel keeps a fully masked
row finite with that constant even at scores of several thousand (checked directly).
Decided 2026-10-21 for the desktop app (P570): the embedder cannot move onto the
MLX task server with NaN rows in batched embedding, and the server batches.

The fix upstream is the same one-line constant change.

---

## 7. Qwen3 text rerankers score every pair the same with the checkpoint's own chat template

`mlx_vlm/server/reranking.py::_score_text_batch` builds the prompt by passing generic
`system` and `user` messages through `tokenizer.apply_chat_template`. The
`Qwen/Qwen3-Reranker-0.6B` repository (revision `e61197e`) now ships a
`chat_template.jinja` written for sentence-transformers' CrossEncoder: it reads the
instruction from the `system` message and the query and document from messages with
roles `query` and `document`. Rendered with the generic messages it emits
`<Query>: ` and `<Document>: ` empty and puts the system text where the instruction
goes, so every (query, document) pair tokenizes to the same prompt and scores
identically.

Reproduced on the real checkpoint on 2026-10-22: five documents, one clearly relevant,
all scored 0.0049 through `score_documents`; the rendered prompt showed the empty
fields.

**This fork diverges deliberately here** (`_text_prompt`, marked `# Fork:`): the prompt
is rendered from the format on the model card (system block, `<Instruct>`, `<Query>`,
`<Document>`, then the fixed assistant suffix the code already appended as tokens),
with no dependency on whatever template the checkpoint carries. After the change the
same five documents score 1.0, 0.0, 1.0, 0.0, 0.0004. Test:
`tests/test_qwen3_reranker_prompt.py`. Decided for the desktop app (P568 screening,
2026-10-22): the candidate cannot be screened, nor served, with constant scores.

The fix upstream is the same: render the published format, or pass `query` and
`document` roles when the checkpoint's template declares them.

---

## 8. Fast tokenizers race on their Rust object: a fork-introduced race with partial upstream exposure

The Hugging Face fast tokenizer mutates its Rust object (`enable_padding`,
`no_padding`, truncation) at the top of every encode whenever the call's target
differs from the object's current state. Those are `&mut self` pyo3 methods, and
`encode_batch` releases the GIL while holding a shared borrow, so a second thread's
settings change fails with `RuntimeError: Already borrowed`. The server turns that into
a 500 for one of two concurrent requests to the same served model.

Measured 2026-10-23 on an in-memory `PreTrainedTokenizerFast` (`tokenizers` 0.22.2;
`transformers` 5.14.1 here, 5.15.0 in the desktop app's interpreter): one thread alternating
`padding=True` and `padding=False` against a second thread running `encode` fails
within the first iterations, 5 of 5 runs. The same mutator against `decode` of 3200
ids, `batch_decode` of 64 sequences of 400 ids and `convert_tokens_to_ids` of 600
tokens never fails over 3000 iterations: those hold the GIL, so the mutator cannot
observe them mid-borrow. The victim set is the encode entry point and the setter, and
the setter and the encode must be one critical section (`_encode_plus` calls the
setter); locking the Rust calls individually would let a second thread's settings
change land between them and return a silently wrong result.

**Where it comes from.** The path both production tracebacks end in, the GPU worker's
own tokenization inside `_process_cached_request` through `_stream_generate` and
`prepare_inputs`, is fork-only (ported in `cb585a75`; upstream's `generation.py` has no
`_process_cached_request`, and its comment at the `_tokenizer_lock` block says its
design keeps tokenization on the caller side so the worker never races request
threads). The fork's retention and anchor encodes in `server/openai.py` and
`generate/common.py` are fork-only too. **Upstream is exposed only where two request
threads use one tokenizer with differing settings outside `_tokenizer_lock`**, which
its embeddings and reranking routes allow (text against image requests). That
exposure is reasoned, not reproduced upstream. In the desktop app's task server it shows at
every chat start, when Open WebUI sends title generation and query generation
together.

**Three partial mitigations stay.** Upstream's `_tokenizer_lock` (`ff295e36`)
serializes the caller-side preprocessing, and also guards thinking-budget state. The
fork's `7e3477b0` added `cached_special_token_encode`, `prewarm_special_token_encodes`
and `_encode_retrying_on_borrow_error` in `prompt_utils.py`. None reaches the worker's
encodes, the request-side encodes outside the preprocessing block, or the direct
tokenizer calls in `server/embeddings.py::_embed` and `server/reranking.py`; a
call-site inventory is the wrong unit (round 1 of the design review kept finding sites).
They stay because retiring them belongs to the upstream-merge session.

**This fork diverges deliberately here**, marked `# Fork:` throughout: the new module
`mlx_vlm/tokenizer_lock.py` rebinds, on each fast tokenizer instance, `_encode_plus` and
`set_truncation_and_padding` to callables that take one re-entrant lock per
instance (a `WeakKeyDictionary` outside the instance, so `copy.deepcopy`,
`pickle.dumps` and `save_pretrained` keep working). Two hooks apply it once at load:
`tokenizer_utils.py::load_tokenizer` and `utils.py::load_processor`, which together
cover the chat path, the embedding and reranker loaders and the tokenizer-only
fallback. `prompt_utils.py` gains a module logger and a warning per retried borrow
error (operator, 2026-10-23), naming the attempt and the tokenizer class and nothing
from the prompt. Decode, `batch_decode`, id lookups and the detokenizers are not
locked, which keeps the worker's per-token decode off the lock; the lock is a leaf and
is never held across a model call, a vision encoder call or media work. The worker's
encodes can wait for one in-flight encode on a request thread, bounded by that encode.
The bound methods are instances of a small callable class whose `__reduce__`
rebuilds it from the restored tokenizer, so `copy.deepcopy` and a pickle round trip
return a serialized tokenizer. A pickled serialized tokenizer references
`mlx_vlm.tokenizer_lock`, so unpickling needs the fork importable. `copy.copy` of a serialized tokenizer is unsupported: the clone's
instance-bound methods act on the original and the two share one Rust backend; use
`copy.deepcopy`. A class lacking either method, or refusing the assignment, logs one
ERROR at load (the class, the attribute and the exception's class name) and is left
unchanged, instead of silently running unprotected.

Tests: `tests/test_tokenizer_concurrency.py` (the instance-level block): the stress
reproduction, lock ownership inside every padding, truncation and encode call driven
through `__call__`, `encode` and `apply_chat_template`, a settings change waiting for an
encode in flight, lock identity, output equality, the loaders, the retry warning, the
version guard and copy safety.

The fix upstream could take is the same serialization applied in `load_tokenizer` and
`load_processor`, or a lock around `_encode_plus` and `set_truncation_and_padding` in
whatever creates the tokenizer.

## 9. Qwen3.5 exact verifier ignored `norm_topk_prob` (resolved in upstream 0.8.3)

`mlx_vlm/models/qwen3_5/speculative_verifier.py`,
`Qwen3_5ExactSpeculativeVerifier._feed_forward` (upstream `4623cf9d`):

```python
scores = mx.take_along_axis(gates, indices, axis=-1)
scores = scores / scores.sum(axis=-1, keepdims=True)
```

#2457 (`c32e07b8`) gave `Qwen3_5MoeSparseMoeBlock` a `norm_topk_prob` flag
(`TextConfig.norm_topk_prob`, default `True`) and made the block renormalize only
when it is set. The exact verifier re-implements the block's routing and still
renormalizes unconditionally, so for a checkpoint with `norm_topk_prob: false` the
verified logits differ from the target's own forward pass and exact speculative
decoding stops being exact.

Reproduce: `test_qwen_exact_verifier_moe_matches_singleton_path` with
`norm_topk_prob=False` added to its `SimpleNamespace` config fails (max abs diff
well above the bf16 tolerance); with `True` it passes.

Upstream commit `bb224121` made the division conditional on
`feed_forward.norm_topk_prob`. The fork test compares the verifier with singleton
decode for both settings.

## 10. Nemotron MTP sampled bf16 video generation drifts from plain decode

`mlx_vlm/tests/test_speculative.py::test_nemotron_mtp_generation_matches_autoregressive`
(upstream `b8bf04c6`, #2528), parametrization `[0.7-dtype1-video]` (temperature 0.7,
`bfloat16`, video input): the MTP-speculative token stream differs from plain
`generate_step` at token 1. The other eleven parametrizations, including bf16 text
and image at 0.7 and every greedy case, pass.

Reproduced on upstream's own tree (`git worktree add <dir> b8bf04c6`, run that
test from `<dir>/mlx_vlm`, which imports the worktree's package) with mlx 0.32.4 on
2026-10-25, so it is not fork code. Likely a bf16 numerics difference between the
batched verify block and the singleton decode step under sampling; not investigated.

**Not patched here** (P600): the stack serves Nemotron draft-OFF. The ported test is
kept verbatim and marked strict-xfail through `tests/conftest.py`'s
`KNOWN_UPSTREAM_FAILURES`, so it turns red when upstream fixes it.

**2026-12-22 (sync to v0.8.5, `17b6dd1d`):** this case now passes on both trees, so its
known-failure entry is removed. The greedy bf16 image case (`[0-dtype1-image]`) passes
upstream and fails here. Its two best logits at token 10 are one bf16 rounding step
apart. Plain decode rounds them to a tie when it normalizes, the fork's block verify
does not, because its layers are not bit-exact with single-token decode in bf16 (the
upstream verifier's are). Every float32 case is exact. It is a fork divergence, listed in
`FORK_DIVERGENT_UPSTREAM_TESTS`. The stack serves
`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` without a drafter.

## 11. `nemotron_h_nano_omni`'s `output_hidden_states` disagrees with its layers' inputs

`mlx_vlm/tests/test_models.py::test_model_contract[nemotron_bolt]` and
`[nemotron_super_vl]` (both `nemotron_h_nano_omni`, #2528): the
`language_hidden_states` check compares `output.hidden_states[:-1]` with the inputs
each layer actually received, and every element differs by an almost constant
per-position factor (about 0.64). That looks like a normalization or residual
scaling applied to the returned states but not to the layer inputs.

Reproduced on upstream's own trees (`b8bf04c6` and `e9af3766`, worktree, mlx 0.32.3
and 0.32.4) on 2026-10-25, so it is not fork code. Not investigated further.

**Not patched here** (P600): nothing downstream reads `output_hidden_states` from
this model. Both parametrizations are strict-xfailed through
`tests/conftest.py`'s `KNOWN_UPSTREAM_FAILURES`.

## 12. The Qwen3.5 exact verifier's q/k normalization no longer matches decode

`mlx_vlm/models/qwen3_5/language.py::Qwen3_5GatedDeltaNet._normalize_qk` changed its
RMSNorm epsilon from `1e-6` to `1e-6 / head_width` (upstream `b8bf04c6`, #2541). That
makes it the L2 normalization upstream intended. The verifier's copy,
`speculative_verifier.py::Qwen3_5ExactSpeculativeVerifier._normalize_gated_delta_qk`,
kept `1e-6`. Verify and plain decode therefore build slightly different gated-delta
states. Greedy emission still matches, but the recurrent and KV state after an MTP
round no longer equals the plain path's.

Found by the fork's exact-MTP tests (`test_mtp_stop_state.py`,
`test_mtp_session_cancel.py`, `test_mtp_thinking_budget.py`,
`test_mtp_zero_budget.py`). Seven of them failed after the stage C merge and pass
with the fix.

**This fork diverges deliberately here**: the stack's MTP serving relies on
verify == decode state (P369's session exactness). `_normalize_gated_delta_qk`
delegates to the layer's own `_normalize_qk` when it has one (marked `# Fork:`),
falling back to upstream's body otherwise, so any later change to the layer flows
through. The fix upstream could take is the same delegation, or the same epsilon
in both copies.

## 13. LoRA/PEFT cannot target NVFP4 projections that carry a global scale

#2437 (`035d6abb`) loads NVFP4 linears that have a per-tensor global scale
(`weight_scale_2` / `weight_global_scale`) as `quantization/nvfp4.py::ScaledQuantizedLinear`,
an `nn.Module` wrapper. Before that change they loaded as ordinary
`nn.QuantizedLinear`. `trainer/peft/utils.py` (target discovery) and
`trainer/peft/lora.py` (`_to_lora`, restore and fuse) accept only `nn.Linear` /
`nn.QuantizedLinear`. On such a checkpoint, adapter discovery silently skips those
projections, and explicitly restoring an adapter that targets one raises
`Can't convert layer of type ScaledQuantizedLinear to LoRA`.

Found by the stage A change review (codex) of the 2026-10-25 sync. Confirmed by
reading `trainer/peft/`, which is byte-identical to upstream `e9af3766`.

**Not patched here** (P600): the stack does not fine-tune NVFP4 checkpoints.

## 14. `singleton_quantized_linear` is not bitwise equal to decode for K <= 128

`models/quantized_verifier.py::singleton_quantized_linear` (#2127) computes a
`[B, T, K]` block with one `mx.gather_qmm` so each row gets "singleton qmv
arithmetic". MLX's `dispatch_qmv` (`mlx/backend/metal/quantized.cpp`, identical in
v0.32.3 and v0.32.4) routes a plain `quantized_matmul` with `K == 128 || (K == 64 &&
bits >= 2)`, power-of-two bits and no global scale to `qmv_quad` (quad-group
reduction); `gather_qmv` never does (simd reduction). The reduction trees differ, so
for K <= 128 verify differs from decode by one output ulp on some inputs.

Measured over 40 seeds per configuration, `[1, 2, K]` bf16: on mlx 0.32.3 only 8-bit
K in {64, 128} mismatch; on 0.32.4 the 2- and 4-bit cases do too. Every other K and
bit width matched. In the fork's E1a mixed fixture the 8-bit `linear_attn.out_proj`
(K = 128) reaches it through `speculative/ops/linear.py::_target_verify_quantized_linear`,
which is upstream-identical; the fork's exact affine kernel does not apply because
`supports_optimized_affine_head` rejects K % 512 != 0.

A second geometry, **mlx 0.32.4 only**: when the output width `N` is not a multiple
of 8 the plain call takes `qmv_fast` with partial rows, while `gather_qmv` is still
gated on `N % 8 == 0` and never does. Confirmed for bf16 and fp16, 4- and 8-bit,
K in {512, 1024}, N in {7, 12, 100}; none on 0.32.3.

Upstream already knows the shape: `models/linear.py::native_batch_linear` guards its
own call with `K % 512 == 0`; the speculative path has no such guard.

**This fork diverges deliberately here**: for `x.shape[-1] <= 128` or `N % 8 != 0` the function runs
each `[b, t]` row as the decode call itself and concatenates (marked `# Fork:`), exact
by construction; the `gather_qmm` path is kept only when K > 128 and N % 8 == 0. Pinned by
`tests/test_singleton_quantized_narrow.py`. The fix upstream could take is the same
per-row path, or a guard at the speculative caller requiring both `K % 512 == 0` and `N % 8 == 0` (the K guard alone does not cover the odd-N geometry).

## 15. Packed sink attention mishandles broadcast masks beyond the short-context kernel

Upstream `e46fb77e` routes some TurboQuant sink requests through tiled packed attention. With 2,049 keys, a single query and a key-only mask, `_apply_attention_mask` reads a nonexistent query dimension. Slicing an explicitly singleton key axis at a later tile can also yield an empty mask.

The fork gives scalar and vector masks their implicit query/key axes and preserves singleton axes at each slice. Compare the packed result with the dense reference in `test_packed_decode_broadcast_mask_with_sink` before retiring this adaptation.

## 16. Packed attention changes sink-free TurboQuant numerics

Upstream `e46fb77e` introduces a fused short-context MSE kernel and folds query
rows into the repeat axis for tiled attention, including calls without sinks.
On MLX and MLX-Metal 0.32.4, both changes affect the fork's existing sink-free
TQ4 results. Disabling the short kernel alone still fails all three A3
byte-parity goldens, and keeping the original tiled layout alone also fails
all three when the short kernel remains eligible.

The fork uses the original grouped codec inputs when there are no sinks.
Calls with sinks retain upstream's short kernel and folded tiled layout,
including sink initialization in the shared online softmax. Before retiring
this adaptation, run the unchanged A3 byte-parity tests in
`tests/test_tq4_impl_model.py` and `tests/test_tq4_m72_generation.py` and the
packed sink tests in `tests/test_batch_turboquant_attention.py` and
`tests/test_cache.py`.

Upstream `55feb9bb` (#3001, 2026-12-30 sync) adds the same folded layout to
`prefill_attention` for MSE keys: every query row of a head goes into the repeat
axis, and the scores of all keys are held at once. Upstream's fallback there was a
full dequantization, so for upstream it saves memory. The fork's fallback is the
tiled loop, so here it would cost memory and change the output: for one block of
512 queries over 60,000 keys (8 query heads, 128 dimensions) the tiled loop peaks
at 18 MiB and the packed route at 1,060 MiB, and the two differ by up to 7e-4 on
random 4-bit states (measured on MLX 0.32.4). The method keeps upstream's branch.
The attention dispatch in `models/base.py` passes `packed_mse_keys=False` and gets
`None` for MSE keys, as before the merge. A string `"causal"` mask never took the
new branch. Test: `test_dispatch_keeps_mse_keys_on_the_tiled_loop` in
`tests/test_turboquant_fused_prefill.py`. The serial APC sizes a lone row by that
tile (`apc_serial.packed_tile_from_cache`), so retire the flag only together with
that accounting.

**What the flag does not cover.** It keeps MSE keys off upstream's new branch, no
more. "The dispatch stays on the tiled loop" holds in the default configuration
only. With the fork's own opt-in (`TQ_FUSED_PREFILL=1`, or `fused_prefill=True`) an
eligible cache (MSE keys and values, 3 or 4 bits, a width that is a multiple of 8,
values as wide as the keys) takes `mse_prefill` before the flag is read, and that path also holds every score:
about 2.2 GiB against 48 MiB for the geometry above (measured, the same before and
after the merge). `packed_tile_from_cache` already answers `(0, 0)` for such a
cache. A product-key cache (`TQ_KV_QUANT_MODE=prod`) takes upstream's older branch
of the same method, with or without the flag.

## 17. Qwen3-VL matmul patch projection changes Qwen3.5 vision output

At upstream `e46fb77e`, the matmul path changes BF16 patch projection values.
The dense Qwen3.5 runtime model keeps the released `d6ed7843` Conv3d projection.
FP32 matmul accumulation with one BF16 rounding still changed outputs on the
blind Uniform holdout. Qwen3.5 MoE uses the upstream matmul after the Conv3d
trial hit memory pressure in the Ornith self-grader. Retire the dense fallback
when the upstream path passes patch projection and routing checks, the blind
dense visual holdout, and caller qualification.

## 18. Compiled ASR adapter training raises `IndexError`

`mlx_vlm/tests/test_training_asr.py::test_compile_matches_eager_adapter_updates`,
parametrizations `[granite_speech-None]` and `[qwen3_asr-None]` (upstream v0.8.5,
`17b6dd1d`): with `args.compile = True` the training step raises
`IndexError: unordered_map::at: key not found` in `trainer/common/engine.py`. The eager
step and the other two parametrizations pass.

Reproduced on upstream's own tree (a worktree at `17b6dd1d`) with mlx 0.32.4 on
2026-12-22, on every run, so it is not fork code. Cause not investigated.

**Not patched here:** the stack does not train. Both cases are strict-xfail through
`KNOWN_UPSTREAM_FAILURES` in `tests/conftest.py`.

## 19. A resumable session keeps its failed engine in memory

`InferenceSession.put` (`server/sessions.py`, upstream v0.8.6, `aaa362c0`) stores the
exception a failed batch raised. The exception's traceback holds the frames of the step,
so the engine and its arrays stay alive for as long as the session is resumable, also
after `_close_batch`. After an out-of-memory error, the retry then has less memory.

**Patched here:** the session stores a new `ValueError` with the same message, which is
what `check()` raised already. Test:
`test_failed_session_does_not_keep_the_failed_engine` in `tests/test_server.py`.

In the same code, `_schedule_continuations` lets an exception from `engine.remove` or
`BatchGenerator.discard` escape. Upstream's worker then ends; the fork's worker caught it
and retried the same row forever, before it read the request queue. The fork ends that
row's batch. Test: `test_failed_continuation_move_does_not_stall_the_worker`.

## 20. A cached chat takes another image of the same size for its own

`PromptCacheState.find_prefix_length` (`generate/common.py`) compares token ids and
video timing only. An image is a run of equal placeholder ids, so when an earlier image
is replaced by one of the same size, the cached part still matches and the answer is
about the old image. Seen live on two served models (2026-12-24).

**Patched here (C493):** the state keeps a hash of the request's media and matches only
when it is equal. Tests: `tests/test_session_media_identity_fork.py`. Offered upstream
as #3057, open at `d2fb697a`.

## 21. The second turn of a video chat fails

`apply_chat_template` (`prompt_utils.py`) gives every message of a chat every video, so
from the second turn on there are more placeholders than videos ("index 1 is out of
bounds"). Only `muse_glimmer` had an exception. Sounds all move to the newest user turn.
In the same area: a message that is only a video gets HTTP 400
(`_ensure_effective_input`), and the instruction of a forced tool call goes to an older
turn when the newest one is a list (`_with_tool_choice_instruction`).

**Resolved upstream in part (2026-12-30 sync, `b408b717`, #3056):** upstream keeps
videos, sounds and per-video frame rates on the turn they came with and asks for a
forced tool call on the newest user turn. The fork's own copy of that fix (C495) is
retired, and `tests/test_processors.py::TestChatMediaTurns` is the test. Two
differences from the retired copy: `audio_url` parts count as sound, and the tool
instruction is joined to the last text part of the turn (the fork added a part of
its own).

**Only those hunks are upstream's. Neither file is.** What was retired is the media
code of `normalize_image_content`, of two `MessageFormatter` methods and of
`apply_chat_template`, and the list branch of `_with_tool_choice_instruction`.
`prompt_utils.py` is fork-owned in all of these, and a sync must keep them:

- the tokenizer concurrency guard (`_encode_retrying_on_borrow_error`,
  `cached_special_token_encode`, `prewarm_special_token_encodes`; item 8);
- the thinking registries (`ThinkingFormat`, `THINKING_FORMATS`,
  `detect_thinking_format`, `prompt_is_inside_thinking`) and
  `get_cache_alignment_kwargs`;
- the text-model fallback in `MessageFormatter.__init__` and `format_message`;
- prompt provenance in `get_chat_template` (C461);
- in `apply_chat_template`, the choice of the turn for unmarked media (item 25).

`tools/policy.py` was byte-identical to upstream from this sync until item 26.

**Still patched here (C495):** a message that is only a video is accepted
(`_ensure_effective_input` in `server/openai.py`), and the chat route hands audio and
videos to the model. Tests: `tests/test_chat_route_media_fork.py`.

## 22. The video mode of one image processor is shared by all threads

`models/nemotron_h_nano_omni`: the processor sets `_is_video_mode` on the image processor
while it reads a video. An image that another thread reads at that moment gets the size
rules of a video. **Patched here (C495):** the mode belongs to the thread. Offered
upstream as #3055, open at `d2fb697a`.

## 23. A compiled slice in `mistral_large4` fails when the cache grows

`_indexer_scores` is compiled with `shapeless=True` and slices its mask inside. If the
first decode step after a load has a mask per head, the next one raises "Slice cannot
infer output shapes". The parametrization `[True-255]` of
`test_mistral_large4_decode_cache_matches_unfused_attention` shows it when it runs alone.

**Patched here (C498):** the slice stays outside. Test:
`tests/test_mistral_large4_mask_fork.py`. `mx.take` inside the compiled function is no
way out: on mlx 0.32.4 it gives wrong scores once the cache grows. Offered upstream as
#3054, open at `d2fb697a`.

## 24. Penalties do not see the tokens of a reused prefix

`generate_step` starts the history of the repetition, presence and frequency penalties
from the ids it is given. After a cache hit these are the new tokens only, so a turn of
fewer than 20 new tokens can be answered differently with and without the cache. Read in
the code, not run. **Not patched yet (C497).**

## 25. Media without a marker goes to a turn that cannot show it

`apply_chat_template` (`prompt_utils.py`, upstream `d2fb697a`) gives images, sounds and
videos that come beside the messages to the last turn that is not a system, assistant
or tool turn. That can be a developer turn, any other role, or a user message that
carries tool fields and is passed to the template as it is. No format adds a
placeholder there, except that `paligemma` adds its image marker on any role (checked
for all 113 formats). So after `[user, developer]` the media gets no placeholder and
the model never sees it. Nothing is reported. For images and sounds this is so on the
fork before the sync too. For videos the fork placed the clip on the developer turn
until its video formatter took upstream's user-only rule (2026-12-30 follow-up); from
then on the clip was dropped as upstream drops it.

**Patched here:**

- The last user turn that is formatted as one takes such media. A user turn whose tool
  fields are empty (`tool_calls: []`, `tool_call_id: null`) is formatted as a user
  turn; upstream passes it through as a tool message.
- Where a prompt has no such turn, upstream's choice stands, and so it does for the
  three formats that render their last message only (`paligemma`, `florence2`,
  `falcon_ocr`): their rendered prompt is what it was.
- A warning names the media that got no placeholder. It is raised only where the
  format would have marked that media on a user turn and the turn that took it does
  not show it: no turn, a tool message, a role the format adds nothing for, or a
  message the format does not render. It covers a single message as well as a list.

Tests: `tests/test_media_without_marker_fork.py`.

**What the server's routes do** (read in the code, not run against a server). The chat
route takes media from user turns only and leaves a marker for each part, the
responses route marks its images, and a marked part keeps its turn. One case is not
covered by that, and it is not patched: for a processor without native video the chat
route samples the clip into frames and gives them as unmarked images
(`resolve_video_inputs`), while the message keeps its video marker, which such a format
ignores. The frames then go to the last user turn. With an earlier turn that held the
clip and a later question, both frame placeholders are on the later question
(reproduced for `gemma3`, the same before the sync). To fix it, the route would have
to leave one image marker per frame on the turn of the clip.

Beside the server this item matters for `generate`, `stream_generate` and the CLI,
which give media beside the messages.

## 26. A forced tool call strips the start of the user's text

`_with_tool_choice_instruction` (`tools/policy.py`) joins the instruction to the text
and strips the result: `f"{text}\n\n{instruction}".strip()`. The strip also takes the
leading whitespace of the text, so `    value = 1` arrives as `value = 1`. Upstream does
this for the system prompt and for a plain-text user turn (as the fork did before the
sync), and since `b408b717` for the last text part of a list turn too, where the fork's
retired copy had added a part of its own and left the text alone.

**Patched here:** the text is kept as it came; a text that is empty or only whitespace
gives the instruction alone, as before. Upstream's placement is unchanged. Tests:
`tests/test_media_without_marker_fork.py` (the three `test_a_forced_tool_call_*`).

## 27. The DFlash round loops commit before they stop, and the EOS stop of direct generation

Three defects, each reproduced with the real round loops and a stand-in verifier. The
first is in the loops themselves and is older than `7de942d0`; the other two came with
it (#1834), which gives `_dflash_rounds` and `_dflash_rounds_batch` the model's EOS ids
from `run_speculative_rounds`.

- **The cache holds more than was emitted.** A round commits its accepted block
  before it emits a token of it. With the first token `10` and the accepted drafts
  `[99, 21, 22]`, where `99` is EOS, the cache holds `10, 99, 21, 22` when `99` is
  emitted. Whatever ends the generation there leaves two tokens in the cache that
  nobody received: the caller's own stop (the same before `7de942d0`), the server's
  `stop_check`, or since `7de942d0` the loop's EOS set. With that set the batched loop
  also yields one empty step (`[None]`) for each token of the block after EOS.
- **A row that ends is not removed from every cache.** The batched loop filters the
  caches that have a `filter` method and skips the others. `KVCache` has none and
  `ArraysCache` has one, and a `qwen3_5` cache holds both. With the first tokens
  `[EOS, 10]` and an EOS set, the first verify gets one input row, one `ArraysCache`
  row and two `KVCache` rows.
- **The model's EOS overrides the caller's stop.** `generate(stopping_criteria=...)`
  replaces the stop rule, but with the EOS set the rounds still end at the config's
  EOS. The outer loop then reports `finish_reason="length"`.

**What reaches the server.** The first defect does: `run_speculative_server_rounds`
runs the same loops, and the block is committed before `stop_check` sees its tokens
(`test_the_servers_round_has_committed_its_block_when_stop_check_ends_it`). It does no
harm there, because `SpeculativeGenerationBatch` drops its prompt cache when its rows
have ended and nothing reads it again
(`test_the_servers_batch_drops_that_cache_when_it_ends`). The other two do not: the
server's wrapper gives the loops no EOS set, even when it is given one
(`test_the_servers_rounds_stop_by_stop_check_alone`), its batch cache factory turns a
`KVCache` into a `BatchKVCache`, which has `filter` (read in the code), and the inline
path never takes a DFlash drafter. All three
tests are in `tests/test_dflash_eos_fork.py`. The stack's registry selects `mtp`
drafters only.

**Who is harmed.** A direct caller (`generate_step`, `generate`, `stream_generate`,
the CLI with `--draft-kind dflash`) that keeps the prompt cache after the generation:
the cache is longer than the tokens it was given.

**Not patched here.** Patch it when such a caller appears: apply the stop rule to the
walk before the commit, filter or refuse caches without `filter`, and take the stop
rule from the caller.

## 28. The MSE-key branch of `prefill_attention` raises for two layouts

Upstream `55feb9bb` (#3001; see item 16). Both reproduced on `d2fb697a`, through the
method and through upstream's own dispatch:

- **Values narrower than keys.** The branch sizes the value kernel and its output by
  the query width. With keys of width 128 and values of width 64 (a layout that
  `tests/test_cache.py::test_turboquant_packed_attention_geometries` covers for
  `quantized_attention`) it raises
  `Shapes (1,2,4,3,128) and (64) cannot be broadcast`.
- **A mask with one entry per query head.** A mask of `[1, 8, L, T]` over 2 key heads
  becomes `[1, 8, 1, L, T]` against scores of `[1, 2, 4, L, T]` and raises. The older
  product-key branch of the same method has the same mask code, so this one is not
  new for `TQ_KV_QUANT_MODE=prod`.

**Not patched here.** Before `55feb9bb` the method answered `None` for MSE keys and
the caller fell back. The fork's dispatch still gets `None` (`packed_mse_keys=False`)
and aligns the mask itself (`align_attention_mask_to_scores`), so in the default
configuration both layouts give the unquantized reference result there:
`test_dispatch_serves_values_narrower_than_keys[default]` and
`test_dispatch_serves_a_bias_per_query_head` in
`tests/test_turboquant_fused_prefill.py`. A direct call of the method raises, and so
does the opt-in product-key mode with such a mask. Nothing served takes either.

**The fork's own opt-in had the first layout wrong too.** With `TQ_FUSED_PREFILL=1`
the decomposed prefill (`_mse_prefill_decomposed`, fork code, older than this sync)
shaped its result by the query width and raised for values narrower than keys
(`Cannot reshape array of size 1536 into shape (1,8,3,128)`), through the dispatch as
well. Patched: such a cache is not eligible for that path and takes the tiled loop
(`test_dispatch_serves_values_narrower_than_keys[fused-opt-in]`).
