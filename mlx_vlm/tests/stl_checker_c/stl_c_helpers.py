"""Checker helpers, track C (C461 quoted special tokens), two text-only models.

Not collected. Everything here is the checker's own: an independent oracle for
the spec's criterion 1 that only uses public entry points of the fork
(``prompt_utils.apply_chat_template``, ``utils.prepare_inputs`` and the FastAPI
app) plus the real tokenizer of each model as the Hugging Face cache holds it.

Models (revisions pinned; a missing snapshot FAILS naming the model):

* ``NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`` at ``55ac8c89`` (thinking
  template, about 1000 added tokens)
* ``Qwen2.5-1.5B-Instruct-4bit`` at ``8b403126`` (the task model, no thinking)

Both are text-only: the processor is the tokenizer itself, there is no image or
video processor and no media token id, so acceptance criterion 1(d) and the
media parts of 1(a) do not apply to them.
"""

import ast
import hashlib
import importlib
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"

THINKING_MODEL = "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
TASK_MODEL = "Qwen2.5-1.5B-Instruct-4bit"
V_MODEL = "Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed"

MODELS = {
    THINKING_MODEL: {
        "repo": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit",
        "revision": "55ac8c89",
        "added_tokens_file": "C-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit-added-tokens.txt",
        "thinking": True,
    },
    TASK_MODEL: {
        "repo": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "revision": "8b403126",
        "added_tokens_file": "C-Qwen2.5-1.5B-Instruct-4bit-added-tokens.txt",
        "thinking": False,
    },
    V_MODEL: {
        "repo": "caslca/Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed",
        "revision": "1dd70b36",
        "added_tokens_file": None,
        "thinking": True,
    },
}
TEXT_ONLY_MODELS = [THINKING_MODEL, TASK_MODEL]

_STACKS = {}


# --------------------------------------------------------------------------- loading


def resolve(model):
    from mlx_vlm.utils import get_model_path

    info = MODELS[model]
    try:
        path = get_model_path(info["repo"], local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"model {model} ({info['repo']}) is absent from the Hugging Face "
            f"cache: {type(exc).__name__}: {exc}"
        )
    if not Path(path).name.startswith(info["revision"]):
        pytest.fail(
            f"model {model}: the cache's refs/main is {Path(path).name}, the "
            f"audited revision is {info['revision']}"
        )
    return Path(path)


def load_stack(model):
    """Processor, tokenizer and config built the way ``utils.load`` builds them,
    without weights."""
    if model in _STACKS:
        return _STACKS[model]
    from mlx_vlm.utils import load_config, load_image_processor, load_processor

    path = resolve(model)
    cfg = load_config(path)
    importlib.import_module(f"mlx_vlm.models.{cfg['model_type']}")
    proc = load_processor(path, True, eos_token_ids=cfg.get("eos_token_id"))
    image_processor = load_image_processor(path)
    if image_processor is not None:
        proc.image_processor = image_processor
    tok = getattr(proc, "tokenizer", None) or proc
    added = {
        int(i): (t.content, bool(t.special))
        for i, t in tok.added_tokens_decoder.items()
    }
    stack = SimpleNamespace(
        model=model,
        info=MODELS[model],
        path=path,
        cfg=cfg,
        proc=proc,
        tok=tok,
        added=added,
        protected=frozenset(added),
        spellings={c: i for i, (c, _) in added.items()},
        ordinary=ordinary_encoder(tok),
        has_image_processor=image_processor is not None,
    )
    _STACKS[model] = stack
    return stack


def ordinary_encoder(tok):
    """The checker's own oracle for 'the ordinary encoder': the backend tokenizer's
    JSON with every added token (special or not) removed."""
    import tokenizers

    backend = getattr(tok, "backend_tokenizer", None) or tok._tokenizer
    data = json.loads(backend.to_str())
    data["added_tokens"] = []
    data["padding"] = None
    data["truncation"] = None
    enc = tokenizers.Tokenizer.from_str(json.dumps(data))
    return lambda text: (
        list(enc.encode(text, add_special_tokens=False).ids) if text else []
    )


def parse_added_tokens_file(name):
    rows = []
    for line in (FIXTURES / name).read_text().splitlines():
        i, special, content = line.split("\t", 2)
        rows.append((int(i), special == "True", ast.literal_eval(content)))
    return rows


def template_sha(stack):
    return hashlib.sha256(stack.proc.chat_template.encode()).hexdigest()


def tokenizer_json_sha(stack):
    return hashlib.sha256((stack.path / "tokenizer.json").read_bytes()).hexdigest()


# --------------------------------------------------------------------------- render / ids


def render(stack, messages, *, tools=None, add_generation_prompt=True, **kwargs):
    """The one render point the server uses (``prompt_utils.apply_chat_template``)."""
    from mlx_vlm.prompt_utils import apply_chat_template

    return apply_chat_template(
        stack.proc,
        stack.cfg,
        messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        **kwargs,
    )


def add_special_tokens_for(stack):
    from mlx_vlm.utils import should_add_special_tokens

    return should_add_special_tokens(stack.cfg["model_type"], stack.proc)


def prepare(stack, prompt, **media):
    from mlx_vlm.utils import prepare_inputs

    return prepare_inputs(
        stack.proc,
        prompts=prompt,
        add_special_tokens=add_special_tokens_for(stack),
        **media,
    )


def ids_of(inputs, row=0):
    arr = inputs["input_ids"]
    if arr.ndim == 1:
        return [int(t) for t in arr.tolist()]
    return [int(t) for t in arr[row].tolist()]


def served(stack, prompt):
    """The ids the model sees for ``prompt`` (the rendering as the server holds it)."""
    return ids_of(prepare(stack, prompt))


def today(stack, prompt):
    """Today's encoding: the plain string through the same call."""
    return served(stack, str(prompt))


def direct_today(stack, text):
    """Today's tokenization by the tokenizer itself (no fork code on the path)."""
    return list(stack.tok(text, add_special_tokens=False)["input_ids"])


# --------------------------------------------------------------------------- the 1(b) oracle


def _occurrences(text, spans, payload):
    out = []
    for pre, suf in spans:
        needle = pre + payload + suf
        start = text.find(needle)
        while start >= 0:
            out.append((start + len(pre), start + len(pre) + len(payload)))
            start = text.find(needle, start + len(needle))
    return sorted(set(out))


def expected_with_payload(stack, text, ranges):
    """Criterion 1(b) oracle. ``ranges`` are the payload byte ranges of ``text``.

    Today's encoding supplies every id outside the payload; each payload range is
    widened to the protected tokens of today's encoding that consume one of its
    bytes (spellings completed by template bytes), then the ordinary run between
    the nearest untouched protected tokens (template markers) is encoded whole by
    the ordinary encoder (no per-field chunking). Returns (ids, runs) with runs
    as (start, end) index pairs of the ordinary ids in the result."""
    enc = stack.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
    prot = [
        (i, s, e)
        for i, (t, (s, e)) in enumerate(zip(ids, offsets))
        if t in stack.protected
    ]
    # a protected token of today's encoding that consumes ANY payload byte is
    # untrusted (it is payload, or payload completed by template bytes)
    touched = {i for i, s, e in prot if any(s < hi and e > lo for lo, hi in ranges)}
    trusted = [(i, s, e) for i, s, e in prot if i not in touched]
    gaps = {}
    for lo, hi in ranges:
        for i, s, e in prot:
            if i in touched and s < hi and e > lo:
                lo, hi = min(lo, s), max(hi, e)
        before = [i for i, s, e in trusted if e <= lo]
        after = [i for i, s, e in trusted if s >= hi]
        assert before and after, "payload must sit between template markers"
        a_index, b_index = max(before) + 1, min(after)
        gaps[(a_index, b_index)] = (offsets[a_index - 1][1], offsets[b_index][0])
    out, runs, cursor = [], [], 0
    for (a_index, b_index), (a, b) in sorted(gaps.items()):
        assert a_index >= cursor, "overlapping payload runs"
        out += ids[cursor:a_index]
        middle = stack.ordinary(text[a:b])
        runs.append((len(out), len(out) + len(middle)))
        out += middle
        cursor = b_index
    out += ids[cursor:]
    return out, runs


def check_payload(stack, prompt, case):
    """Problems (list of str) for ``case`` rendered into ``prompt``; also returns
    (served, expected, found) where ``found`` is False when the template dropped
    the payload (then nothing may leak)."""
    text = str(prompt)
    ranges = _occurrences(text, case.spans, case.payload)
    got = served(stack, prompt)
    if not ranges:
        return [], got, None, False
    expected, runs = expected_with_payload(stack, text, ranges)
    problems = []
    if got != expected:
        first = next(
            (i for i, (a, b) in enumerate(zip(got, expected)) if a != b),
            min(len(got), len(expected)),
        )
        problems.append(
            f"ids differ from the oracle at index {first} "
            f"(served {len(got)} ids, oracle {len(expected)}; "
            f"served[{first}]={got[first:first + 1]}, oracle={expected[first:first + 1]}; "
            f"served == today: {got == today(stack, prompt)})"
        )
    for s, e in runs:
        leaked = sorted(stack.protected.intersection(got[s:e]))
        if leaked:
            problems.append(f"protected ids {leaked[:4]} inside the payload run")
    return problems, got, expected, True


# --------------------------------------------------------------------------- the oracle's own checks


def spelling_list(stack):
    return sorted(stack.spellings, key=stack.spellings.get)


# --------------------------------------------------------------------------- endpoint driver


class _Captured(Exception):
    pass


def _stand_in_model(stack):
    package = importlib.import_module(f"mlx_vlm.models.{stack.cfg['model_type']}")
    try:
        config = package.ModelConfig.from_dict(stack.cfg)
    except Exception:  # noqa: BLE001
        config = SimpleNamespace(**stack.cfg)
    if not hasattr(config, "eos_token_id"):
        config.eos_token_id = stack.cfg.get("eos_token_id")
    return SimpleNamespace(config=config)


def _delivered_content(body, response):
    """The assistant text the client receives from a chat completions response."""
    if body.get("stream"):
        text = ""
        for line in response.text.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                for choice in json.loads(line[6:]).get("choices") or []:
                    text += (choice.get("delta") or {}).get("content") or ""
        return text
    try:
        return response.json()["choices"][0]["message"].get("content") or ""
    except Exception:  # noqa: BLE001
        return ""


def serve(stack, requests, *, generator=False, reply=("ok",), session=False):
    """POST each request body to the real FastAPI app, with the model replaced by
    a weightless stand-in whose generation stops at the one point where the served
    ids exist (``generate.dispatch._prepare_generation_inputs``). A body's
    ``_path`` picks the endpoint (default chat completions). Returns, per request,
    ``{"status", "ids", "json"}``."""
    from fastapi.testclient import TestClient

    import mlx_vlm.server as server
    from mlx_vlm.generate import dispatch
    from mlx_vlm.generate.common import GenerationResult
    from mlx_vlm.server import anthropic as server_anthropic
    from mlx_vlm.server import openai as server_openai

    model = _stand_in_model(stack)
    captured = []
    real_prepare = dispatch._prepare_generation_inputs
    real_stream = dispatch.stream_generate

    def capture(*args, **kwargs):
        input_ids, *_ = real_prepare(*args, **kwargs)
        captured.append([int(t) for t in input_ids.reshape(-1).tolist()])
        raise _Captured

    retained = []

    def note_retention(retention):
        if retention is None or retention.canonical_suffix_fn is None:
            retained.append(None)
        else:
            suffix = retention.canonical_suffix_fn("".join(reply), captured[-1])
            retained.append({"boundary": retention.boundary, "suffix": suffix})

    def run_until_captured(kwargs):
        retention = kwargs.get("session_retention")
        try:
            next(real_stream(**kwargs))
        except _Captured:
            pass
        note_retention(retention)

    def generate(**kwargs):
        run_until_captured(kwargs)
        return GenerationResult(
            text="".join(reply),
            token=1,
            prompt_tokens=len(captured[-1]) if captured else 0,
            generation_tokens=len(reply),
            finish_reason="stop",
        )

    def stream_generate(**kwargs):
        run_until_captured(kwargs)
        for index, text in enumerate(reply):
            yield GenerationResult(
                text=text,
                token=1,
                prompt_tokens=len(captured[-1]) if captured else 0,
                generation_tokens=index + 1,
                finish_reason="stop" if index == len(reply) - 1 else None,
            )

    class Generator:
        def stop_and_join(self):
            pass

        def validate_context_budget(self, prompt, **kwargs):
            pass

        def _cpu_preprocess(
            self, prompt, images=None, audio=None, videos=None, **preprocessing_kwargs
        ):
            from mlx_vlm.utils import prepare_inputs

            return prepare_inputs(
                stack.proc,
                images=images,
                audio=audio,
                videos=videos,
                prompts=prompt,
                add_special_tokens=add_special_tokens_for(stack),
                **preprocessing_kwargs,
            )

        def generate(
            self, prompt, images=None, audio=None, args=None, videos=None, **extra
        ):
            from mlx_vlm.server.generation import StreamingToken

            extra.pop("session", None)
            if videos is not None:
                extra["videos"] = videos
            input_ids, *_ = real_prepare(
                model, stack.proc, prompt, images, audio, extra.get("videos"), {}
            )
            captured.append([int(t) for t in input_ids.reshape(-1).tolist()])
            note_retention(extra.get("session_retention"))
            tokens = [
                StreamingToken(
                    text=text,
                    token=1,
                    logprobs=0.0,
                    finish_reason="stop" if i == len(reply) - 1 else None,
                )
                for i, text in enumerate(reply)
            ]
            return SimpleNamespace(prompt_tokens=len(captured[-1])), iter(tokens)

    patches = [
        patch.object(dispatch, "_prepare_generation_inputs", capture),
        patch.object(
            server.runtime, "response_generator", Generator() if generator else None
        ),
    ]
    loader = lambda *a, **k: (model, stack.proc, model.config)  # noqa: E731
    for module in (server, server_openai, server_anthropic, server._app_module):
        for name, value in (
            ("get_cached_model", loader),
            ("stream_generate", stream_generate),
            ("generate", generate),
        ):
            if hasattr(module, name):
                patches.append(patch.object(module, name, value))

    if session:
        from mlx_vlm.generate import PromptCacheState

        states = {}

        def resolve_session(http_request, request):
            return "c", states.setdefault("c", PromptCacheState()), None

        patches.append(patch.object(server_openai, "_resolve_session", resolve_session))

    results = []
    with ExitStack() as exit_stack:
        for item in patches:
            exit_stack.enter_context(item)
        client = exit_stack.enter_context(TestClient(server.app))
        for body in requests:
            body = dict(body)
            path = body.pop("_path", "/v1/chat/completions")
            body.setdefault("stream", False)
            before = len(captured)
            response = client.post(path, json=body)
            try:
                payload = response.json()
            except Exception:  # noqa: BLE001
                payload = None
            got = len(captured) > before
            results.append(
                {
                    "status": response.status_code,
                    "ids": captured[-1] if got else None,
                    "retained": retained[-1] if got and retained else None,
                    "content": _delivered_content(body, response),
                    "json": payload,
                    "text": response.text,
                }
            )
    return results


def protected_sequence(stack, ids):
    """The (position, id) of every protected id: the request's control structure."""
    return [(i, t) for i, t in enumerate(ids) if t in stack.protected]


def ids_or_fail(result):
    assert (
        result["status"] == 200 and result["ids"] is not None
    ), f"HTTP {result['status']}: {result['text'][:300]}"
    return result["ids"]
