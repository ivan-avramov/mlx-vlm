"""Shared harness of the STL checker tests (spec v0.3.1, acceptance criterion 1).

Everything here drives PUBLIC served-path entry points with V's real tokenizer,
chat template and processor (``Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed`` from the
Hugging Face cache; a missing model FAILS naming it, never skips):

* the HTTP endpoints (chat completions on its three routes, Anthropic messages,
  Responses, and the two prompt-token counting endpoints) through a FastAPI
  ``TestClient``.  The generation seam (``server.generate`` / ``server.stream_generate`` /
  ``runtime.response_generator.generate``) is replaced by a recorder that takes
  the prompt object the endpoint hands over and turns it into ids with the SAME
  functions the served stack uses (``dispatch._prepare_generation_inputs`` for the
  legacy route, ``ResponseGenerator._cpu_preprocess`` for the batched / serial routes;
  both end in ``utils.prepare_inputs``).  This is the narrowest public path to "the
  final logical input ids": the spec leaves the provenance channel free, so the
  harness never looks inside the prompt object; it only forwards it.
* an independent ORACLE (``expected_ids``) that never calls the code under test:
  it rebuilds the expected ids from the rendered string and an ordinary encoder made
  from the pinned ``tokenizer.json`` with its ``added_tokens`` list emptied.

No test here mutates the shared tokenizer.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import pytest

# Track B: the two audited models (each pinned to the revision the brief names; a missing
# snapshot FAILS naming the model) and one control, V (profile delivered in delivery 1).
MODELS = {
    "qwen36": (
        "Qwen3.6-27B-Opus-Distill-OptiQ-4bit",
        "caslca/Qwen3.6-27B-Opus-Distill-OptiQ-4bit",
        "6eca8612419d07181ca1474542f1a497f5dcbfac",
    ),
    "ornith": (  # allow-shorthand
        "Ornith-1.0-35B-mlx-uniform-4bit",
        "caslca/Ornith-1.0-35B-mlx-uniform-4bit",
        "f3edbf91b27130f95a0cfba6134fdfe2966a3a80",
    ),
    "v": (
        "Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed",
        "caslca/Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed",
        "1dd70b36b8a800568576ad12fdeef3c7d3c2dc61",
    ),
}
TARGETS = ["qwen36", "ornith"]  # the models of this track; allow-shorthand
HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures"
MATERIAL = (
    HERE / "fixtures" / "material"
)  # the brief's material (templates, added tokens), vendored at integration


class HarnessError(Exception):
    """The harness (not the code under test) could not build the case."""


class PreprocessError(AssertionError):
    """The served preprocessing (prepare_inputs / the processor) raised on the request —
    for a quoting request that is the defect itself (the real server answers HTTP 500).
    """


class Captured(Exception):
    """Raised by recorders that need to stop the endpoint after the seam."""


# --------------------------------------------------------------------------- model


@dataclass
class V:
    path: Path
    revision: str
    config: dict
    processor: Any
    tokenizer: Any
    ordinary: Any  # tokenizers.Tokenizer built WITHOUT any added token
    added: List[str]
    added_ids: Dict[str, int]
    added_re: "re.Pattern[str]"
    key: str = ""
    name: str = ""
    repo: str = ""

    @property
    def protected_ids(self) -> set:
        return set(self.added_ids.values())

    def ordinary_ids(self, text: str) -> List[int]:
        if not text:
            return []
        return list(self.ordinary.encode(text, add_special_tokens=False).ids)

    @property
    def config_ns(self):
        return NS(**self.config)

    @property
    def model_stub(self):
        cfg = NS(
            model_type=self.config["model_type"],
            image_token_index=None,
            image_token_id=self.config.get("image_token_id"),
            video_token_id=self.config.get("video_token_id"),
            vision_start_token_id=self.config.get("vision_start_token_id"),
            eos_token_id=self.config.get("eos_token_id"),
        )
        return NS(config=cfg, language_model=NS())


_LOADED: Dict[str, V] = {}


def load(key: str) -> V:
    """The real tokenizer / template / processor of ``MODELS[key]`` at its pinned revision."""
    if key in _LOADED:
        return _LOADED[key]
    MODEL_NAME, MODEL_REPO, REVISION = MODELS[key]
    try:
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                MODEL_REPO,
                revision=REVISION,
                local_files_only=True,
                allow_patterns=["*.json", "*.jinja"],
            )
        )
        if path.name != REVISION:
            raise FileNotFoundError(f"resolved {path.name}, wanted {REVISION}")
        if (
            not (path / "tokenizer.json").exists()
            or not (path / "chat_template.jinja").exists()
        ):
            raise FileNotFoundError("tokenizer.json / chat_template.jinja")
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"model {MODEL_NAME} ({MODEL_REPO} @ {REVISION[:8]}) is not available in the "
            f"Hugging Face cache ({type(exc).__name__}: {exc}); these tests need its real "
            "tokenizer, chat template and processor and never skip",
            pytrace=False,
        )
    from tokenizers import Tokenizer

    from mlx_vlm.utils import get_model_and_args, load_config, load_processor

    config = load_config(path)
    get_model_and_args(config=config, model_path=path)  # registers the processor patch
    processor = load_processor(path, True, eos_token_ids=config.get("eos_token_id"))
    raw = json.loads((path / "tokenizer.json").read_text())
    added = [a["content"] for a in raw["added_tokens"]]
    added_ids = {a["content"]: a["id"] for a in raw["added_tokens"]}
    raw_plain = dict(raw)
    raw_plain["added_tokens"] = []
    ordinary = Tokenizer.from_str(json.dumps(raw_plain))
    added_re = re.compile(
        "|".join(re.escape(t) for t in sorted(added, key=len, reverse=True))
    )
    _LOADED[key] = V(
        path=path,
        revision=path.name,
        config=config,
        processor=processor,
        tokenizer=processor.tokenizer,
        ordinary=ordinary,
        added=added,
        added_ids=added_ids,
        added_re=added_re,
        key=key,
        name=MODEL_NAME,
        repo=MODEL_REPO,
    )
    return _LOADED[key]


def load_other(repo: str) -> "V":
    """Another registry model's real tokenizer / processor (no oracle fields needed)."""
    try:
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                repo,
                local_files_only=True,
                allow_patterns=["*.json", "*.jinja", "*.txt"],
            )
        )
        if not (path / "tokenizer.json").exists():
            raise FileNotFoundError("tokenizer.json")
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"model {repo} is not available in the Hugging Face cache "
            f"({type(exc).__name__}: {exc}); this test needs its real tokenizer and template",
            pytrace=False,
        )
    from mlx_vlm.utils import get_model_and_args, load_config, load_processor

    config = load_config(path)
    get_model_and_args(config=config, model_path=path)
    processor = load_processor(path, True, eos_token_ids=config.get("eos_token_id"))
    return V(
        path=path,
        revision=path.name,
        config=config,
        processor=processor,
        tokenizer=getattr(processor, "tokenizer", processor),
        ordinary=None,
        added=[],
        added_ids={},
        added_re=re.compile("$^"),
    )


def plain(x) -> str:
    """The unannotated string of a (possibly provenance-carrying) str."""
    return str.__str__(x) if isinstance(x, str) else str(x)


# ----------------------------------------------------------------- media fixtures


def png_data_url(seed: int, size: Tuple[int, int] = (64, 64)) -> str:
    from PIL import Image

    rng = np.random.RandomState(seed)
    arr = (rng.rand(size[1], size[0], 3) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_video(path: Path, seed: int, frames: int = 8, size=(64, 64)) -> str:
    import cv2

    rng = np.random.RandomState(seed)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (size[0], size[1])
    )
    for _ in range(frames):
        writer.write((rng.rand(size[1], size[0], 3) * 255).astype("uint8"))
    writer.release()
    return str(path)


# ------------------------------------------------------------------ served harness


@dataclass
class Served:
    endpoint: str
    route: str
    status: int
    response: Any
    prompt_obj: Any = None
    prompt: str = ""
    images: Any = None
    videos: Any = None
    ids: List[int] = field(default_factory=list)
    inputs: Dict[str, Any] = field(default_factory=dict)
    usage: Optional[int] = None


def _ids_of(inputs) -> List[int]:
    arr = inputs["input_ids"]
    rows = arr.tolist() if hasattr(arr, "tolist") else list(arr)
    return list(rows[0]) if rows and isinstance(rows[0], (list, tuple)) else list(rows)


class _FakeRG:
    """A ``runtime.response_generator`` stand-in: the real ``_cpu_preprocess``."""

    def __init__(self, v: V, serial: bool, sink: dict):
        from mlx_vlm.server import ResponseGenerator

        self._v = v
        self.processor = v.processor
        self.model = v.model_stub
        self.tokenizer = v.tokenizer
        self._sink = sink
        self._serial = serial
        self._cpu_preprocess = ResponseGenerator._cpu_preprocess.__get__(self)
        self.apc_manager = None

    def serial_prefix_policy(self):
        return self._serial

    def validate_context_budget(self, *a, **kw):
        return None

    def stop_and_join(self):
        return None

    def generate(self, prompt=None, images=None, audio=None, args=None, **kw):
        from mlx_vlm.generate import GenerationResult

        pre = args.preprocessing_kwargs() if args is not None else {}
        videos = kw.get("videos")
        try:
            inputs = self._cpu_preprocess(prompt, images, audio, videos, **pre)
        except Exception as exc:  # noqa: BLE001
            self._sink["error"] = f"{type(exc).__name__}: {exc}"
            raise
        self._sink.update(
            prompt_obj=prompt, images=images, videos=videos, inputs=inputs, kw=kw
        )
        n = len(_ids_of(inputs))
        ctx = NS(prompt_tokens=n, backend="batched" if not self._serial else "serial")
        item = GenerationResult(
            text="ok",
            token=1,
            logprobs=None,
            prompt_tokens=n,
            generation_tokens=1,
            total_tokens=n + 1,
            prompt_tps=1.0,
            generation_tps=1.0,
            peak_memory=0.1,
            finish_reason="stop",
        )
        return ctx, iter([item])


@contextlib.contextmanager
def served(v: V, route: str = "legacy"):
    """Patch the generation seam; yields the sink the recorders fill."""
    import mlx_vlm.server as server
    from mlx_vlm.generate import GenerationResult
    from mlx_vlm.generate.dispatch import _prepare_generation_inputs

    sink: dict = {}

    def _result(n):
        return GenerationResult(
            text="ok",
            token=1,
            logprobs=None,
            prompt_tokens=n,
            generation_tokens=1,
            total_tokens=n + 1,
            prompt_tps=1.0,
            generation_tps=1.0,
            peak_memory=0.1,
            finish_reason="stop",
        )

    def _legacy(prompt=None, image=None, audio=None, video=None, **kw):
        kw = dict(kw)
        pre = {
            k: kw[k]
            for k in ("min_pixels", "max_pixels", "resize_shape")
            if k in kw and kw[k] is not None
        }
        try:
            ids_in = _prepare_generation_inputs(
                v.model_stub, v.processor, prompt, image, audio, video, dict(pre)
            )
        except Exception as exc:  # noqa: BLE001
            sink["error"] = f"{type(exc).__name__}: {exc}"
            raise
        inputs = {"input_ids": ids_in[0], "pixel_values": ids_in[1], **ids_in[3]}
        sink.update(
            prompt_obj=prompt,
            images=image,
            videos=video,
            inputs=inputs,
            kw=kw,
        )
        return inputs

    def generate(
        model=None,
        processor=None,
        prompt=None,
        image=None,
        audio=None,
        video=None,
        **kw,
    ):
        inputs = _legacy(prompt, image, audio, video, **kw)
        return _result(len(_ids_of(inputs)))

    def stream_generate(
        model=None,
        processor=None,
        prompt=None,
        image=None,
        audio=None,
        video=None,
        **kw,
    ):
        inputs = _legacy(prompt, image, audio, video, **kw)
        n = len(_ids_of(inputs))
        yield server.StreamingToken(
            text="ok", token=1, logprobs=0.0, finish_reason="stop"
        )

    rg = None if route == "legacy" else _FakeRG(v, route == "serial", sink)
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                server,
                "get_cached_model",
                return_value=(v.model_stub, v.processor, v.config_ns),
            )
        )
        stack.enter_context(patch.object(server, "generate", generate))
        stack.enter_context(patch.object(server, "stream_generate", stream_generate))
        stack.enter_context(patch.object(server.runtime, "response_generator", rg))
        yield sink


def _client():
    from fastapi.testclient import TestClient

    import mlx_vlm.server as server

    return TestClient(server.app)


ENDPOINTS = {
    "chat": "/v1/chat/completions",
    "anthropic": "/v1/messages",
    "responses": "/v1/responses",
    "anthropic_count": "/v1/messages/count_tokens",
    "responses_count": "/v1/responses/input_tokens",
}


def serve(v: V, endpoint: str, body: dict, route: str = "legacy") -> Served:
    """POST ``body`` to ``endpoint`` and return what reached the generation seam."""
    body = dict(body)
    body.setdefault("model", "demo")
    if endpoint in ("chat", "anthropic", "responses"):
        body.setdefault("stream", False)
    if endpoint == "anthropic":
        body.setdefault("max_tokens", 16)
    with served(v, route) as sink:
        with _client() as client:
            resp = client.post(ENDPOINTS[endpoint], json=body)
    out = Served(endpoint=endpoint, route=route, status=resp.status_code, response=resp)
    if endpoint.endswith("_count"):
        if resp.status_code != 200:
            raise HarnessError(f"{endpoint} HTTP {resp.status_code}: {resp.text[:300]}")
        out.usage = resp.json().get("input_tokens")
        return out
    if "error" in sink:
        raise PreprocessError(
            f"{endpoint}/{route}: preprocessing of the request failed "
            f"(HTTP {resp.status_code}): {sink['error'][:300]}"
        )
    if "inputs" not in sink:
        raise HarnessError(
            f"{endpoint}/{route}: the request never reached the generation seam: "
            f"HTTP {resp.status_code} {resp.text[:400]}"
        )
    out.prompt_obj = sink["prompt_obj"]
    out.prompt = plain(sink["prompt_obj"])
    out.images = sink.get("images")
    out.videos = sink.get("videos")
    out.inputs = sink["inputs"]
    out.ids = _ids_of(sink["inputs"])
    if resp.status_code == 200:
        try:
            u = resp.json().get("usage") or {}
            out.usage = u.get("prompt_tokens", u.get("input_tokens"))
        except Exception:  # noqa: BLE001
            pass
    return out


def render_only(v: V, endpoint: str, body: dict) -> str:
    """The rendered prompt string an endpoint hands over (no ids)."""
    return serve(v, endpoint, body).prompt


# ----------------------------------------------------------------------- the oracle


def apply_subs(benign: str, subs: Sequence[Tuple[str, str]]) -> str:
    out = benign
    for sentinel, payload in subs:
        out = out.replace(sentinel, payload)
    return out


def expected_ids(
    v: V,
    real: str,
    benign: str,
    subs: Sequence[Tuple[str, str]],
    benign_ids: Sequence[int],
) -> List[int]:
    """The ids the spec requires for ``real``.

    ``benign`` / ``benign_ids`` are the SAME request with every payload replaced by a unique,
    special-free sentinel ("the benign twin"): every protected id in it is the template's own or
    a real media placeholder the processor expanded (trusted).  The expected ids keep every
    protected id where the twin has it and re-encode each maximal ordinary run between them
    with the ordinary encoder after substituting the payload for the sentinel.  Working on the
    twin's final ids keeps the oracle independent of how the processor expands media (video
    expansion inserts timestamp text and per-frame-group markers).

    Self-checks (HarnessError): the real render must be the twin render with the payload put
    back, and every ordinary run of the twin must round-trip through the ordinary encoder.
    """
    rebuilt = apply_subs(benign, subs)
    if rebuilt != real:
        raise HarnessError(
            "oracle precondition: the real render is not the benign render with the "
            "payload substituted back (the payload was altered or moved before / during "
            "rendering)"
        )
    prot = v.protected_ids
    out: List[int] = []
    run: List[int] = []

    def flush():
        nonlocal run
        if run:
            text = v.ordinary.decode(run, skip_special_tokens=False)
            if v.ordinary_ids(text) != run:
                raise HarnessError(
                    "oracle: an ordinary run of the twin does not round-trip"
                )
            out.extend(v.ordinary_ids(apply_subs(text, subs)))
            run = []

    for t in benign_ids:
        if t in prot:
            flush()
            out.append(int(t))
        else:
            run.append(int(t))
    flush()
    return out


def served_and_oracle(
    v: V,
    endpoint: str,
    real_body: dict,
    benign_body: dict,
    subs: Sequence[Tuple[str, str]],
    route: str = "legacy",
):
    """Serve the quoting request and its special-free twin; return (real, twin, expected ids)."""
    real = serve(v, endpoint, real_body, route)
    try:
        twin = serve(v, endpoint, benign_body, route)
    except PreprocessError as exc:
        raise HarnessError(f"the special-free twin failed to preprocess: {exc}")
    clean = v.tokenizer.encode(twin.prompt, add_special_tokens=False)
    if not twin.images and not twin.videos:
        assert twin.ids == clean, "the special-free twin no longer tokenizes as today"
    want = expected_ids(v, real.prompt, twin.prompt, subs, twin.ids)
    return real, twin, want


def protected_skeleton(v: V, ids: Sequence[int]) -> List[int]:
    p = v.protected_ids
    return [t for t in ids if t in p]


def first_diff(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def describe_leak(v: V, got: Sequence[int], want: Sequence[int]) -> str:
    inv = {i: t for t, i in v.added_ids.items()}
    g, w = protected_skeleton(v, got), protected_skeleton(v, want)
    gn = [inv[t] for t in g]
    wn = [inv[t] for t in w]
    i = first_diff(got, want)
    return (
        f"first differing id at {i} (got {list(got[i:i+6])} want {list(want[i:i+6])}); "
        f"protected ids got {len(g)} want {len(w)}; extra={_multiset_diff(gn, wn)}"
    )


def _multiset_diff(a, b):
    from collections import Counter

    d = Counter(a) - Counter(b)
    return dict(d)


# ----------------------------------------------------------------- frozen "today"


def sha(arr) -> str:
    a = np.array(arr)
    return hashlib.sha256(a.astype("float32").tobytes()).hexdigest()[:16]


def features_of(inputs: dict) -> dict:
    out = {}
    for key in ("image_grid_thw", "video_grid_thw"):
        val = inputs.get(key)
        if val is not None:
            out[key] = np.array(val).tolist()
    for key in ("pixel_values", "pixel_values_videos"):
        val = inputs.get(key)
        if val is not None:
            arr = np.array(val)
            out[key] = {"shape": list(arr.shape), "sha": sha(arr)}
    return out


# ------------------------------------------------- the second, independent oracle (spans)


def find_unique(rendered: str, fragment: str) -> Tuple[int, int]:
    i = rendered.find(fragment)
    if i < 0 or rendered.find(fragment, i + 1) >= 0:
        raise HarnessError(
            f"payload fragment {fragment!r} must occur exactly once in the render "
            f"(found at {i})"
        )
    return i, i + len(fragment)


def mask_oracle(v: V, rendered: str, payloads: Sequence[str]) -> List[int]:
    """Expected ids from the render alone: every added-token match that consumes ANY byte of a
    payload fragment (spec scope 2, "the test that splits the paths") is untrusted; trusted
    matches become their ids; every maximal run between trusted matches is encoded by the
    ordinary encoder (``tokenizer.json`` without its added tokens).  Independent of the benign
    twin oracle (``expected_ids``), so it also covers payload that the TEMPLATE restructures or
    whose branch decision depends on payload bytes.  Text-only renders (no real media).
    """
    spans = [find_unique(rendered, p) for p in payloads]
    out: List[int] = []
    run_start = 0
    pos = 0
    n = len(rendered)

    def flush(a: int, b: int) -> None:
        if b > a:
            out.extend(v.ordinary_ids(rendered[a:b]))

    while pos < n:
        m = v.added_re.match(rendered, pos)
        if m is None:
            pos += 1
            continue
        s, e = m.span()
        if any(s < pe and e > ps for ps, pe in spans):
            pos += 1  # untrusted: keep scanning from the next byte
            continue
        flush(run_start, s)
        out.append(v.added_ids[m.group(0)])
        run_start = pos = e
    flush(run_start, n)
    return out
