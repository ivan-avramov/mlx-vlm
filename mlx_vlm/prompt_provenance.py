"""Fork (C461): quoted special tokens stay text on the served prompt path.

The served stack renders a chat request through the model's chat template into
one string and tokenizes that string whole, so a special-token spelling that
merely appears inside a message (a file the agent read, a template quoted in a
question) became the real control token. This module keeps the provenance of
every rendered character -- client payload versus the template's own output
versus the processor's real media placeholders -- and encodes with it.

* :func:`annotate_render` is called by ``prompt_utils.get_chat_template`` after
  the real render. For an audited profile (template, tokenizer and processor
  revisions; :data:`PROFILES`) a per-template adapter re-derives the render as
  provenance segments; their concatenation must equal the real render (else the
  request stays on today's path and a warning names the model). The result is a
  :class:`RenderedPrompt`: a ``str`` equal to today's render that carries the
  payload spans through concatenation, slicing and stripping.
* **The split test** runs the tokenizer's added-token matcher (leftmost-longest,
  like ``tokenizers``' ``AddedVocabulary``) and the processor's media spellings
  over the full effective text. A match that consumes any payload byte is
  untrusted. No untrusted match: the CLEAN path, today's tokenization unchanged
  by construction (the caller simply runs its existing code).
* **Affected path:** only matches made entirely of non-payload bytes become
  control ids; every maximal run between them is encoded by an ordinary encoder
  of the pinned tokenizer -- a private ``tokenizers.Tokenizer`` rebuilt from the
  backend JSON with every added token removed (special or not), so it can never
  return a protected id and no shared tokenizer is mutated per request.
* Media: the processor's string expansion runs on the text with every payload
  span replaced by a sentinel, so quoted ``<|image_pad|>`` / ``<|video_pad|>`` /
  ``<|placeholder|>`` never reach it; the processor's final tokenizer call is
  intercepted on a per-request shallow copy of the processor, the sentinels are
  restored and the expanded text is encoded as above. Features are untouched.
* :func:`encode_prompt_ids` is the one encoder for counting, retention and
  anchors; :func:`trusted_view` masks payload characters (same length) for the
  consumers that scan the rendered string for markers.
* :func:`recertify_request` returns today's ids and the new ids for a request
  body and a model directory without loading weights (spec criterion 2).
"""

from __future__ import annotations

import bisect
import copy
import hashlib
import importlib
import json
import logging
import re
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

PAYLOAD = "payload"
TEMPLATE = "template"
MEDIA = "media"

# Same-length mask for payload characters in :func:`trusted_view`; no tokenizer
# spelling or thinking/user-turn marker contains it.
MASK_CHAR = "\ue000"


# ---------------------------------------------------------------------------
# The provenance-carrying render
# ---------------------------------------------------------------------------


def _clip_spans(
    spans: Iterable[Tuple[int, int]], length: int
) -> Tuple[Tuple[int, int], ...]:
    out: List[Tuple[int, int]] = []
    for start, end in sorted((int(s), int(e)) for s, e in spans):
        start, end = max(0, start), min(length, end)
        if end <= start:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return tuple(out)


class RenderedPrompt(str):
    """A rendered prompt (``==`` today's render) with its payload spans.

    ``payload_spans`` are half-open character ranges of client payload;
    ``media_spans`` are the template's real media placeholders (informational).
    Slicing, ``+`` and the strip family keep the spans; a plain ``str`` joined
    on is server- or template-authored text. Any other ``str`` operation yields
    a plain ``str``, which takes today's path.
    """

    def __new__(
        cls,
        text: str,
        payload_spans: Iterable[Tuple[int, int]] = (),
        profile: Optional[str] = None,
        model: Optional[str] = None,
        media_spans: Iterable[Tuple[int, int]] = (),
    ):
        obj = super().__new__(cls, text)
        obj.payload_spans = _clip_spans(payload_spans, len(text))
        obj.media_spans = _clip_spans(media_spans, len(text))
        obj.profile = profile
        obj.model = model
        return obj

    def __reduce__(self):
        return (
            RenderedPrompt,
            (
                str(self),
                self.payload_spans,
                self.profile,
                self.model,
                self.media_spans,
            ),
        )

    def __str__(self):
        return str.__str__(self)

    def _derive(self, text, payload, media=()):
        return RenderedPrompt(text, payload, self.profile, self.model, media)

    def __getitem__(self, key):
        if not isinstance(key, slice):
            return str.__getitem__(self, key)
        start, stop, step = key.indices(len(self))
        text = str.__getitem__(self, key)
        if step != 1:
            return text

        def cut(spans):
            return [
                (max(s, start) - start, min(e, stop) - start)
                for s, e in spans
                if s < stop and e > start
            ]

        return self._derive(text, cut(self.payload_spans), cut(self.media_spans))

    def __add__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        text = str.__add__(str(self), str(other))
        payload, media = list(self.payload_spans), list(self.media_spans)
        if isinstance(other, RenderedPrompt):
            n = len(self)
            payload += [(s + n, e + n) for s, e in other.payload_spans]
            media += [(s + n, e + n) for s, e in other.media_spans]
        return self._derive(text, payload, media)

    def __radd__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        n = len(other)
        text = str.__add__(str(other), str(self))
        payload = [(s + n, e + n) for s, e in self.payload_spans]
        media = [(s + n, e + n) for s, e in self.media_spans]
        if isinstance(other, RenderedPrompt):
            payload = list(other.payload_spans) + payload
            media = list(other.media_spans) + media
        return self._derive(text, payload, media)

    def rstrip(self, chars=None):
        return self[: len(str.rstrip(self, chars))]

    def lstrip(self, chars=None):
        return self[len(self) - len(str.lstrip(self, chars)) :]

    def strip(self, chars=None):
        return self.lstrip(chars).rstrip(chars)


def has_provenance(prompt: Any) -> bool:
    return isinstance(prompt, RenderedPrompt)


def payload_spans(prompt: Any) -> Optional[Tuple[Tuple[int, int], ...]]:
    return prompt.payload_spans if isinstance(prompt, RenderedPrompt) else None


def trusted_view(prompt: Any) -> Any:
    """``prompt`` with every payload character replaced by :data:`MASK_CHAR`.

    Same length, so positions found in the view index the prompt. A prompt
    without provenance (or a non-string) is returned unchanged -- today's scan.
    """
    if not isinstance(prompt, RenderedPrompt) or not prompt.payload_spans:
        return str(prompt) if isinstance(prompt, RenderedPrompt) else prompt
    text = str(prompt)
    parts, pos = [], 0
    for s, e in prompt.payload_spans:
        parts.append(text[pos:s])
        parts.append(MASK_CHAR * (e - s))
        pos = e
    parts.append(text[pos:])
    return "".join(parts)


# ---------------------------------------------------------------------------
# Profiles: keyed on file contents (fix round 2, Sol 1)
# ---------------------------------------------------------------------------
#
# A profile is keyed on what the audit read, not on objects whose serialised
# form varies with the transformers version (5.15 and 5.24 load V's tokenizer
# with different pre-tokenizer / decoder JSON, so a hash of the loaded backend
# missed V on the serving stack):
#
# * template:  sha256 of the chat-template text the request renders with;
# * tokenizer: sha256 over tokenizer.json, tokenizer_config.json,
#   special_tokens_map.json and added_tokens.json (absent files count as
#   absent), PLUS a check of the LOADED state the split test relies on: the
#   loaded added vocabulary equals tokenizer.json's (ids, contents, flags), no
#   added token is normalized / lstrip / rstrip / single_word, and
#   ``split_special_tokens`` is off;
# * processor: sha256 over preprocessor_config.json,
#   video_preprocessor_config.json and processor_config.json plus the processor
#   class's identity (module and qualified name of the processor and of its
#   image / video processors). ``None`` for a bare tokenizer (no media
#   expansion exists).
#
# The ordinary and private encoders are built from the loaded backend, so the
# ids stay those of the environment that serves.


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_KEYS: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()
_KEY_LOCK = threading.Lock()


def _weak_cached(obj, compute):
    try:
        cached = _KEYS.get(obj)
    except TypeError:
        return compute()
    if cached is not None:
        return cached
    value = compute()
    with _KEY_LOCK:
        try:
            _KEYS[obj] = value
        except TypeError:
            pass
    return value


def _backend_json(tokenizer) -> Optional[dict]:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        return None
    data = json.loads(backend.to_str())
    # Per-call state HF sets on the shared backend; not part of the revision.
    data.pop("padding", None)
    data.pop("truncation", None)
    return data


TOKENIZER_FILES: Tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)
PROCESSOR_FILES: Tuple[str, ...] = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
)


def _model_dir(obj) -> Optional[Path]:
    """The local model directory a tokenizer / processor was loaded from."""
    for candidate in (
        getattr(obj, "name_or_path", None),
        getattr(getattr(obj, "tokenizer", None), "name_or_path", None),
    ):
        if isinstance(candidate, (str, Path)) and str(candidate):
            path = Path(candidate).expanduser()
            if path.is_dir():
                return path
    return None


def _files_digest(directory: Path, names: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        path = directory / name
        digest.update(name.encode("utf-8") + b"\0")
        if path.is_file():
            digest.update(b"present\0" + hashlib.sha256(path.read_bytes()).digest())
        else:
            digest.update(b"absent\0")
    return digest.hexdigest()


def template_fingerprint(template: str) -> str:
    return _sha256(template)


@dataclass(frozen=True)
class _TokenizerKey:
    files: Optional[str]  # None: no model directory to read
    problem: Optional[str]  # loaded state the split test cannot rely on


_ADDED_FLAGS = ("normalized", "lstrip", "rstrip", "single_word")


def _added_token_records(entries) -> set:
    return {
        (
            int(t["id"]),
            t["content"],
            bool(t.get("special")),
            *(bool(t.get(flag)) for flag in _ADDED_FLAGS),
        )
        for t in entries or []
    }


def _tokenizer_key(tokenizer) -> _TokenizerKey:
    def compute():
        directory = _model_dir(tokenizer)
        if directory is None:
            return _TokenizerKey(None, "no local model directory")
        files = _files_digest(directory, TOKENIZER_FILES)
        problem = None
        data = _backend_json(tokenizer)
        if data is None:
            problem = "tokenizer has no backend JSON"
        else:
            loaded = _added_token_records(data.get("added_tokens"))
            try:
                on_disk = json.loads(
                    (directory / "tokenizer.json").read_text(encoding="utf-8")
                )
                written = _added_token_records(on_disk.get("added_tokens"))
            except (OSError, ValueError):
                written = None
            hf = {
                int(i): getattr(t, "content", t)
                for i, t in (
                    getattr(tokenizer, "added_tokens_decoder", None) or {}
                ).items()
            }
            if written is not None and loaded != written:
                problem = "loaded added tokens differ from tokenizer.json"
            elif any(any(r[3:]) for r in loaded):
                problem = "an added token is normalized / lstrip / rstrip / single_word"
            elif hf != {r[0]: r[1] for r in loaded}:
                problem = "added_tokens_decoder differs from the backend's added tokens"
            elif bool(getattr(tokenizer, "split_special_tokens", False)):
                problem = "split_special_tokens is set"
        return _TokenizerKey(files, problem)

    return _weak_cached(tokenizer, compute)


def tokenizer_fingerprint(tokenizer) -> Optional[str]:
    """sha256 of the tokenizer's files (see :data:`TOKENIZER_FILES`); ``None``
    without a local model directory."""
    return _tokenizer_key(tokenizer).files


def _class_name(obj) -> Optional[str]:
    if obj is None:
        return None
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def processor_fingerprint(processor) -> Optional[str]:
    """sha256 over the processor config files and the class identity of the
    processor and its image / video processors. ``None`` for a bare tokenizer
    (no media expansion exists)."""
    if processor is None or not hasattr(processor, "tokenizer"):
        return None

    def compute():
        directory = _model_dir(processor)
        blob = {
            "files": (
                _files_digest(directory, PROCESSOR_FILES)
                if directory
                else "no model directory"
            ),
            "processor": _class_name(processor),
            "image_processor": _class_name(getattr(processor, "image_processor", None)),
            "video_processor": _class_name(getattr(processor, "video_processor", None)),
        }
        return _sha256(json.dumps(blob, sort_keys=True))

    return _weak_cached(processor, compute)


@dataclass(frozen=True)
class EncoderProfile:
    """One audited (template, tokenizer, processor) combination."""

    name: str
    models: Tuple[str, ...]
    template_sha256: str
    tokenizer_sha256: str  # of TOKENIZER_FILES
    processor_sha256: str  # of PROCESSOR_FILES + processor class identity
    # Spellings the processor's string expansion consumes that are NOT added
    # tokens (added-token spellings are caught by the matcher already).
    processor_spellings: Tuple[str, ...]
    adapter: str  # key into _ADAPTERS


# V (C461). Audited against caslca/Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed
# @ 1dd70b36: chat_template.jinja, tokenizer.json, tokenizer_config.json (no
# special_tokens_map.json / added_tokens.json, no processor config files, so the
# fork's Qwen3VLProcessor / Qwen3VLImageProcessor / Qwen3VLVideoProcessor
# defaults). Same key under transformers 5.15.0 (the serving stack) and 5.24.1
# (this fork's venv). `Qwen3.8-27B-mlx-uniform-4bit` (@ 6302ea42) does NOT share
# it: its template (12827f24...), tokenizer files and processor config files
# all differ. It waits for its own profile; until then: today's encoding, an
# ERROR at load if it is ever listed here, and the warning on quoted spellings.
V_PROFILE = EncoderProfile(
    name="qwen3.8-fable-distill-v",
    models=("Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed",),
    template_sha256="c73e681e5ea7c5396fb5570d7d451c46e0a352b5e73b4814f8ebd4cd447a6e4e",
    tokenizer_sha256="7b6e0b40f81b7f7d7dc291cef40499f5535f042fe21fa34731da710b6dc4adb5",
    processor_sha256="ff47530643c11cd282c43002708e3583d2ef0079e6d850ce15ac6b5cb9cdfff5",
    processor_spellings=("<|placeholder|>",),
    adapter="qwen3.8-v",
)

PROFILES: Tuple[EncoderProfile, ...] = (V_PROFILE,)
_PROFILES_BY_NAME = {p.name: p for p in PROFILES}

# Media spellings a processor class's string expansion consumes besides its
# ``*_token`` attributes; used for the unaudited warning (outside a profile).
_PROCESSOR_EXTRA_SPELLINGS: Dict[str, Tuple[str, ...]] = {
    "Qwen3VLProcessor": ("<|placeholder|>",),
}


def processor_media_spellings(processor) -> Tuple[str, ...]:
    """Every spelling the processor's string expansion consumes."""
    if processor is None or not hasattr(processor, "tokenizer"):
        return ()
    out = []
    for name in ("image_token", "video_token", "audio_token"):
        value = getattr(processor, name, None)
        if isinstance(value, str) and value:
            out.append(value)
    for cls in type(processor).__mro__:
        out.extend(_PROCESSOR_EXTRA_SPELLINGS.get(cls.__name__, ()))
    return tuple(dict.fromkeys(out))


def model_label(tokenizer) -> str:
    """A model name for log lines: ``org/name`` from an HF cache path."""
    path = str(getattr(tokenizer, "name_or_path", "") or "")
    match = re.search(r"models--([^/]+?)--([^/]+)", path)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    return Path(path).name or type(tokenizer).__name__


@dataclass(frozen=True)
class ProfileCheck:
    """``state``: ``audited`` (a profile matches), ``missing`` (the model is
    named by a profile whose key does not match: ``mismatches`` says which
    parts), ``none`` (no profile names the model)."""

    state: str
    profile: Optional[str]
    mismatches: Tuple[str, ...]


def _mismatches(profile, template, tokenizer, processor) -> List[str]:
    out = []
    if not isinstance(template, str):
        out.append("template (none)")
    elif template_fingerprint(template) != profile.template_sha256:
        out.append("template")
    key = _tokenizer_key(tokenizer) if tokenizer is not None else None
    if key is None or key.files is None:
        out.append("tokenizer (no local model directory)")
    elif key.files != profile.tokenizer_sha256:
        out.append("tokenizer files")
    elif key.problem:
        out.append(f"tokenizer ({key.problem})")
    p_hash = processor_fingerprint(processor)
    if p_hash is not None and p_hash != profile.processor_sha256:
        out.append("processor")
    return out


def match_profile(template: Any, tokenizer, processor) -> Optional[EncoderProfile]:
    if not isinstance(template, str) or tokenizer is None:
        return None
    t_hash = template_fingerprint(template)
    for profile in PROFILES:
        if profile.template_sha256 == t_hash and not _mismatches(
            profile, template, tokenizer, processor
        ):
            return profile
    return None


def _profile_names_model(profile, names: Sequence[str]) -> bool:
    return any(n in profile.models for n in names if n)


def check_profile(
    model_names: Sequence[str], template: Any, tokenizer, processor
) -> ProfileCheck:
    """The profile state of a loaded model (see :class:`ProfileCheck`)."""
    matched = match_profile(template, tokenizer, processor)
    if matched is not None:
        return ProfileCheck("audited", matched.name, ())
    for profile in PROFILES:
        if _profile_names_model(profile, model_names):
            return ProfileCheck(
                "missing",
                profile.name,
                tuple(_mismatches(profile, template, tokenizer, processor)),
            )
    return ProfileCheck("none", None, ())


def _template_of(processor, tokenizer) -> Optional[str]:
    for owner in (processor, tokenizer):
        template = getattr(owner, "chat_template", None)
        if isinstance(template, dict):
            template = template.get("default")
        if isinstance(template, str):
            return template
    return None


def check_profile_at_load(model_path: Any, processor) -> Dict[str, Any]:
    """Called once when a text model is loaded. Logs an ERROR naming the model
    and the mismatching parts when an audited profile misses; the returned dict
    is what ``/health`` reports for the model."""
    tokenizer = _tokenizer_of(processor)
    names = {Path(str(model_path)).name}
    label = model_label(tokenizer)
    names.add(label.rsplit("/", 1)[-1])
    try:
        check = check_profile(
            sorted(names), _template_of(processor, tokenizer), tokenizer, processor
        )
    except Exception as exc:  # noqa: BLE001 - never fail a load over the check
        logger.error(
            "prompt provenance: model %s: profile check failed (%s: %s); quoted "
            "special-token spellings are encoded as control tokens",
            model_path,
            type(exc).__name__,
            exc,
        )
        return {"state": "missing", "profile": None, "mismatch": ["check failed"]}
    if check.state == "missing":
        logger.error(
            "prompt provenance: model %s: audited profile %s does not match (%s); "
            "quoted special-token spellings are encoded as control tokens",
            model_path,
            check.profile,
            ", ".join(check.mismatches),
        )
    elif check.state == "audited":
        logger.info(
            "prompt provenance: model %s: audited profile %s", model_path, check.profile
        )
    return {
        "state": check.state,
        "profile": check.profile,
        "mismatch": list(check.mismatches),
    }


def _tokenizer_of(processor):
    return getattr(processor, "tokenizer", processor)


def _profile_for_prompt(prompt, tokenizer) -> Optional[EncoderProfile]:
    """The profile a RenderedPrompt was annotated under, if ``tokenizer`` is
    still the audited one (a prompt handed to another tokenizer: today's path)."""
    if not isinstance(prompt, RenderedPrompt) or prompt.profile is None:
        return None
    profile = _PROFILES_BY_NAME.get(prompt.profile)
    if profile is None:
        return None
    key = _tokenizer_key(tokenizer)
    if key.files != profile.tokenizer_sha256 or key.problem:
        return None
    return profile


# ---------------------------------------------------------------------------
# Added-token matching (the split test)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Vocab:
    spellings: Dict[str, int]  # added-token content -> id
    ordered: Tuple[str, ...]
    protected: frozenset


_VOCABS: "weakref.WeakKeyDictionary[Any, _Vocab]" = weakref.WeakKeyDictionary()


def _added_vocab(tokenizer) -> _Vocab:
    try:
        cached = _VOCABS.get(tokenizer)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}
    spellings = {}
    for token_id, token in decoder.items():
        content = getattr(token, "content", token)
        if isinstance(content, str) and content:
            spellings[content] = int(token_id)
    vocab = _Vocab(
        spellings=spellings,
        ordered=tuple(sorted(spellings, key=lambda s: (-len(s), s))),
        protected=frozenset(spellings.values()),
    )
    try:
        _VOCABS[tokenizer] = vocab
    except TypeError:
        pass
    return vocab


def scan_added_tokens(
    text: str, spellings: Sequence[str]
) -> List[Tuple[int, int, str]]:
    """Leftmost-longest, non-overlapping matches of ``spellings`` in ``text``
    (the semantics of ``tokenizers``' added-vocabulary matcher for entries with
    ``normalized=False`` and no lstrip / rstrip / single_word)."""
    candidates = []
    for spelling in spellings:
        i = text.find(spelling)
        while i != -1:
            candidates.append((i, i + len(spelling), spelling))
            i = text.find(spelling, i + 1)
    candidates.sort(key=lambda c: (c[0], c[0] - c[1]))
    out, pos = [], 0
    for start, end, spelling in candidates:
        if start >= pos:
            out.append((start, end, spelling))
            pos = end
    return out


def _raw_occurrences(text: str, spelling: str) -> List[Tuple[int, int]]:
    out, i = [], text.find(spelling)
    while i != -1:
        out.append((i, i + len(spelling)))
        i = text.find(spelling, i + 1)
    return out


def _overlaps(start: int, end: int, spans: Sequence[Tuple[int, int]]) -> bool:
    if not spans:
        return False
    i = bisect.bisect_right(spans, (start, float("inf"))) - 1
    for j in (i, i + 1):
        if 0 <= j < len(spans):
            s, e = spans[j]
            if s < end and start < e:
                return True
    return False


def _mask(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    if not spans:
        return text
    parts, pos = [], 0
    for s, e in spans:
        parts.append(text[pos:s])
        parts.append(MASK_CHAR * (e - s))
        pos = e
    parts.append(text[pos:])
    return "".join(parts)


def untrusted_matches(
    text: str,
    spans: Sequence[Tuple[int, int]],
    vocab: _Vocab,
    processor_spellings: Sequence[str] = (),
) -> List[Tuple[int, int, str]]:
    """Every match the added-token matcher or the processor's media expansion
    would make over the full effective text that consumes a payload byte."""
    if not spans:
        return []
    found = [
        m
        for m in scan_added_tokens(text, vocab.ordered)
        if _overlaps(m[0], m[1], spans)
    ]
    for spelling in processor_spellings:
        for start, end in _raw_occurrences(text, spelling):
            if _overlaps(start, end, spans):
                found.append((start, end, spelling))
    return sorted(set(found))


def is_affected(
    prompt: Any, tokenizer, profile: Optional[EncoderProfile] = None
) -> bool:
    if not isinstance(prompt, RenderedPrompt) or not prompt.payload_spans:
        return False
    profile = profile or _profile_for_prompt(prompt, tokenizer)
    if profile is None:
        return False
    return bool(
        untrusted_matches(
            str(prompt),
            prompt.payload_spans,
            _added_vocab(tokenizer),
            profile.processor_spellings,
        )
    )


# ---------------------------------------------------------------------------
# The private encoders
# ---------------------------------------------------------------------------


class OrdinaryEncoder:
    """The pinned tokenizer's normalizer / pre-tokenizer / model with EVERY added
    token removed: a private ``tokenizers.Tokenizer`` (built once per tokenizer,
    never mutated), so ordinary text can never become a control id."""

    def __init__(self, tokenizer):
        import tokenizers

        data = _backend_json(tokenizer)
        if data is None:
            raise ValueError("tokenizer has no backend JSON")
        vocab = _added_vocab(tokenizer)
        removed = {int(t["id"]) for t in data.get("added_tokens", [])} | set(
            vocab.protected
        )
        data["added_tokens"] = []
        data["padding"] = None
        data["truncation"] = None
        model_vocab = data.get("model", {}).get("vocab")
        if isinstance(model_vocab, dict):
            data["model"]["vocab"] = {
                k: v for k, v in model_vocab.items() if int(v) not in removed
            }
        self._tok = tokenizers.Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        self.protected = frozenset(removed)
        self._lock = threading.Lock()

    def encoding(self, text: str):
        with self._lock:
            enc = self._tok.encode(text, add_special_tokens=False)
        if self.protected.intersection(enc.ids):
            raise ValueError("ordinary encoder returned a protected id")
        return enc

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        return list(self.encoding(text).ids)


class PrivateEncoders:
    """Everything the affected path encodes with, built once per shared
    tokenizer from its backend JSON (padding and truncation off) and never
    handed to anyone: the ordinary encoder, and a ``full`` copy (added tokens
    and post-processor kept) for the clean rows of an affected batch, for the
    template's own control tokens and for ``add_special_tokens``. The shared
    tokenizer's state (padding, truncation, post-processor) is never read back
    or changed on this path (fix round 2, Sol 7)."""

    def __init__(self, tokenizer):
        import tokenizers

        data = _backend_json(tokenizer)
        if data is None:
            raise ValueError("tokenizer has no backend JSON")
        data["padding"] = None
        data["truncation"] = None
        self.full = tokenizers.Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        self.ordinary = OrdinaryEncoder(tokenizer)
        self.vocab = _added_vocab(tokenizer)
        self._lock = threading.Lock()
        post = self.full.post_processor
        self.num_special = int(post.num_special_tokens_to_add(False)) if post else 0
        self._control: Dict[str, Any] = {}
        for spelling, token_id in self.vocab.spellings.items():
            enc = self.full.encode(spelling, add_special_tokens=False)
            if list(enc.ids) != [token_id]:
                raise ValueError(f"added token {spelling!r} does not encode alone")
            self._control[spelling] = enc

    def _finish(self, encoding, add_special_tokens, length_kwargs, side) -> List[int]:
        """Truncation (the tokenizer's: room is kept for the special tokens it
        adds) and post-processing, as one HF call with these kwargs does."""
        import tokenizers

        max_length = (length_kwargs or {}).get("max_length")
        truncation = (length_kwargs or {}).get("truncation")
        if truncation not in (None, False, "do_not_truncate") and max_length:
            budget = int(max_length) - (self.num_special if add_special_tokens else 0)
            if len(encoding.ids) > max(budget, 0):
                encoding = tokenizers.Encoding.merge([encoding], growing_offsets=True)
                encoding.truncate(
                    max(budget, 0), 0, "left" if side == "left" else "right"
                )
        with self._lock:
            final = self.full.post_process(encoding, None, bool(add_special_tokens))
        return list(final.ids)

    def today_ids(self, text, *, add_special_tokens, length_kwargs, side) -> List[int]:
        """What the shared tokenizer's ``__call__`` returns for one clean row."""
        with self._lock:
            enc = self.full.encode(str(text), add_special_tokens=False)
        return self._finish(enc, add_special_tokens, length_kwargs, side)

    def provenance_encoding(self, text: str, spans: Sequence[Tuple[int, int]]):
        """Matches made only of non-payload bytes are control tokens; every
        maximal run between them goes through the ordinary encoder whole."""
        import tokenizers

        trusted = scan_added_tokens(_mask(text, spans), self.vocab.ordered)
        parts, pos = [], 0
        for start, end, spelling in trusted:
            if start > pos:
                parts.append(self.ordinary.encoding(text[pos:start]))
            parts.append(self._control[spelling])
            pos = end
        if pos < len(text):
            parts.append(self.ordinary.encoding(text[pos:]))
        if not parts:
            with self._lock:
                return self.full.encode("", add_special_tokens=False)
        return tokenizers.Encoding.merge(parts, growing_offsets=True)

    def provenance_ids(
        self, text, spans, *, add_special_tokens=False, length_kwargs=None, side="right"
    ) -> List[int]:
        enc = self.provenance_encoding(str(text), spans)
        return self._finish(enc, add_special_tokens, length_kwargs, side)


_PRIVATE: "weakref.WeakKeyDictionary[Any, PrivateEncoders]" = (
    weakref.WeakKeyDictionary()
)
_PRIVATE_LOCK = threading.Lock()


def private_encoders(tokenizer) -> PrivateEncoders:
    try:
        cached = _PRIVATE.get(tokenizer)
    except TypeError:
        return PrivateEncoders(tokenizer)
    if cached is not None:
        return cached
    with _PRIVATE_LOCK:
        cached = _PRIVATE.get(tokenizer)
        if cached is None:
            cached = PrivateEncoders(tokenizer)
            _PRIVATE[tokenizer] = cached
        return cached


def ordinary_encoder(tokenizer) -> OrdinaryEncoder:
    return private_encoders(tokenizer).ordinary


def encode_with_provenance(
    text: str, spans: Sequence[Tuple[int, int]], tokenizer
) -> List[int]:
    """The affected-path encoding of ``text`` (no special tokens added)."""
    return private_encoders(tokenizer).provenance_ids(text, spans)


# ---------------------------------------------------------------------------
# The shared encoder
# ---------------------------------------------------------------------------


def encode_prompt_ids(tokenizer, prompt) -> List[int]:
    """Token ids for ``prompt`` exactly as the served path encodes the text:
    today's ``encode(add_special_tokens=False)`` for a clean or unannotated
    prompt, the provenance encoding for an affected one. The one encoder for
    retention, anchors and counting."""
    tokenizer = _tokenizer_of(tokenizer)
    profile = _profile_for_prompt(prompt, tokenizer)
    if profile is not None and is_affected(prompt, tokenizer, profile):
        return encode_with_provenance(str(prompt), prompt.payload_spans, tokenizer)
    from .prompt_utils import _encode_retrying_on_borrow_error

    return _encode_retrying_on_borrow_error(tokenizer, prompt)


def _side(tokenizer, kwargs=None, key="truncation_side") -> str:
    value = (kwargs or {}).get(key) or getattr(tokenizer, key, None) or "right"
    return "left" if value == "left" else "right"


def _pad_rows(rows, pad_id, padding, padding_side, max_length=None):
    if (
        not padding
        or padding == "do_not_pad"
        or (len(rows) == 1 and padding != "max_length")
    ):
        return rows, [[1] * len(r) for r in rows]
    width = max(len(r) for r in rows)
    if padding == "max_length" and max_length:
        width = max(width, int(max_length))
    out, masks = [], []
    for r in rows:
        pad = [pad_id] * (width - len(r))
        mask = [1] * len(r)
        if padding_side == "left":
            out.append(pad + list(r))
            masks.append([0] * len(pad) + mask)
        else:
            out.append(list(r) + pad)
            masks.append(mask + [0] * len(pad))
    return out, masks


def _pad_id(tokenizer):
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    return pad_id


def encode_text_inputs(
    tokenizer,
    prompts,
    *,
    add_special_tokens: bool,
    padding,
    padding_side: str,
    length_kwargs: dict,
) -> Optional[Dict[str, List[List[int]]]]:
    """``prepare_inputs``' text branch when any prompt is affected; ``None``
    otherwise (the caller then runs today's tokenizer call untouched). Every row
    of an affected batch is encoded by the private encoders (clean rows with
    today's ids), with the same length handling and ``add_special_tokens`` as
    the tokenizer call; padding is applied once to the finished rows."""
    items = prompts if isinstance(prompts, list) else [prompts]
    plans = []
    for p in items:
        profile = _profile_for_prompt(p, tokenizer)
        plans.append(profile is not None and is_affected(p, tokenizer, profile))
    if not any(plans):
        return None
    enc = private_encoders(tokenizer)
    side = _side(tokenizer, length_kwargs)
    rows = []
    for prompt, affected in zip(items, plans):
        if affected:
            rows.append(
                enc.provenance_ids(
                    str(prompt),
                    prompt.payload_spans,
                    add_special_tokens=add_special_tokens,
                    length_kwargs=length_kwargs,
                    side=side,
                )
            )
        else:
            rows.append(
                enc.today_ids(
                    prompt,
                    add_special_tokens=add_special_tokens,
                    length_kwargs=length_kwargs,
                    side=side,
                )
            )
    rows, masks = _pad_rows(
        rows, _pad_id(tokenizer), padding, padding_side, length_kwargs.get("max_length")
    )
    return {"input_ids": rows, "attention_mask": masks}


# ---------------------------------------------------------------------------
# Media: keep quoted spellings away from the processor's string expansion
# ---------------------------------------------------------------------------

_SENTINEL_LENGTH = 12


def _sentinel(texts: Sequence[str]) -> str:
    """A delimiter for payload placeholders that occurs in no prompt.

    Built from private-use characters (no spelling the processor expands
    contains one) and checked against every prompt, so no input -- not even
    one holding the whole private-use range -- can collide with it."""
    import secrets

    joined = "".join(texts)
    for _ in range(64):
        candidate = "".join(
            chr(0xE000 + secrets.randbelow(0x1900)) for _ in range(_SENTINEL_LENGTH)
        )
        if candidate not in joined:
            return candidate
    raise ValueError("no free sentinel")  # pragma: no cover - ~0 probability


_HONOURED_TOKENIZER_KWARGS = frozenset(
    {
        "add_special_tokens",
        "truncation",
        "max_length",
        "padding",
        "padding_side",
        "return_tensors",
        "return_attention_mask",
    }
)
# Options that change nothing while falsy / unset (anything else: fall back).
_INERT_WHEN_UNSET = frozenset(
    {
        "return_token_type_ids",
        "return_overflowing_tokens",
        "return_special_tokens_mask",
        "return_offsets_mapping",
        "return_length",
        "return_mm_token_type_ids",
        "stride",
        "pad_to_multiple_of",
        "verbose",
    }
)


class LegacyEncoding(Exception):
    """The processor asked the provenance tokenizer for options it cannot
    reproduce; the request is to be encoded as before (see :func:`fell_back`)."""


def fell_back(call_processor) -> bool:
    """Whether ``call_processor`` (from :func:`processor_for_prompts`) hit
    :class:`LegacyEncoding`: its caller then reruns the ORIGINAL processor on
    the ORIGINAL prompts, so a fallback request is today's request exactly."""
    tokenizer = getattr(call_processor, "tokenizer", None)
    return isinstance(tokenizer, _ProvenanceTokenizer) and tokenizer.legacy is not None


class _ProvenanceTokenizer:
    """Stands in for the processor's tokenizer on one request: restores the
    masked payload in the expanded text and encodes every row with the private
    encoders, honouring ``add_special_tokens``, truncation / ``max_length`` and
    padding as the text branch does. Every other attribute is the real
    tokenizer's; the real tokenizer is never called. Any other option raises
    :class:`LegacyEncoding` (and is remembered in ``legacy``)."""

    def __init__(self, tokenizer, restore):
        self._real = tokenizer
        self._restore = restore
        self.legacy = None

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __call__(self, text, **kwargs):
        enc = private_encoders(self._real)
        items = text if isinstance(text, list) else [text]
        unsupported = sorted(
            k
            for k, value in kwargs.items()
            if k not in _HONOURED_TOKENIZER_KWARGS
            and not (k in _INERT_WHEN_UNSET and not value)
        )
        if unsupported or kwargs.get("return_tensors") is not None:
            # Options the private encoders cannot reproduce. The processor has
            # already expanded the MASKED prompt, so encoding the restored text
            # here would be neither encoding (fix round 4, item 7): the caller
            # reruns the original processor on the original prompts instead
            # (:func:`fell_back`), which is exactly today's encoding.
            self.legacy = ", ".join(unsupported) or "return_tensors"
            logger.warning(
                "prompt provenance: model %s: the processor passed %s to its "
                "tokenizer; this media request is encoded as before",
                model_label(self._real),
                self.legacy,
            )
            raise LegacyEncoding(self.legacy)
        add_special = kwargs.get("add_special_tokens", True)
        length_kwargs = {
            k: kwargs[k] for k in ("truncation", "max_length") if k in kwargs
        }
        side = _side(self._real, kwargs)
        rows = []
        for index, item in enumerate(items):
            restored = self._restore(index, item)
            if restored is None:
                rows.append(
                    enc.today_ids(
                        item,
                        add_special_tokens=add_special,
                        length_kwargs=length_kwargs,
                        side=side,
                    )
                )
                continue
            full, spans = restored
            rows.append(
                enc.provenance_ids(
                    full,
                    spans,
                    add_special_tokens=add_special,
                    length_kwargs=length_kwargs,
                    side=side,
                )
            )
        rows, masks = _pad_rows(
            rows,
            _pad_id(self._real),
            kwargs.get("padding", False),
            kwargs.get("padding_side") or getattr(self._real, "padding_side", "right"),
            kwargs.get("max_length"),
        )
        if not isinstance(text, list):
            return {"input_ids": rows[0], "attention_mask": masks[0]}
        return {"input_ids": rows, "attention_mask": masks}


def processor_for_prompts(processor, prompts):
    """``(processor, prompts)`` for ``prepare_inputs``' media branch.

    Unchanged unless a prompt is affected. Otherwise every payload span of an
    affected prompt is replaced by a collision-checked placeholder, so the
    processor's string expansion only ever sees the template's real
    placeholders, and a per-request shallow copy of the processor carries a
    tokenizer that restores the payload and encodes with provenance. The
    shared processor and tokenizer are not touched."""
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return processor, prompts
    items = prompts if isinstance(prompts, list) else [prompts]
    affected = []
    for p in items:
        profile = _profile_for_prompt(p, tokenizer)
        affected.append(profile is not None and is_affected(p, tokenizer, profile))
    if not any(affected):
        return processor, prompts
    if processor_fingerprint(processor) not in {
        _PROFILES_BY_NAME[p.profile].processor_sha256
        for p, a in zip(items, affected)
        if a
    }:
        raise ValueError("affected prompt reached an unaudited processor")
    sentinel = _sentinel([str(p) for p in items])
    pattern = re.compile(re.escape(sentinel) + r"(\d+)" + re.escape(sentinel))
    masked_items, payloads = [], []
    for prompt, is_aff in zip(items, affected):
        if not is_aff:
            masked_items.append(prompt)
            payloads.append(None)
            continue
        text = str(prompt)
        parts, pos, chunks = [], 0, []
        for k, (s, e) in enumerate(prompt.payload_spans):
            parts.append(text[pos:s])
            parts.append(f"{sentinel}{k}{sentinel}")
            chunks.append(text[s:e])
            pos = e
        parts.append(text[pos:])
        masked_items.append("".join(parts))
        payloads.append(chunks)

    def restore(index, expanded):
        chunks = payloads[index] if index < len(payloads) else None
        if chunks is None:
            if isinstance(expanded, str) and sentinel in expanded:
                raise ValueError("placeholder leaked into a clean prompt")
            return None
        out, spans, seen, pos, length = [], [], [], 0, 0
        for m in pattern.finditer(expanded):
            before = expanded[pos : m.start()]
            out.append(before)
            length += len(before)
            k = int(m.group(1))
            out.append(chunks[k])
            spans.append((length, length + len(chunks[k])))
            length += len(chunks[k])
            seen.append(k)
            pos = m.end()
        out.append(expanded[pos:])
        full = "".join(out)
        if seen != list(range(len(chunks))):
            raise ValueError("payload placeholders were not preserved by the processor")
        return full, spans

    proxy = copy.copy(processor)
    proxy.tokenizer = _ProvenanceTokenizer(tokenizer, restore)
    call_prompts = masked_items if isinstance(prompts, list) else masked_items[0]
    return proxy, call_prompts


# ---------------------------------------------------------------------------
# The render hook
# ---------------------------------------------------------------------------


class _Unsupported(Exception):
    """An input shape the adapter does not cover: today's path + warning."""


def _resolve_template(template_processor, override):
    if isinstance(override, str) and ("{" in override or "%" in override):
        return override
    template = getattr(template_processor, "chat_template", None)
    if override is not None and isinstance(template, dict):
        return template.get(override)
    return template if isinstance(template, str) else None


def annotate_render(
    rendered: Any,
    *,
    template_processor,
    processor,
    messages,
    template_kwargs: dict,
    add_generation_prompt: bool,
) -> Any:
    """Wrap a real render as a :class:`RenderedPrompt` when its profile is
    audited; otherwise return it unchanged (and warn when a client string holds a
    special-token spelling, so an unfixed request is never silent)."""
    if not isinstance(rendered, str) or isinstance(rendered, RenderedPrompt):
        return rendered
    try:
        return _annotate(
            rendered,
            template_processor=template_processor,
            processor=processor,
            messages=messages,
            template_kwargs=template_kwargs,
            add_generation_prompt=add_generation_prompt,
        )
    except Exception as exc:  # noqa: BLE001 - the render itself succeeded
        logger.warning(
            "prompt provenance: annotation failed (%s: %s); encoded as before",
            type(exc).__name__,
            exc,
        )
        return rendered


def _annotate(
    rendered,
    *,
    template_processor,
    processor,
    messages,
    template_kwargs,
    add_generation_prompt,
):
    tokenizer = _tokenizer_of(
        processor if processor is not None else template_processor
    )
    if tokenizer is None or not hasattr(tokenizer, "added_tokens_decoder"):
        return rendered
    template = _resolve_template(
        template_processor, template_kwargs.get("chat_template")
    )
    try:
        profile = match_profile(template, tokenizer, processor)
    except Exception as exc:  # noqa: BLE001 - never fail a request over a profile
        logger.warning("prompt provenance: profile check failed (%s)", exc)
        profile = None
    reason = "no audited profile"
    if profile is not None:
        try:
            segments = _ADAPTERS[profile.adapter](
                messages,
                template_kwargs,
                add_generation_prompt,
                template_processor,
            )
        except _Unsupported as exc:
            reason = f"input outside the audited adapter ({exc})"
        except Exception as exc:  # noqa: BLE001
            reason = f"adapter failed ({type(exc).__name__}: {exc})"
        else:
            text = "".join(t for t, _ in segments)
            if text == rendered:
                payload, media, pos = [], [], 0
                for t, kind in segments:
                    if kind == PAYLOAD:
                        payload.append((pos, pos + len(t)))
                    elif kind == MEDIA:
                        media.append((pos, pos + len(t)))
                    pos += len(t)
                return RenderedPrompt(
                    rendered,
                    payload,
                    profile=profile.name,
                    model=model_label(tokenizer),
                    media_spans=media,
                )
            reason = "adapter render differs from the template's render"
    if _render_quotes_a_spelling(
        rendered,
        template_processor=template_processor,
        processor=processor,
        tokenizer=tokenizer,
        messages=messages,
        template_kwargs=template_kwargs,
        add_generation_prompt=add_generation_prompt,
    ):
        logger.warning(
            "prompt provenance: model %s: a request quotes a special-token "
            "spelling and is encoded as before (%s); quoted spellings become "
            "control tokens",
            model_label(tokenizer),
            reason,
        )
    return rendered


def _iter_strings(value, *, keys=True):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            if keys and isinstance(k, str):
                yield k
            yield from _iter_strings(v, keys=keys)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _iter_strings(v, keys=keys)


def _neutralised(value, table):
    if isinstance(value, str):
        return value.translate(table)
    if isinstance(value, dict):
        return {
            _neutralised(k, table): _neutralised(v, table) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_neutralised(v, table) for v in value]
    if isinstance(value, tuple):
        return tuple(_neutralised(v, table) for v in value)
    return value


def _rendered_matches(text: str, spellings: Sequence[str], media: Sequence[str]):
    found = set(scan_added_tokens(text, spellings))
    for spelling in media:
        found.update((s, e, spelling) for s, e in _raw_occurrences(text, spelling))
    return found


_MEDIA_PART_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "video",
        "video_url",
        "input_video",
        "audio",
        "input_audio",
    }
)


def _has_media_parts(messages) -> bool:
    """Whether the request carries a media part, i.e. ``prepare_inputs`` takes
    its media branch and the processor's string expansion runs over the prompt.
    A text-only request is encoded by the tokenizer alone."""
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") in _MEDIA_PART_TYPES
            for part in content
        ):
            return True
    return False


def warn_unaudited_plain(rendered, *, processor, messages, render):
    """The plain fallback render (no chat template; fix round 4, item 4): warn,
    as for an unaudited template, when a client string quotes a spelling.
    ``render(messages)`` re-renders for the control. Returns ``rendered``."""
    if not isinstance(rendered, str) or processor is None:
        return rendered
    tokenizer = _tokenizer_of(processor)
    if tokenizer is None or not hasattr(tokenizer, "added_tokens_decoder"):
        return rendered
    try:
        quoted = _render_quotes_a_spelling(
            rendered,
            template_processor=None,
            processor=processor,
            tokenizer=tokenizer,
            messages=messages,
            template_kwargs={},
            add_generation_prompt=False,
            render=render,
        )
    except Exception:  # noqa: BLE001 - advisory only
        return rendered
    if quoted:
        logger.warning(
            "prompt provenance: model %s: a request quotes a special-token "
            "spelling and is encoded as before (no chat template: plain "
            "fallback); quoted spellings become control tokens",
            model_label(tokenizer),
        )
    return rendered


def _render_quotes_a_spelling(
    rendered,
    *,
    template_processor,
    processor,
    tokenizer,
    messages,
    template_kwargs,
    add_generation_prompt,
    render=None,
) -> bool:
    """Outside a profile (or when the adapter falls back): does the REAL render
    hold an added-token or processor-media match that client text produced?

    Compared against a control render of the same request in which every client
    string has the first / last characters of every spelling replaced (same
    length): a match present in the real render and absent from the control
    consumed client bytes -- including spellings completed by template bytes
    (``example<|im_end|`` + ``>``) or formed across adjacent text parts. A
    trailing ``<|`` that completes nothing leaves the matches unchanged, so it
    does not warn. Requests whose strings hold none of those characters cannot
    form such a match and are not re-rendered. A processor-only spelling counts
    only when the request carries media (its expansion runs; fix round 4,
    item 4). ``render(messages)`` replaces the template's control render (the
    plain fallback)."""
    spellings = tuple(_added_vocab(tokenizer).ordered)
    media = ()
    if _has_media_parts(messages):
        media = tuple(
            s for s in processor_media_spellings(processor) if s not in spellings
        )
    every = spellings + media
    if not every:
        return False
    edges = {s[0] for s in every} | {s[-1] for s in every}
    tools = template_kwargs.get("tools")
    strings = list(_iter_strings(messages)) + list(_iter_strings(tools))
    if not any(ch in text for text in strings for ch in edges):
        return False
    used = set("".join(every))
    neutral = next(
        (c for c in "~#@^`_\u2063" if c not in used and c not in edges), "\u2063"
    )
    table = {ord(ch): neutral for ch in edges}
    try:
        if render is not None:
            control = render(_neutralised(copy.deepcopy(messages), table))
        else:
            kwargs = dict(template_kwargs)
            if tools is not None:
                kwargs["tools"] = _neutralised(copy.deepcopy(tools), table)
            control = template_processor.apply_chat_template(
                _neutralised(copy.deepcopy(messages), table),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            )
    except Exception:  # noqa: BLE001 - the control render is advisory
        return any(s in text for text in strings for s in every)
    real = _rendered_matches(str(rendered), spellings, media)
    ctrl = _rendered_matches(str(control), spellings, media)
    if len(str(control)) == len(str(rendered)):
        return bool(real - ctrl)
    # The control took another template branch: compare per-spelling counts.
    from collections import Counter

    return bool(Counter(s for _, _, s in real) - Counter(s for _, _, s in ctrl))


# ---------------------------------------------------------------------------
# The V template adapter
# ---------------------------------------------------------------------------


class _Seq:
    """Provenance-tagged text: a list of ``(text, kind)`` parts, none empty.

    For the small values of the adapter (one message's content, the merged
    leading systems); the render itself is accumulated in one list (``emit`` in
    :func:`_render_v`), so building it stays linear in the conversation."""

    __slots__ = ("parts",)

    def __init__(self, parts=()):
        self.parts = [(t, k) for t, k in parts if t]

    @property
    def text(self) -> str:
        return "".join(t for t, _ in self.parts)

    def __bool__(self):
        return bool(self.parts)  # parts are never empty strings

    def __add__(self, other: "_Seq") -> "_Seq":
        return _Seq(self.parts + other.parts)

    def strip(self) -> "_Seq":
        parts = list(self.parts)
        while parts:
            t, k = parts[0]
            s = t.lstrip()
            if s:
                parts[0] = (s, k)
                break
            parts.pop(0)
        while parts:
            t, k = parts[-1]
            s = t.rstrip()
            if s:
                parts[-1] = (s, k)
                break
            parts.pop()
        return _Seq(parts)


def _T(text: str) -> _Seq:
    return _Seq([(text, TEMPLATE)])


def _P(text: str) -> _Seq:
    if not isinstance(text, str):
        raise _Unsupported("non-string payload")
    return _Seq([(text, PAYLOAD)])


def _hf_tojson(value) -> str:
    # transformers' chat-template ``tojson`` filter with the template's defaults
    # (chat_template_utils.tojson: json.dumps, ensure_ascii=False); the equality
    # check against the real render guards a change of that filter.
    return json.dumps(value, ensure_ascii=False)


def _hf_template_inputs(messages, template_kwargs, template_processor):
    """The exact objects transformers hands the Jinja template.

    Feature-detected per transformers version (fix round 2, Sol 1): 5.24
    normalises (drops ``None`` values), converts to plain data and aliases the
    reasoning fields before rendering; 5.15 has none of those helpers and hands
    the messages over as they are (its processor only rewrites ``image_url``
    blocks, which the template and this adapter read alike). The equality check
    against the real render guards any other difference."""
    from transformers.utils import chat_template_utils as ctu

    normalize = getattr(template_processor, "_normalize_conversations", None)
    if callable(normalize):
        conversations, _ = normalize(messages)
        chat = conversations[0]
    elif hasattr(ctu, "_normalize_chat_messages"):
        chat = ctu._normalize_chat_messages(messages)
    else:
        chat = list(messages)
    plain = getattr(ctu, "_plain_template_data", None) or (lambda value: value)
    alias = getattr(ctu, "_alias_reasoning_fields", None) or (lambda value: value)
    chat = alias(plain(chat))
    tools = template_kwargs.get("tools")
    tools = plain(list(tools)) if tools is not None else None
    variables = {
        k: v
        for k, v in template_kwargs.items()
        if k
        not in (
            "tools",
            "documents",
            "chat_template",
            "tokenize",
            "add_generation_prompt",
        )
    }
    variables = plain(variables)
    return chat, tools, variables


_V_TOOLS_HEADER = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
_V_TOOLS_FOOTER = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO "
    "suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter="
    "example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function "
    "calls MUST follow the specified format: an inner <function=...></function> "
    "block must be nested within <tool_call></tool_call> XML tags\n- Required "
    "parameters MUST be specified\n- You may provide optional reasoning for your "
    "function call in natural language BEFORE the function call, but NOT after\n- "
    "If there is no function call available, answer the question like normal with "
    "your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)
_V_EFFORT = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer."
    ),
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, "
        "moving directly to the conclusion without unnecessary elaboration."
    ),
    "medium": "",
}


def _render_v(messages, template_kwargs, add_generation_prompt, template_processor):
    """V's ``chat_template.jinja`` (sha256 ``V_PROFILE.template_sha256``) as
    provenance segments: message text, reasoning, tool names / argument keys /
    values and tool schemas are PAYLOAD; everything the template writes is
    TEMPLATE; the vision blocks of real media items are MEDIA. Branches follow
    the template line by line; any shape it would not render raises."""
    chat, tools, kw = _hf_template_inputs(messages, template_kwargs, template_processor)
    if not chat:
        raise _Unsupported("no messages")
    counts = {"image": 0, "video": 0}
    add_vision_id = bool(kw.get("add_vision_id"))

    def render_content(content, do_vision_count, is_system=False) -> _Seq:
        if isinstance(content, str):
            return _P(content)
        if content is None:
            return _Seq()
        if isinstance(content, (list, tuple)):
            parts = []
            for item in content:
                if not isinstance(item, dict):
                    raise _Unsupported("non-mapping content item")
                if (
                    "image" in item
                    or "image_url" in item
                    or item.get("type") == "image"
                ):
                    if is_system:
                        raise _Unsupported("image in system")
                    if do_vision_count:
                        counts["image"] += 1
                    if add_vision_id:
                        parts.append((f"Picture {counts['image']}: ", TEMPLATE))
                    parts.append(("<|vision_start|><|image_pad|><|vision_end|>", MEDIA))
                elif "video" in item or item.get("type") == "video":
                    if is_system:
                        raise _Unsupported("video in system")
                    if do_vision_count:
                        counts["video"] += 1
                    if add_vision_id:
                        parts.append((f"Video {counts['video']}: ", TEMPLATE))
                    parts.append(("<|vision_start|><|video_pad|><|vision_end|>", MEDIA))
                elif "text" in item:
                    parts.extend(_P(item["text"]).parts)
                else:
                    raise _Unsupported("unexpected content item")
            return _Seq(parts)
        raise _Unsupported("unexpected content type")

    def role(m):
        return m.get("role")

    num_sys, merged_parts = 0, []
    for i, m in enumerate(chat):
        if num_sys == i and role(m) in ("system", "developer"):
            c = render_content(m.get("content"), False, True).strip()
            if c:
                if merged_parts:
                    merged_parts.append(("\n", TEMPLATE))
                merged_parts.extend(c.parts)
            num_sys += 1
    merged = _Seq(merged_parts)

    instructions = ""
    if "enable_thinking" not in kw or kw["enable_thinking"] is True:
        effort = kw["reasoning_effort"] if "reasoning_effort" in kw else "xhigh"
        if effort == "high":
            effort = "xhigh"
        if effort not in _V_EFFORT:
            raise _Unsupported("reasoning effort")
        instructions = _V_EFFORT[effort]

    # The render is accumulated in ONE list (linear in the conversation; a
    # ``_Seq + _Seq`` chain here copied the whole prefix on every step, F1).
    out: List[Tuple[str, str]] = []

    def emit(*seqs: _Seq) -> None:
        for seq in seqs:
            out.extend(seq.parts)

    if tools and isinstance(tools, (list, tuple)):
        emit(_T("<|im_start|>system\n"))
        if instructions:
            emit(_T(instructions + "\n\n"))
        emit(_T(_V_TOOLS_HEADER))
        for tool in tools:
            emit(_T("\n"), _P(_hf_tojson(tool)))
        emit(_T("\n</tools>"), _T(_V_TOOLS_FOOTER))
        if merged:
            emit(_T("\n\n"), merged)
        emit(_T("<|im_end|>\n"))
    elif merged:
        emit(_T("<|im_start|>system\n"))
        if instructions:
            emit(_T(instructions + "\n\n"))
        emit(merged, _T("<|im_end|>\n"))
    elif instructions:
        emit(_T("<|im_start|>system\n" + instructions + "<|im_end|>\n"))

    multi_step_tool, last_query_index = True, len(chat) - 1
    for index in range(len(chat) - 1, -1, -1):
        m = chat[index]
        if multi_step_tool and role(m) == "user":
            text = render_content(m.get("content"), False).strip().text
            if not (
                text.startswith("<tool_response>") and text.endswith("</tool_response>")
            ):
                multi_step_tool = False
                last_query_index = index

    preserve = kw.get("preserve_thinking")
    for index, m in enumerate(chat):
        if index < num_sys:
            continue
        r = role(m)
        if r in ("system", "developer"):
            c = render_content(m.get("content"), False, True).strip()
            if c:
                emit(_T("<|im_start|>system\n"), c, _T("<|im_end|>\n"))
            continue
        content = render_content(m.get("content"), True).strip()
        if r == "user":
            emit(_T("<|im_start|>user\n"), content, _T("<|im_end|>\n"))
        elif r == "assistant":
            reasoning = m.get("reasoning_content")
            reasoning = _P(reasoning).strip() if isinstance(reasoning, str) else _Seq()
            if (
                "preserve_thinking" not in kw
                or preserve is True
                or index > last_query_index
            ):
                emit(
                    _T("<|im_start|>assistant\n<think>\n"),
                    reasoning,
                    _T("\n</think>\n\n"),
                    content,
                )
            else:
                emit(_T("<|im_start|>assistant\n"), content)
            calls = m.get("tool_calls")
            if calls and isinstance(calls, (list, tuple)):
                for j, call in enumerate(calls):
                    if not isinstance(call, dict):
                        raise _Unsupported("tool call shape")
                    if "function" in call:
                        call = call["function"]
                        if not isinstance(call, dict):
                            raise _Unsupported("tool call function shape")
                    name = call.get("name")
                    if not isinstance(name, str):
                        raise _Unsupported("tool call name")
                    if j == 0:
                        lead = (
                            "\n\n<tool_call>\n<function="
                            if content
                            else "<tool_call>\n<function="
                        )
                    else:
                        lead = "\n<tool_call>\n<function="
                    emit(_T(lead), _P(name), _T(">\n"))
                    args = call.get("arguments") if "arguments" in call else None
                    if isinstance(args, dict):
                        for key, value in args.items():
                            if not isinstance(key, str):
                                raise _Unsupported("argument key")
                            emit(_T("<parameter="), _P(key), _T(">\n"))
                            emit(
                                _P(
                                    value
                                    if isinstance(value, str)
                                    else _hf_tojson(value)
                                )
                            )
                            emit(_T("\n</parameter>\n"))
                    elif isinstance(args, str):
                        if args.strip():
                            raise _Unsupported("string arguments")
                    elif args is not None:
                        raise _Unsupported("argument type")
                    emit(_T("</function>\n</tool_call>"))
            emit(_T("<|im_end|>\n"))
        elif r == "tool":
            prev = chat[index - 1] if index > 0 else None
            if prev and role(prev) != "tool":
                emit(_T("<|im_start|>user"))
            emit(_T("\n<tool_response>\n"), content, _T("\n</tool_response>"))
            last = index == len(chat) - 1
            if (not last and role(chat[index + 1]) != "tool") or last:
                emit(_T("<|im_end|>\n"))
        else:
            raise _Unsupported("unexpected role")

    if add_generation_prompt:
        emit(_T("<|im_start|>assistant\n"))
        if "enable_thinking" in kw and kw["enable_thinking"] is False:
            emit(_T("<think>\n\n</think>\n\n"))
        else:
            emit(_T("<think>\n"))
    return out


_ADAPTERS = {"qwen3.8-v": _render_v}


# ---------------------------------------------------------------------------
# Recertification (spec criterion 2)
# ---------------------------------------------------------------------------


def _legacy_strip_assistant_thinking(content: str) -> str:
    """The request normaliser's thinking strip as shipped at 4cd6fd40, kept only
    so :func:`recertify_request` can reproduce TODAY's prompt."""
    from .prompt_utils import THINKING_FORMATS

    for fmt in THINKING_FORMATS:
        for op in fmt.openers:
            for cl in fmt.closers:
                pattern = re.escape(op) + r".*?" + re.escape(cl) + r"\n*"
                content = re.sub(pattern, "", content, flags=re.DOTALL)
    for fmt in THINKING_FORMATS:
        for cl in fmt.closers:
            if cl in content and not any(op in content for op in fmt.openers):
                content = content.split(cl, 1)[1]
    return content.strip()


class RecertificationUnsupported(ValueError):
    """A request shape :func:`recertify_request` cannot reproduce (the message
    names it); such a request is not certified either way."""


_RECERT_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _load_text_stack(model_dir):
    from .utils import load_config, load_processor

    key = str(Path(model_dir).resolve())
    cached = _RECERT_CACHE.get(key)
    if cached is not None:
        return cached
    config = load_config(Path(model_dir))
    model_type = config.get("model_type")
    if model_type:
        try:
            importlib.import_module(f"mlx_vlm.models.{model_type}")
        except ImportError:
            pass  # processor patch unavailable; AutoProcessor decides
    processor = load_processor(Path(model_dir), add_detokenizer=False)
    _RECERT_CACHE[key] = (processor, config)
    return processor, config


def recertify_request(body: dict, model_dir, *, prefix_policy: bool = False) -> dict:
    """Today's ids and the new ids for one chat-completions request body, as the
    endpoint serves it, without loading weights.

    ``body`` is a ``/v1/chat/completions`` body: ``messages`` (text and tool
    calls) and every top-level option the endpoint reads -- ``tools``,
    ``tool_choice``, ``enable_thinking``, ``reasoning_effort``,
    ``chat_template_kwargs``, ... Both sides go through the endpoint's own
    normalisation (fix round 2, Sol 9): the request schema, the message
    normaliser with the thinking strip passed explicitly (4cd6fd40's for
    ``today_ids``, this model's for ``new_ids``; no module global is patched),
    the instruction merge, the tool-choice policy, ``_build_gen_args`` and its
    template kwargs (plus the cache-alignment kwargs when ``prefix_policy``, as
    the endpoint adds them under a prefix-cache session), the fork's
    ``apply_chat_template`` and ``prepare_inputs`` with the served
    ``add_special_tokens``. ``today_ids`` encode the render as a plain string
    (no provenance: 4cd6fd40's encoding). Returns ``{"today_ids", "new_ids",
    "identical", "affected", "normalisation_differs", "thinking_literal",
    "rejected", "profile", "model"}``.

    Fix round 4: each side first runs its endpoint's effective-input check
    (4cd6fd40's on its stripped messages; the candidate's pre-load check on the
    family-agnostic leading-block view). A side the endpoint answers 400 gets
    ``None`` ids and its detail in ``rejected`` (``{"today": ..., "new": ...}``;
    ``None`` when neither rejects). ``thinking_literal`` is whether a client
    string spells a registry thinking marker (any opener or closer, alone or
    not), whatever the strip did with it. A body with a media or attachment part
    (anything but text) raises :class:`RecertificationUnsupported`: its
    expanded slots are not reproduced here.
    """
    from .prompt_utils import (
        THINKING_FORMATS,
        apply_chat_template,
        get_cache_alignment_kwargs,
    )
    from .server import request_normalization as rn
    from .server.app import _build_gen_args
    from .server.openai import _ensure_effective_input
    from .server.schemas import ChatRequest
    from .tools.policy import _prepare_chat_tool_choice
    from .utils import prepare_inputs, should_add_special_tokens

    for index, message in enumerate(body.get("messages") or []):
        content = message.get("content") if isinstance(message, dict) else None
        for part in content if isinstance(content, list) else ():
            kind = part.get("type") if isinstance(part, dict) else type(part).__name__
            if kind not in ("text", "input_text"):
                raise RecertificationUnsupported(
                    f"message {index} has a {kind!r} part: recertification "
                    "reproduces text and tool-call requests only (a media or "
                    "attachment request's expanded slots are not reproduced)"
                )
    processor, config = _load_text_stack(model_dir)
    tokenizer = _tokenizer_of(processor)
    request = ChatRequest.model_validate({"model": str(model_dir), **body})
    formats = rn.model_thinking_formats(processor)
    markers = {s for fmt in THINKING_FORMATS for s in (*fmt.openers, *fmt.closers)}
    client_strings = list(_iter_strings(body.get("messages"), keys=False)) + list(
        _iter_strings(body.get("tools"), keys=False)
    )
    thinking_literal = any(m in s for s in client_strings for m in markers)

    def new_strip(content):
        return rn._strip_assistant_thinking(content, formats)

    def rejection(messages):
        try:
            _ensure_effective_input(messages)
        except Exception as exc:  # HTTPException(400)
            if getattr(exc, "status_code", None) != 400:
                raise
            return exc.detail
        return None

    def render(strip):
        messages = [
            rn._chat_message_to_prompt(m.model_dump(exclude_none=True), strip=strip)
            for m in request.messages
        ]
        rn._normalize_instruction_messages(messages)
        if strip is _legacy_strip_assistant_thinking:
            rejected = rejection(messages)  # 4cd6fd40 checked its stripped copy
        else:
            unstripped = [
                rn._chat_message_to_prompt(m.model_dump(exclude_none=True), strip=False)
                for m in request.messages
            ]
            rn._normalize_instruction_messages(unstripped)
            rejected = rejection(rn.assistant_thinking_stripped_view(unstripped))
        if rejected is not None:
            return messages, None, rejected
        messages, tools, tool_choice = _prepare_chat_tool_choice(
            messages, request.tools, request.tool_choice
        )
        gen_args = _build_gen_args(request, processor)
        template_kwargs = gen_args.to_template_kwargs()
        if prefix_policy:
            template_kwargs.update(get_cache_alignment_kwargs())
        if tool_choice is not None:
            template_kwargs["tool_choice"] = tool_choice
        prompt = apply_chat_template(
            processor,
            config,
            messages,
            num_images=0,
            num_audios=0,
            tools=tools,
            **template_kwargs,
        )
        return messages, prompt, None

    add_special = should_add_special_tokens(config.get("model_type"), processor)

    def ids_of(prompt):
        if prompt is None:
            return None
        out = prepare_inputs(processor, prompts=prompt, add_special_tokens=add_special)
        return [int(t) for t in out["input_ids"].reshape(-1).tolist()]

    today_messages, today_prompt, today_rejected = render(
        _legacy_strip_assistant_thinking
    )
    new_messages, new_prompt, new_rejected = render(new_strip)
    today_ids = ids_of(None if today_prompt is None else str(today_prompt))
    new_ids = ids_of(new_prompt)
    rejected = None
    if today_rejected is not None or new_rejected is not None:
        rejected = {"today": today_rejected, "new": new_rejected}
    return {
        "today_ids": today_ids,
        "new_ids": new_ids,
        "identical": today_ids == new_ids and today_rejected == new_rejected,
        "affected": new_prompt is not None and is_affected(new_prompt, tokenizer),
        "normalisation_differs": today_messages != new_messages,
        "thinking_literal": thinking_literal,
        "rejected": rejected,
        "profile": getattr(new_prompt, "profile", None),
        "model": model_label(tokenizer),
    }


__all__ = [
    "EncoderProfile",
    "LegacyEncoding",
    "PROFILES",
    "RecertificationUnsupported",
    "RenderedPrompt",
    "V_PROFILE",
    "annotate_render",
    "check_profile",
    "check_profile_at_load",
    "encode_prompt_ids",
    "encode_text_inputs",
    "fell_back",
    "has_provenance",
    "is_affected",
    "match_profile",
    "ordinary_encoder",
    "payload_spans",
    "private_encoders",
    "processor_for_prompts",
    "processor_fingerprint",
    "processor_media_spellings",
    "recertify_request",
    "scan_added_tokens",
    "tokenizer_fingerprint",
    "trusted_view",
    "untrusted_matches",
    "warn_unaudited_plain",
]
