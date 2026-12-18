"""C461 test helper (not collected): the served prompt ids of complete requests.

Run as a script (``SPEC OUT`` arguments) with ``PYTHONPATH`` set to the root of
the ``mlx_vlm`` tree under test -- the candidate or a checkout of
the base revision (4cd6fd40). Each request in SPEC goes through the real
``/v1/chat/completions`` endpoint (request validation, normalisation, tool
policy, generation arguments, chat template) with V's real processor; the model
is a weightless stand-in whose generation stops at the one point where the
served ids exist, ``generate.dispatch._prepare_generation_inputs``. OUT receives
the ids per request and the location of the ``mlx_vlm`` that served them.

SPEC: ``{"model_dir": str, "requests": [body, ...], "reply": [text, ...]?,
"session": bool?}``. The stand-in generates the ``reply`` token texts after
capturing the ids; a body's own ``stream`` (default true) picks the response
mode, and ``"generator": true`` serves through a ResponseGenerator stand-in
instead of the stream_generate / generate fallback. With ``session`` every
request has a per-chat prefix-cache session, and the retention plan the
endpoint hands to generation is evaluated on the generated text:
``{"boundary", "suffix"}`` per request. A body's ``_path`` posts elsewhere
(``/v1/responses``), ``_retrieve`` fetches the stored response afterwards, and
``"previous_response_id": "$previous"`` chains to the last response.
"""

import importlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class _Captured(Exception):
    pass


def _stack(model_dir):
    from mlx_vlm.utils import load_config, load_image_processor, load_processor

    config = load_config(model_dir)
    package = importlib.import_module(f"mlx_vlm.models.{config['model_type']}")
    processor = load_processor(
        model_dir, True, eos_token_ids=config.get("eos_token_id")
    )
    image_processor = load_image_processor(model_dir)
    if image_processor is not None:
        processor.image_processor = image_processor
    model_config = package.ModelConfig.from_dict(config)
    if not hasattr(model_config, "eos_token_id"):
        model_config.eos_token_id = config.get("eos_token_id")
    return SimpleNamespace(config=model_config), processor


def run(spec, extra_patches=()):
    """Serve ``spec``'s requests in this process (see the module docstring);
    ``extra_patches`` are entered too (spies for in-process callers)."""
    from fastapi.testclient import TestClient

    import mlx_vlm
    import mlx_vlm.server as server
    from mlx_vlm.generate import dispatch
    from mlx_vlm.generate.common import GenerationResult

    model, processor = _stack(Path(spec["model_dir"]))
    reply = spec.get("reply") or ["ok"]
    real_prepare = dispatch._prepare_generation_inputs
    real_stream = dispatch.stream_generate
    captured = []

    def capture(*args, **kwargs):
        input_ids, *_ = real_prepare(*args, **kwargs)
        captured.append([int(t) for t in input_ids.reshape(-1).tolist()])
        raise _Captured

    retained = []

    def run_until_captured(kwargs):
        retention = kwargs.get("session_retention")
        try:
            next(real_stream(**kwargs))
        except _Captured:
            pass
        if retention is None or retention.canonical_suffix_fn is None:
            retained.append(None)
        else:
            suffix = retention.canonical_suffix_fn("".join(reply), captured[-1])
            retained.append({"boundary": retention.boundary, "suffix": suffix})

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
        """ResponseGenerator stand-in (``"generator": true``): the served ids are
        those ``_prepare_generation_inputs`` builds for the prompt it receives."""

        def stop_and_join(self):
            pass

        def validate_context_budget(self, prompt, **kwargs):
            pass

        def generate(
            self, prompt, images=None, audio=None, args=None, videos=None, **extra
        ):
            from mlx_vlm.server.generation import StreamingToken

            extra.pop("session", None)  # a continuation's decoder handle
            if videos is not None:
                extra["videos"] = videos

            input_ids, *_ = real_prepare(
                model, processor, prompt, images, audio, extra.get("videos"), {}
            )
            captured.append([int(t) for t in input_ids.reshape(-1).tolist()])
            retention = extra.get("session_retention")
            if retention is None or retention.canonical_suffix_fn is None:
                retained.append(None)
            else:
                suffix = retention.canonical_suffix_fn("".join(reply), captured[-1])
                retained.append({"boundary": retention.boundary, "suffix": suffix})
            tokens = [
                StreamingToken(
                    text=text,
                    token=1,
                    logprobs=0.0,
                    finish_reason="stop" if i == len(reply) - 1 else None,
                )
                for i, text in enumerate(reply)
            ]
            context = SimpleNamespace(prompt_tokens=len(captured[-1]))
            return context, iter(tokens)

    patches = [
        patch.object(dispatch, "_prepare_generation_inputs", capture),
        patch.object(
            server,
            "get_cached_model",
            lambda *a, **k: (model, processor, model.config),
        ),
        patch.object(server, "stream_generate", stream_generate),
        patch.object(server, "generate", generate),
        patch.object(
            server.runtime,
            "response_generator",
            Generator() if spec.get("generator") else None,
        ),
    ]
    if spec.get("session"):
        from mlx_vlm.generate import PromptCacheState
        from mlx_vlm.server import openai as server_openai

        sessions = {}

        def resolve_session(http_request, request):
            state = sessions.setdefault("c461", PromptCacheState())
            return "c461", state, None

        patches.append(patch.object(server_openai, "_resolve_session", resolve_session))

    results = []
    with ExitStack() as stack:
        for item in [*patches, *extra_patches]:
            stack.enter_context(item)
        client = stack.enter_context(TestClient(server.app))
        last_response_id = None
        for body in spec["requests"]:
            before = len(captured)
            body = {"stream": True, **body}
            path = body.pop("_path", "/v1/chat/completions")
            retrieve = body.pop("_retrieve", False)
            if body.get("previous_response_id") == "$previous":
                body["previous_response_id"] = last_response_id
            response = client.post(path, json=body)
            content = reasoning = ""
            response_id = retrieved = None
            if path.endswith("/responses"):
                events = [
                    json.loads(line[len("data: ") :])
                    for line in response.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                if not body["stream"] and response.status_code == 200:
                    events = [
                        {"type": "response.completed", "response": response.json()}
                    ]
                for event in events:
                    kind = event.get("type")
                    if kind == "response.output_text.delta":
                        content += event.get("delta") or ""
                    elif kind == "response.reasoning_text.delta":
                        reasoning += event.get("delta") or ""
                    if isinstance(event.get("response"), dict):
                        response_id = event["response"].get("id") or response_id
                    if kind == "response.completed" and not body["stream"]:
                        content = event["response"].get("output_text") or ""
                last_response_id = response_id or last_response_id
                if retrieve and response_id:
                    got_back = client.get(f"/v1/responses/{response_id}")
                    retrieved = {
                        "status": got_back.status_code,
                        "body": got_back.json(),
                    }
            elif body["stream"]:
                events = [
                    json.loads(line[len("data: ") :])
                    for line in response.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                deltas = [
                    choice.get("delta") or {}
                    for event in events
                    for choice in event.get("choices") or []
                ]
                content = "".join(d.get("content") or "" for d in deltas)
                reasoning = "".join(
                    d.get("reasoning_content") or d.get("reasoning") or ""
                    for d in deltas
                )
            elif response.status_code == 200:
                message = response.json()["choices"][0]["message"]
                content = message.get("content") or ""
                reasoning = (
                    message.get("reasoning_content") or message.get("reasoning") or ""
                )
            got = len(captured) > before
            results.append(
                {
                    "status": response.status_code,
                    "ids": captured[-1] if got else None,
                    "retained": retained[-1] if got and retained else None,
                    "content": content,
                    "reasoning": reasoning,
                    "response_id": response_id,
                    "retrieved": retrieved,
                    "error": None if response.status_code == 200 else response.text,
                }
            )
    return {"mlx_vlm": mlx_vlm.__file__, "results": results}


def main(spec_path, out_path):
    with open(spec_path) as handle:
        spec = json.load(handle)
    out = run(spec)
    with open(out_path, "w") as handle:
        json.dump(out, handle)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
