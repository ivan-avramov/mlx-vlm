"""Drive the serial-APC branch of ``generate.dispatch.stream_generate`` without a model.

The brief's criterion 1(f) / (g) concern what the serial APC path does with the final ids:
which tokens key the prefix lookup, and the `route=bypass reason=media` line when the media
guard (``apc.media_safe_prefix_min``) turns APC off.  A stub model / APC manager reaches that
branch; the real processor and tokenizer produce the ids (``_prepare_generation_inputs``).
The run is stopped at the prefix selector or at ``generate_step``.
"""

from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace as NS
from unittest.mock import patch

import stla_helpers as H


class StopRun(Exception):
    pass


def run_serial(v: H.V, prompt, image=None, video=None, request_id="req-stl-1"):
    from mlx_vlm import apc as _apc
    from mlx_vlm.generate import dispatch
    from mlx_vlm.generate.common import PromptCacheState

    seen = {"safe_min": None, "selector_tokens": None, "ran_generate_step": False}
    real_safe_min = _apc.media_safe_prefix_min

    def spy_safe_min(token_ids, media_ids):
        out = real_safe_min(token_ids, media_ids)
        seen["safe_min"] = out
        return out

    def selector(coordinator, state, tokens, **kw):
        seen["selector_tokens"] = [int(t) for t in tokens]
        raise StopRun

    def generate_step(*a, **kw):
        seen["ran_generate_step"] = True
        raise StopRun

    class Coordinator:
        enabled = True
        is_checkpoint = True

        def __init__(self, manager, language_model):
            self.manager = manager

    manager = NS(
        disk=None,
        memory_plan=NS(serial_capacity_floor=0, has_serial_layout=lambda: False),
        _working_set_bytes=0,
    )
    model = v.model_stub
    model.language_model = NS()
    err = io.StringIO()
    error = None
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(_apc, "media_safe_prefix_min", spy_safe_min))
        stack.enter_context(patch.object(_apc, "APCCoordinator", Coordinator))
        stack.enter_context(patch.object(_apc, "semantic_extra_hash", lambda **kw: 0))
        stack.enter_context(patch.object(_apc, "hash_image_payload", lambda **kw: 0))
        stack.enter_context(patch.object(dispatch, "_select_serial_prefix", selector))
        stack.enter_context(patch.object(dispatch, "generate_step", generate_step))
        stack.enter_context(contextlib.redirect_stderr(err))
        try:
            gen = dispatch.stream_generate(
                model,
                v.processor,
                prompt,
                image=image,
                video=video,
                apc_manager=manager,
                apc_tenant="tenant",
                prompt_cache_state=PromptCacheState(),
                _serial_apc=True,
                _serial_request_id=request_id,
                max_tokens=1,
            )
            for _ in gen:
                pass
        except StopRun:
            pass
        except (
            Exception
        ) as exc:  # noqa: BLE001 - the harness stubs are not a full model
            error = f"{type(exc).__name__}: {exc}"
    seen["stderr"] = err.getvalue()
    seen["error"] = error
    return seen
