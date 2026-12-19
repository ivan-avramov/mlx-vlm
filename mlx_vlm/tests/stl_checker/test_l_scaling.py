"""Delivery 2: cost of building the annotated render must scale with the conversation.

CLASS: candidate-defect hunt (non-functional; no spec clause names a latency budget, but the
spec's clean path is "today's path unchanged": a clean request must not become quadratic in
the number of messages).  Every request on V goes through this render, clean or not.
"""

import time


def _convo(turns):
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(turns):
        msgs.append({"role": "user", "content": f"question {i} " + "word " * 40})
        msgs.append(
            {
                "role": "assistant",
                "content": f"calling {i}",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "f", "arguments": {"a": "b" * 50, "n": i}},
                    }
                ],
            }
        )
        msgs.append(
            {"role": "tool", "tool_call_id": f"c{i}", "content": "result " * 60}
        )
    msgs.append({"role": "user", "content": "final"})
    return msgs


def _best(fn, repeat=2):
    best = None
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return best


def test_rendering_a_clean_long_agentic_conversation_scales_linearly(v):
    from mlx_vlm.prompt_utils import apply_chat_template

    def render(msgs):
        return lambda: apply_chat_template(
            v.processor, v.config, msgs, add_generation_prompt=True
        )

    small, large = _convo(100), _convo(400)
    render(small)()  # warm every cache (fingerprints, encoders)
    t_small, t_large = _best(render(small)), _best(render(large))
    # 4x the messages: ~4x for a linear build, ~16x for a quadratic one
    assert t_large / t_small < 8.0, (
        f"rendering {len(large)} messages took {t_large:.2f}s against {t_small:.2f}s for {len(small)} "
        f"(x{t_large / t_small:.1f} for x4 the input: quadratic)"
    )
    assert t_large < 2.0, f"rendering {len(large)} clean messages took {t_large:.2f}s"
