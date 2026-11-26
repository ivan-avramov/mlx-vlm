# Experimental serial text prefix reuse

The serial chat worker can use native exact APC checkpoints when its per-conversation prompt cache misses. This helps independent conversations whose rendered prompts start with the same long tool definitions. A fresh worker still needs to prefill the first prompt.

Use this opt-in only on a worker dedicated to a single trust domain. Headerless requests inherit the configured default tenant. A client-provided tenant header is a cache namespace and supplies no authentication. Keep the option off for a shared multi-user worker until a trusted ingress binds the cache scope to the authenticated caller.

The experimental configuration used in tests:

    MLX_VLM_SERIAL_TEXT_APC=1
    APC_ENABLED=1
    APC_DISK_ENABLED=0
    APC_DEFAULT_TENANT=dedicated-worker
    APC_EXACT_MIN_TOKENS=4096
    APC_CHECKPOINT_ENTRIES=2
    APC_CHECKPOINT_INTERVAL_TOKENS=2048
    APC_CHECKPOINT_GUARD_TOKENS=1

Set `MLX_VLM_SERIAL_TEXT_APC_BEFORE_USER=1` alongside the settings above to prefer an intermediate checkpoint immediately before the latest user turn on a cold serial request. With two entries, this uses the intermediate slot and leaves the final checkpoint in place. If there is no eligible user boundary, the planner uses its existing observed-prefix and interval choices. Leaving the flag unset retains the default planner. A later request that changes an earlier tool definition or conversation turn can diverge before the preferred boundary and miss both checkpoints, even when an earlier interval checkpoint would have matched.

The boundary is inferred from marker text in the rendered prompt. Multiple distinct user-marker families make the boundary ambiguous, so the planner falls back. Within a single family, the last occurrence wins, including a literal marker quoted in user or tool content. If the additional prefix encoding fails, the planner can still use its existing checkpoint choices.

Per-session reuse is tried first. The shared fallback requires text-only inputs, an exact-cache-compatible model, compatible native cache state, matching tokens and scope, and sufficient memory headroom. Media inputs and a disk-backed APC manager bypass the experimental path. Stored checkpoints retain compact attention and recurrent state. Restoration creates an independent writable cache and honors the model’s configured active KV capacity. A matched checkpoint can still be declined under memory pressure; the worker then prefills normally.

The experiment in the Qwen 27B native-KV MTP configuration showed cross-chat reuse on a 7,028-token prompt, including reuse of a 6,144-token checkpoint when the user message changed. Absolute latency, peak memory and cache admission depend on the worker revision and available memory. Use effective prefix telemetry and output parity checks when evaluating another configuration.
