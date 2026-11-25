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

Per-session reuse is tried first. The shared fallback requires text-only inputs, an exact-cache-compatible model, compatible native cache state, matching tokens and scope, and sufficient memory headroom. Media inputs and a disk-backed APC manager bypass the experimental path. Stored checkpoints retain compact attention and recurrent state. Restoration creates an independent writable cache and honors the model’s configured active KV capacity. A matched checkpoint can still be declined under memory pressure; the worker then prefills normally.

The experiment in the Qwen 27B native-KV MTP configuration showed cross-chat reuse on a 7,028-token prompt, including reuse of a 6,144-token checkpoint when the user message changed. Absolute latency, peak memory and cache admission depend on the worker revision and available memory. Use effective prefix telemetry and output parity checks when evaluating another configuration.
