"""Test collection config for the fork.

Why this file exists
--------------------
Sixteen upstream test files were silently dropped by an earlier merge (see
docs/upstream-gaps.md). They have now been restored **byte-identical to
upstream**, deliberately: keeping them unmodified means future `git merge
upstream/main` applies upstream's own edits to them cleanly, and
`dev/check_upstream_parity.py` can prove none has gone missing again.

Six of them import symbols this fork has never ported. Rather than editing those
files (which would create merge friction forever) or porting the symbols as dead
code (which would make the tests pass without testing anything real -- a false
green), collection is skipped here, in one reviewable place, with a reason each.

Removing an entry is the definition of done for porting that feature: delete the
line, and the upstream tests for it run as-is.

# Fork: this docstring is fork-only -- upstream's conftest.py (#1846) is just the
TF32 pin below it, with no docstring. This file is the union of the two.
"""

from __future__ import annotations

import os
import pathlib  # Fork: needed by the collection config below; upstream imports only os.

import pytest

# float32 matmul runs at TF32 precision on hardware with matrix units, which is
# looser than the float32 references these tests compare against. Set rather than
# setdefault, so an inherited MLX_ENABLE_TF32=1 doesn't leak into the test run.
os.environ["MLX_ENABLE_TF32"] = "0"
# Fork (P403): the box's PRODUCTION numerics have TF32 on (MLX's default here); a test that must hold under them
# (P400: TurboQuant x width-2 verify is exact only with TF32 off) reruns itself in a fresh interpreter with
# MLX_VLM_TEST_TF32=1, the only way to reach that setting from the suite.
if os.environ.get("MLX_VLM_TEST_TF32") == "1":
    os.environ["MLX_ENABLE_TF32"] = "1"


def pytest_sessionfinish(session, exitstatus):
    """Release thread-local MLX resources before Python finalization."""
    del session, exitstatus

    import mlx.core as mx

    clear_streams = getattr(mx, "clear_streams", None)
    if clear_streams is not None:
        clear_streams()


@pytest.fixture
def mistral5_params():
    """Tiny native model with all four sublayer types and a bundled draft."""
    dsa = dict(topk=3, n_heads=2, head_dim=32, norm_eps=1e-6)
    return dict(
        dim=64,
        hidden_dim=128,
        vocab_size=96,
        n_heads=2,
        n_kv_heads=1,
        head_dim=32,
        n_layers=7,
        hybrid_layer_pattern="M-M*EME",
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        max_position_embeddings=4096,
        gdp=dict(
            n_qk_heads=2,
            n_v_heads=2,
            qk_head_dim=32,
            v_head_dim=16,
            conv_kernel_size=4,
            num_householder=3,
            decay={"lower_bound": -20.0},
        ),
        dsa=dsa,
        moe=dict(
            num_experts=4,
            num_experts_per_tok=2,
            expert_latent_dim=64,
            expert_hidden_dim=128,
            routed_scale=3.16,
            router_bias_space="score",
        ),
        mtp=dict(n_layers=1, dsa=dsa.copy(), shortcut_moe=True, depth=3),
        residual=dict(
            wide_residual=dict(num_residuals=3, retention=dict(max_forget=0.1))
        ),
        vision_encoder=dict(
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_hidden_layers=1,
            patch_size=4,
            image_size=32,
            spatial_merge_size=2,
            image_token_id=10,
        ),
    )


# Fork additions below this line


def seed_for(nodeid: str) -> int:
    """A fixed 32-bit seed per test node id (identical across runs and orders)."""
    import hashlib

    return int.from_bytes(hashlib.sha256(nodeid.encode()).digest()[:4], "big")


def _seed_all(seed: int) -> None:
    import random

    import mlx.core as mx
    import numpy as np

    mx.random.seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def fixture_seed(scope: str, nodeid: str, argname: str) -> int:
    """The seed a non-function-scoped fixture's setup runs under."""
    return seed_for(f"{scope}:{nodeid}:{argname}")


class _FixtureSeeding:
    """Seed the mx / numpy / python streams before every class-, module-, package-
    or session-scoped fixture's setup, from (scope, node id, fixture name), so a
    shared fixture's draws do not depend on which test happened to request it first.

    Registered as a plugin (``pytest_configure``): hooks defined in a conftest are
    path-scoped and a session-scoped fixture's hook proxy is the rootdir's, which
    would not include this directory's conftest. The scope is the EFFECTIVE one
    (``request.scope``): a parametrize ``scope=`` overrides the declared one.
    """

    @pytest.hookimpl(tryfirst=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if request.scope != "function":
            _seed_all(
                fixture_seed(request.scope, request.node.nodeid, fixturedef.argname)
            )


def _register_fixture_seeding(config):
    if not config.pluginmanager.has_plugin("mlx_vlm_fixture_seeding"):
        config.pluginmanager.register(_FixtureSeeding(), "mlx_vlm_fixture_seeding")


@pytest.fixture(autouse=True)
def _deterministic_random_state(request):
    """Every test (and parametrization) starts from its own fixed random stream.

    Seeded, all from a fixed hash of the node id: the start of each test function
    (after any higher-scoped fixtures) and the setup of every class-, module-,
    package- and session-scoped fixture (``pytest_fixture_setup``). Unseeded draws
    made results depend on suite order (a tolerance-edge test flaked in ~25% of
    runs); the operator requires zero nondeterministic tests. NOT seeded: draws at
    import / collection time, and anything a test spawns on other threads or
    processes. A test that wants another stream seeds itself.
    """
    _seed_all(seed_for(request.node.nodeid))
    yield


_SESSION_SETTINGS = (
    "_session_cache_max",
    "_chat_id_header",
    "_cache_anon_sessions",
    "_session_evict_headroom_frac",
    "_deltanet_ring_size",
    "_deltanet_rewind_enabled",
)


@pytest.fixture(autouse=True)
def _session_settings_end_with_the_test():
    """Restore the server's process-wide session settings after every test.

    ``cli.main()`` publishes them, so a test that runs the CLI in process switched
    session caching on for every later test of the same worker. That changes the
    rendered prompt of multi-turn requests, depending on the suite's order.
    """
    import sys

    name = "mlx_vlm.server.session_manager"
    manager = sys.modules.get(name)
    saved = {key: getattr(manager, key) for key in _SESSION_SETTINGS if manager}
    yield
    for key, value in saved.items():
        setattr(manager, key, value)


# path -> (missing symbol, what porting it actually requires)
#
# Empty as of the mlx-lm vendoring: adopting upstream's models/base.py brought
# `quantized_scaled_dot_product_attention` and `align_attention_mask_to_scores`
# with it, so the two quant-SDPA test files that lived here now run. They were
# previously described as a "deliberate, permanent divergence" on the grounds
# that this fork never builds 5D scores -- which was wrong twice over (see the
# [correction] in docs/upstream-gaps.md).
#
# Keep the mechanism: it is the definition of done for porting an upstream
# feature, and it fails loudly rather than silently skipping.
UNPORTED_UPSTREAM_TESTS: dict[str, tuple[str, str]] = {}


_HERE = pathlib.Path(__file__).parent

collect_ignore = [name for name in UNPORTED_UPSTREAM_TESTS if (_HERE / name).exists()]


# Fork: upstream tests (ported verbatim) that fail on UPSTREAM's own tree too.
# node id -> reason. Applied as strict xfail, so the entry turns red the moment
# upstream's fix lands and must then be removed. Each entry has a
# docs/upstream-bugs.md item.
KNOWN_UPSTREAM_FAILURES: dict[str, str] = {
    "tests/test_training_asr.py::test_compile_matches_eager_adapter_updates"
    "[granite_speech-None]": (
        "upstream 17b6dd1d (v0.8.5) fails it on its own tree with mlx 0.32.4: the "
        "compiled ASR training step raises IndexError (docs/upstream-bugs.md item 18)"
    ),
    "tests/test_training_asr.py::test_compile_matches_eager_adapter_updates"
    "[qwen3_asr-None]": (
        "upstream 17b6dd1d (v0.8.5) fails it on its own tree with mlx 0.32.4: the "
        "compiled ASR training step raises IndexError (docs/upstream-bugs.md item 18)"
    ),
    "tests/test_models.py::test_model_contract[nemotron_bolt]": (
        "upstream b8bf04c6/e9af3766 fail it on their own trees: nemotron_h_nano_omni "
        "output_hidden_states disagree with the layers' inputs (docs/upstream-bugs.md "
        "item 11)"
    ),
    "tests/test_models.py::test_model_contract[nemotron_super_vl]": (
        "upstream b8bf04c6/e9af3766 fail it on their own trees: nemotron_h_nano_omni "
        "output_hidden_states disagree with the layers' inputs (docs/upstream-bugs.md "
        "item 11)"
    ),
}


# Fork: upstream tests (kept verbatim) that assert behaviour this fork changes on
# purpose. Node-id pattern (only `*` is a wildcard; brackets are literal) ->
# reason naming the divergence. Strict xfail, so a
# pattern that stops failing (the divergence was retired, or the pattern is too
# broad) turns red and must be narrowed or removed.
FORK_DIVERGENT_UPSTREAM_TESTS: dict[str, str] = {
    "tests/test_speculative.py::test_nemotron_mtp_generation_matches_autoregressive"
    "[0-dtype1-image]": (
        "the fork verifies a nemotron_h draft block with the ordinary layers "
        "(RecurrentStateRollbackMixin); upstream uses kernels that match single-token "
        "decode exactly. In bf16 the block logits differ by one rounding step, which "
        "breaks a tie at token 10. float32 is exact. The stack serves "
        "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit without a drafter (docs/upstream-bugs.md item 10)"
    ),
    **{
        f"tests/test_sampling_defaults.py::test_python_sampling_defaults[{case}-42-*]": (
            "seeded path: the fork's _PositionedTargetSampler also receives min_p "
            "(C26, the full top_p/min_p/top_k chain); upstream asserts the exact "
            "call without it. tests/test_sampling_defaults_fork.py runs the same "
            "seeded cases with the fork's call shape and every other assertion"
        )
        for case in (
            "sampling",
            "gemma",
            "null-overrides",
            "partial-override",
            "override-do-not-sample",
        )
    },
}


def _node_pattern(pattern: str) -> "re.Pattern[str]":
    import re

    return re.compile(".*".join(re.escape(part) for part in pattern.split("*")) + "$")


def pytest_collection_modifyitems(config, items):  # Fork: see the two maps above
    divergent = [
        (_node_pattern(pattern), why)
        for pattern, why in FORK_DIVERGENT_UPSTREAM_TESTS.items()
    ]
    root = pathlib.Path(__file__).resolve().parent.parent
    for item in items:
        nodeid = item.nodeid
        rel = pathlib.Path(item.path).resolve()
        try:
            nodeid = str(rel.relative_to(root)) + nodeid[nodeid.index("::") :]
        except (ValueError, AttributeError):
            pass
        reason = KNOWN_UPSTREAM_FAILURES.get(nodeid)
        if reason is None:
            reason = next(
                (why for pattern, why in divergent if pattern.match(nodeid)), None
            )
        if reason is not None:
            item.add_marker(pytest.mark.xfail(reason=reason, strict=True))


def pytest_report_collectionfinish() -> list[str]:
    """Say out loud what is being skipped, so it cannot rot silently."""
    if not collect_ignore:
        return []
    lines = [
        f"Skipping {len(collect_ignore)} restored upstream test file(s) that "
        "need unported symbols (docs/upstream-gaps.md):"
    ]
    for name in sorted(collect_ignore):
        symbol, _reason = UNPORTED_UPSTREAM_TESTS[name]
        lines.append(f"  - {name}  (needs {symbol})")
    return lines


def pytest_configure(config):  # M58 D5
    _register_fixture_seeding(config)  # P369 round-6 F25
    config.addinivalue_line(
        "markers",
        "requires_stack_registry: opt-in check of the stack's LIVE main_models.yaml against the pinned "
        "fixture (P387): skipped unless MLX_REQUIRE_STACK_REGISTRY=1, which makes a missing registry or "
        "any state other than the fixture / its C177 interim a failure",
    )
