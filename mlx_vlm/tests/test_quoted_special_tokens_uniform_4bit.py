"""C461 scope 5: the audited profile of `Qwen3.8-27B-mlx-uniform-4bit`.

Spec criterion 1 (a)-(g) on the model's REAL tokenizer, chat template and
processor, resolved from the Hugging Face cache exactly the way the fork
resolves ``caslca/Qwen3.8-27B-mlx-uniform-4bit`` (``utils.get_model_path``),
plus its profile key, its adapter and ``recertify_request`` (criterion 2). No
weights are loaded; a missing model directory FAILS the test, naming it.

The checks are V's (``test_quoted_special_tokens.py``): its helpers and oracles
take a model stack, so every V check that applies to this template is run here
on this model's stack (the ``uniform`` fixture). What differs from V is tested
on its own: the template raises on a non-leading system message, where V
renders a system turn, so V's ``late_system_content`` payload field has no
render here; the processor ships its own image / video configs.

"Today" is the shipped encoding: ``prepare_inputs`` on the plain render string
(``str(prompt)``), and, for complete requests, the base revision 4cd6fd40.
"""

import json
from pathlib import Path

import pytest
import test_quoted_special_tokens as base
from test_quoted_special_tokens import base_tree  # noqa: F401  (fixture)

U_REPO = base.U_REPO
U_NAME = "Qwen3.8-27B-mlx-uniform-4bit"
U_REVISION = "6302ea42"
U_TEMPLATE_SHA256 = "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce"


@pytest.fixture(scope="module")
def uniform():
    stack = base._load_stack(U_REPO)
    stack.protected = frozenset(int(i) for i in stack.tok.added_tokens_decoder)
    stack.spellings = {
        tok.content: int(i) for i, tok in stack.tok.added_tokens_decoder.items()
    }
    stack.ordinary = base._independent_ordinary_encoder(stack.tok)
    return stack


def _u_profile():
    from mlx_vlm import prompt_provenance as pp

    profile = getattr(pp, "U_PROFILE", None)
    assert profile is not None, f"no audited profile for {U_NAME}"
    return profile


# ------------------------------------------------- the model under test


def test_the_resolved_model_is_the_audited_revision(uniform):
    """The cache resolves the repo to the audited snapshot and its template is
    the audited file (the one in `.m87-material`)."""
    assert Path(uniform.path).name.startswith(U_REVISION)
    assert Path(uniform.path).parent.parent.name == "models--caslca--" + U_NAME
    assert (
        base._sha256_file(Path(uniform.path) / "chat_template.jinja")
        == U_TEMPLATE_SHA256
    )
    assert type(uniform.proc).__name__ == "Qwen3VLProcessor"


# ------------------------------------------------- scope 2a: the profile key


def test_uniform_4bit_profile_is_keyed_on_its_own_files_and_matches(uniform):
    """2a: the profile is keyed to this model's template text, tokenizer files and
    processor config files + classes; the loaded model matches it, by name and
    by key, and V's key and this one differ in all three parts."""
    from mlx_vlm import prompt_provenance as pp

    profile = _u_profile()
    assert profile in pp.PROFILES
    assert U_NAME in profile.models
    assert profile.template_sha256 == U_TEMPLATE_SHA256
    assert pp.template_fingerprint(uniform.proc.chat_template) == U_TEMPLATE_SHA256
    assert pp.tokenizer_fingerprint(uniform.tok) == profile.tokenizer_sha256
    assert pp.processor_fingerprint(uniform.proc) == profile.processor_sha256
    assert pp._tokenizer_key(uniform.tok).problem is None
    check = pp.check_profile(
        [Path(uniform.path).name, U_NAME],
        uniform.proc.chat_template,
        uniform.tok,
        uniform.proc,
    )
    assert (check.state, check.profile, check.mismatches) == (
        "audited",
        profile.name,
        (),
    )
    for part in ("template_sha256", "tokenizer_sha256", "processor_sha256"):
        assert getattr(profile, part) != getattr(pp.V_PROFILE, part), part
    assert pp.match_profile(uniform.proc.chat_template, uniform.tok, uniform.proc) is (
        profile
    )


def test_v_keeps_its_own_profile_and_the_two_do_not_cross():
    """V's profile and V's encoding are untouched: V matches V's profile only."""
    from mlx_vlm import prompt_provenance as pp

    profile = _u_profile()
    v_stack = base._load_stack(base.V_REPO)
    assert pp.match_profile(v_stack.proc.chat_template, v_stack.tok, v_stack.proc) is (
        pp.V_PROFILE
    )
    assert pp.V_PROFILE.adapter != profile.adapter
    assert pp.V_PROFILE.models == ("Qwen3.8-27B-Fable-Distill-OptiQ-4.5bpw-mixed",)


def _edit_preprocessor_config(name, data):
    if name == "preprocessor_config.json":
        cfg = json.loads(data)
        cfg["c461_probe"] = True
        return json.dumps(cfg).encode()
    return data


@pytest.mark.parametrize(
    "edit, part",
    [
        (base._edit_template, "template"),
        (base._edit_tokenizer_config, "tokenizer files"),
        (_edit_preprocessor_config, "processor"),
    ],
    ids=["template", "tokenizer_files", "processor"],
)
def test_uniform_4bit_with_a_changed_file_logs_an_error_naming_the_part(
    tmp_path, caplog, edit, part
):
    """2a: this model's name with a changed template / tokenizer / processor file
    is `missing` with an ERROR naming the model and the part (today's encoding,
    never a silent fallback)."""
    from mlx_vlm import prompt_provenance as pp

    profile = _u_profile()
    path = base._copy_of(U_REPO, tmp_path, edit)
    assert path.name == U_NAME
    processor = base._load_dir(path)
    with caplog.at_level("ERROR", logger="mlx_vlm.prompt_provenance"):
        state = pp.check_profile_at_load(str(path), processor)
    assert state["state"] == "missing" and state["profile"] == profile.name
    assert part in state["mismatch"], state
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert errors and str(path) in errors[-1].getMessage()
    assert part in errors[-1].getMessage()


def test_load_check_and_health_report_the_uniform_4bit_profile(uniform):
    from mlx_vlm import prompt_provenance as pp

    state = pp.check_profile_at_load(U_REPO, uniform.proc)
    assert state == {"state": "audited", "profile": _u_profile().name, "mismatch": []}


def test_processor_spellings_are_the_non_added_spellings_it_expands(uniform):
    """The processor's string expansion consumes `<|image_pad|>`, `<|video_pad|>`
    (added tokens) and `<|placeholder|>` (not an added token): the profile lists
    exactly the latter."""
    from mlx_vlm import prompt_provenance as pp

    profile = _u_profile()
    added = set(uniform.spellings)
    assert profile.processor_spellings == ("<|placeholder|>",)
    assert not set(profile.processor_spellings) & added
    assert set(pp.processor_media_spellings(uniform.proc)) <= added | set(
        profile.processor_spellings
    )


# ------------------------------------------------- the adapter (template output-site audit)


def _tool_call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def _adapter_shapes():
    """Every branch of the template's output sites (see the implementer report's
    audit); each must re-derive the real render byte for byte."""
    user = base._user

    def assistant(content, **extra):
        return {"role": "assistant", "content": content, **extra}

    image_turn = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Look:"},
            {"type": "image"},
            {"type": "video"},
            {"type": "text", "text": "and"},
            {"type": "image"},
        ],
    }
    calls = [
        _tool_call("read_file", {"path": "/a", "n": 3, "o": {"k": [1, None]}}),
        _tool_call("list_dir", {}),
    ]
    return {
        "single": ([user("hi")], {}),
        "leading_developer_and_systems": (
            [
                {"role": "developer", "content": "  dev  "},
                {"role": "system", "content": ""},
                {"role": "system", "content": [{"type": "text", "text": "sys2"}]},
                user("hi"),
            ],
            {},
        ),
        "system_with_tools": (
            [{"role": "system", "content": "sys"}, user("hi")],
            {"tools": base.CLEAN_TOOLS},
        ),
        "tools_no_system_effort_low": (  # allow-shorthand (a reasoning-effort value)
            [user("hi")],
            {"tools": base.CLEAN_TOOLS, "reasoning_effort": "low"},  # allow-shorthand
        ),
        "effort_medium": ([user("hi")], {"reasoning_effort": "medium"}),
        "effort_high_maps_to_xhigh": (  # allow-shorthand (a reasoning-effort value)
            [user("hi")],
            {"reasoning_effort": "high"},  # allow-shorthand
        ),
        "thinking_off": ([user("hi")], {"enable_thinking": False}),
        "thinking_on": ([user("hi")], {"enable_thinking": True}),
        "no_generation_prompt": ([user("hi"), assistant("yo")], {"_agp": False}),
        "media_with_vision_ids": ([image_turn], {"add_vision_id": True}),
        "media": ([image_turn], {}),
        "tool_calls_with_and_without_content": (
            [
                user("go"),
                assistant("Reading.", tool_calls=calls),
                {"role": "tool", "content": "r1"},
                {"role": "tool", "content": "r2"},
                assistant("", tool_calls=calls[:1]),
                {"role": "tool", "content": "r3"},
                user("thanks"),
            ],
            {"tools": base.CLEAN_TOOLS},
        ),
        "empty_string_arguments": (
            [user("go"), assistant("", tool_calls=[_tool_call("f", "  ")])],
            {},
        ),
        "reasoning_preserved_and_dropped": (
            [
                user("one"),
                assistant("two", reasoning_content="  r1  "),
                user("three"),
                assistant("four", reasoning_content="r2"),
                user("<tool_response>\nx\n</tool_response>"),
            ],
            {"preserve_thinking": False},
        ),
        "reasoning_preserve_true": (
            [user("one"), assistant("two", reasoning_content="r1"), user("three")],
            {"preserve_thinking": True},
        ),
        "tool_first_message": (
            [{"role": "tool", "content": "orphan"}, user("hi")],
            {},
        ),
    }


@pytest.mark.parametrize("name", sorted(_adapter_shapes()))
def test_adapter_re_derives_the_real_render(uniform, name):
    """Scope 2: for every branch of the template, the adapter's segments
    concatenate to the template's own render (annotation keeps provenance only
    when they are byte-equal; otherwise today's path and a warning)."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    messages, kwargs = _adapter_shapes()[name]
    kwargs = dict(kwargs)
    agp = kwargs.pop("_agp", True)
    prompt = get_chat_template(uniform.proc, messages, agp, **kwargs)
    assert pp.has_provenance(prompt), "render carries provenance"
    assert prompt.profile == _u_profile().name


def test_a_non_leading_system_message_raises_as_today(uniform):
    """The one template difference from V: a system / developer message after the
    first non-system message raises in the template (V renders a system turn).
    The served render raises exactly as before, and the adapter refuses the
    shape rather than rendering V's system turn."""
    from mlx_vlm import prompt_provenance as pp
    from mlx_vlm.prompt_utils import get_chat_template

    for late in ("system", "developer"):
        messages = [base._user("hi"), {"role": late, "content": "x"}, base._user("go")]
        with pytest.raises(Exception, match="System message must be at the beginning"):
            uniform.proc.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        with pytest.raises(Exception, match="System message must be at the beginning"):
            get_chat_template(uniform.proc, messages, True)
        adapter = pp._ADAPTERS[_u_profile().adapter]
        with pytest.raises(pp._Unsupported):
            adapter(messages, {}, True, uniform.proc)


# ------------------------------------------------- criterion 1(b): every token x field

U_PAYLOAD_FIELDS = sorted(
    f for f in base._payload_cases() if f != "late_system_content"
)


def _extra_payload_cases():
    def q(t):
        return f"q7 {t} q7"

    return {
        "leading_developer_content": lambda t: (
            [{"role": "developer", "content": q(t)}, base._user("hi")],
            None,
            q(t),
        ),
        "second_leading_system_content": lambda t: (
            [
                {"role": "system", "content": "first"},
                {"role": "system", "content": q(t)},
                base._user("hi"),
            ],
            None,
            q(t),
        ),
        "system_beside_tools": lambda t: (
            [{"role": "system", "content": q(t)}, base._user("hi")],
            base.CLEAN_TOOLS,
            q(t),
        ),
        "second_tool_result": lambda t: (
            [
                base._user("hi"),
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        _tool_call("read_file", {"path": "/a"}),
                        _tool_call("read_file", {"path": "/b"}),
                    ],
                },
                {"role": "tool", "content": "first"},
                {"role": "tool", "content": q(t)},
            ],
            base.CLEAN_TOOLS,
            q(t),
        ),
        "assistant_content_before_a_tool_call": lambda t: (
            [
                base._user("hi"),
                {
                    "role": "assistant",
                    "content": q(t),
                    "tool_calls": [_tool_call("read_file", {"path": "/a"})],
                },
                {"role": "tool", "content": "ok"},
            ],
            base.CLEAN_TOOLS,
            q(t),
        ),
    }


def _cases():
    cases = {f: base._payload_cases()[f] for f in U_PAYLOAD_FIELDS}
    cases.update(_extra_payload_cases())
    return cases


@pytest.mark.parametrize("thinking", [None, False], ids=["thinking_default", "off"])
@pytest.mark.parametrize("field", sorted(_cases()))
def test_quoted_spelling_in_every_payload_field_encodes_as_text(
    uniform, field, thinking
):
    """1(b): every special / added token of this model quoted in this payload
    field (names, keys, values, schemas, reasoning_content and spellings
    completed by template bytes included): the payload's ordinary run is encoded
    by the ordinary encoder whole, carries no protected id, and every id outside
    it equals today's. Both thinking modes."""
    build = _cases()[field]
    kwargs = {} if thinking is None else {"enable_thinking": thinking}
    failures = []
    for spelling in base._all_spellings(uniform):
        messages, tools, value = build(spelling)
        prompt = base._render_hf(uniform, messages, tools=tools, **kwargs)
        problems, _, _ = base._check_payload(uniform, prompt, value)
        if problems:
            failures.append((spelling, problems))
    assert (
        not failures
    ), f"{field}: {len(failures)} spellings fail, first {failures[:3]}"


def test_template_markers_keep_todays_ids_and_positions_before_the_quote(uniform):
    base.test_template_markers_keep_todays_ids_and_positions_before_the_quote(uniform)


def test_ordinary_encoder_never_returns_a_protected_id(uniform):
    base.test_ordinary_encoder_never_returns_a_protected_id(uniform)


def test_matcher_simulation_agrees_with_the_tokenizer(uniform):
    base.test_matcher_simulation_agrees_with_the_tokenizer(uniform)


def test_user_text_wrapped_in_tool_response_tags_is_payload(uniform):
    base.test_user_text_wrapped_in_tool_response_tags_is_payload(uniform)


# ------------------------------------------------- criterion 1(a): clean identity


@pytest.mark.parametrize("thinking", [None, True, False])
@pytest.mark.parametrize("name", sorted(base._clean_text_conversations()))
def test_clean_text_requests_are_byte_identical_to_today(uniform, name, thinking):
    base.test_clean_text_requests_are_byte_identical_to_today(uniform, name, thinking)


def test_clean_image_and_video_requests_are_identical_to_today(uniform):
    base.test_clean_image_and_video_requests_are_identical_to_today(uniform)


def test_unannotated_render_equals_todays_render(uniform):
    base.test_unannotated_render_equals_todays_render(uniform)


def test_batch_of_a_clean_and_an_affected_request(uniform):
    base.test_batch_of_a_clean_and_an_affected_request(uniform)


# ------------------------------------------------- criterion 1(c): replayed tool XML


def test_replayed_tool_call_xml_is_text_and_a_structured_call_is_not(uniform):
    base.test_replayed_tool_call_xml_is_text_and_a_structured_call_is_not(uniform)


def test_apc_and_retention_never_reuse_past_the_first_differing_id(uniform):
    base.test_apc_and_retention_never_reuse_past_the_first_differing_id(uniform)


# ------------------------------------------------- criterion 1(d): media


def test_quoted_image_pad_before_two_real_images(uniform):
    base.test_quoted_image_pad_before_two_real_images(uniform)


def test_quoted_video_pad_before_a_real_video(uniform):
    base.test_quoted_video_pad_before_a_real_video(uniform)


def test_private_use_range_quoted_token_and_real_image_is_served(uniform):
    base.test_private_use_range_quoted_token_and_real_image_is_served(uniform)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"add_special_tokens": False},
        {"add_special_tokens": True},
        {"truncation": True, "max_length": 12},
        {"truncation": True, "max_length": 12, "add_special_tokens": True},
    ],
    ids=["default", "no_special", "special", "truncate", "truncate_special"],
)
def test_affected_media_rows_get_the_text_branchs_length_and_special_handling(
    uniform, kwargs
):
    base.test_affected_media_rows_get_the_text_branchs_length_and_special_handling(
        uniform, kwargs
    )


@pytest.mark.parametrize(
    "option", ["return_offsets_mapping", "return_token_type_ids", "return_length"]
)
def test_a_media_fallback_request_is_exactly_todays_request(
    uniform, caplog, monkeypatch, option
):
    base.test_a_media_fallback_request_is_exactly_todays_request(
        uniform, caplog, monkeypatch, option
    )


# ------------------------------------------------- criterion 1(e): Print </think>


def test_print_think_closer_in_a_replayed_assistant_turn_reaches_the_model(uniform):
    base.test_print_think_closer_in_a_replayed_assistant_turn_reaches_the_model(uniform)


def test_print_think_closer_with_thinking_off_and_preserve_off(uniform):
    """1(e), the other thinking mode and the branch that drops reasoning: the
    replayed `Print </think> exactly.` is visible text and encodes as text."""
    from mlx_vlm.server.request_normalization import _chat_message_to_prompt

    replayed = _chat_message_to_prompt(
        {"role": "assistant", "content": "Print </think> exactly."}
    )
    messages = [base._user("q"), replayed, base._user("again")]
    for kwargs in ({"enable_thinking": False}, {"preserve_thinking": False}):
        prompt = base._render(uniform, messages, **kwargs)
        problems, _, _ = base._check_payload(uniform, prompt, "Print </think> exactly.")
        assert not problems, (kwargs, problems)


def test_retention_replay_keeps_text_after_a_quoted_closer(uniform):
    base.test_retention_replay_keeps_text_after_a_quoted_closer(uniform)


# ------------------------------------------------- criterion 1(f): anchor, APC key


def test_user_turn_anchor_is_the_templates_marker_on_the_served_ids(uniform):
    base.test_user_turn_anchor_is_the_templates_marker_on_the_served_ids(uniform)


def test_media_guard_and_apc_key_see_the_served_ids(uniform):
    base.test_media_guard_and_apc_key_see_the_served_ids(uniform)


# ------------------------------------------------- criterion 1(g): the P10 route line


def test_media_guard_route_line_for_a_real_image_through_prepare_inputs(
    uniform, monkeypatch, capsys
):
    base.test_media_guard_route_line_for_a_real_image_through_prepare_inputs(
        uniform, monkeypatch, capsys
    )


# ------------------------------------------------- scope 2 / 2b on this model


def test_no_per_request_mutation_of_the_shared_tokenizer(uniform):
    base.test_no_per_request_mutation_of_the_shared_tokenizer(uniform)


def test_affected_path_leaves_a_nondefault_shared_tokenizer_state_alone(uniform):
    base.test_affected_path_leaves_a_nondefault_shared_tokenizer_state_alone(uniform)


def test_thinking_format_detection_ignores_a_quoted_foreign_opener(uniform):
    base.test_thinking_format_detection_ignores_a_quoted_foreign_opener(uniform)


def test_asymmetry_flag_ignores_a_quoted_opener(uniform):
    base.test_asymmetry_flag_ignores_a_quoted_opener(uniform)


def test_prompt_inside_thinking_ignores_quoted_markers(uniform):
    base.test_prompt_inside_thinking_ignores_quoted_markers(uniform)


def test_prompt_has_open_thinking_ignores_quoted_markers(uniform):
    base.test_prompt_has_open_thinking_ignores_quoted_markers(uniform)


def test_single_user_marker_family_check_ignores_quoted_markers(uniform):
    base.test_single_user_marker_family_check_ignores_quoted_markers(uniform)


def test_budget_thinking_scan_uses_template_markers(uniform):
    base.test_budget_thinking_scan_uses_template_markers(uniform)


def test_response_generator_budget_uses_template_markers(uniform):
    base.test_response_generator_budget_uses_template_markers(uniform)


def test_compaction_close_keeps_provenance(uniform):
    base.test_compaction_close_keeps_provenance(uniform)


def test_rendered_prompt_survives_slicing_concatenation_and_pickling(uniform):
    base.test_rendered_prompt_survives_slicing_concatenation_and_pickling(uniform)


def test_annotated_render_cost_grows_linearly_with_the_message_count(uniform):
    base.test_annotated_render_cost_grows_linearly_with_the_message_count(uniform)


def test_strip_removes_only_this_models_reasoning_block(uniform):
    base.test_strip_removes_only_this_models_reasoning_block(uniform)


# ------------------------------------------------- complete requests: both revisions


def _endpoint(root, tmp_path, requests, uniform, **options):
    return base._endpoint(
        root, tmp_path, requests, model_dir=str(uniform.path), **options
    )


@pytest.fixture(scope="module")
def served_both_u(base_tree, tmp_path_factory, uniform):  # noqa: F811
    """{name: (4cd6fd40 result, candidate result)} for every identity and
    recertification fixture, served as complete requests by both trees with
    this model's processor."""
    bodies = {**base._identity_fixtures(), **base._recertify_fixtures()}
    names = sorted(bodies)
    requests = [{"model": U_REPO, **bodies[n]} for n in names]
    tmp = tmp_path_factory.mktemp("served-u")
    old = _endpoint(base_tree, tmp, requests, uniform)
    new = _endpoint(base._TREE, tmp, requests, uniform)
    out = {}
    for name, b, c in zip(names, old, new):
        assert b["status"] == 200 and b["ids"], (name, "base", b["error"])
        assert c["status"] == 200 and c["ids"], (name, "candidate", c["error"])
        out[name] = (b, c)
    return out


@pytest.mark.parametrize("name", sorted(base._identity_fixtures()))
def test_clean_complete_requests_get_the_base_revisions_ids(served_both_u, name):
    """1(a): complete clean requests (text, system, reasoning field, a leading
    think block, tools, tool_choice, both thinking modes, effort, images) are
    served with exactly 4cd6fd40's ids."""
    old, new = served_both_u[name]
    assert new["ids"] == old["ids"]


def test_a_quoted_request_is_served_on_the_affected_path(served_both_u, uniform):
    """Complete requests: the quoted `<|im_end|>` is one fewer control id than
    on the base revision, in both thinking modes, and its text reaches the
    model as text."""
    im_end = uniform.spellings["<|im_end|>"]
    for name in ("rc_quote_default", "rc_quote_thinking_off"):
        old, new = served_both_u[name]
        assert new["ids"].count(im_end) == old["ids"].count(im_end) - 1, name
        assert base._contains(new["ids"], uniform.ordinary("say <|im_end|>")), name


# ------------------------------------------------- criterion 2: recertification


@pytest.mark.parametrize("name", sorted(base._recertify_fixtures()))
def test_recertify_request_reproduces_both_revisions_as_served(
    served_both_u, uniform, name
):
    """Criterion 2: recertify_request's today ids are 4cd6fd40's endpoint ids and
    its new ids are the candidate's, for this model, under its profile."""
    from mlx_vlm.prompt_provenance import recertify_request

    report = recertify_request(base._recertify_fixtures()[name], uniform.path)
    old, new = served_both_u[name]
    assert report["today_ids"] == old["ids"]
    assert report["new_ids"] == new["ids"]
    assert report["profile"] == _u_profile().name
    assert report["model"] == U_REPO
    quoted = name.startswith("rc_quote")
    assert report["affected"] is quoted
    assert report["identical"] is (name not in ("rc_foreign_marker",) and not quoted)


# ------------------------------------------------- 1(f) retention through the endpoint


@pytest.mark.parametrize("generator", [False, True], ids=["fallback", "generator"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "nonstream"])
def test_retained_suffix_is_the_next_requests_ids_for_a_generated_closer(
    tmp_path, uniform, stream, generator
):
    """1(f): `Print </think> exactly.` generated with thinking off: the retained
    suffix is the next request's ids at the boundary, and the next id is the
    new user turn's `<|im_start|>`."""
    first_turn = [base._user("Repeat my words")]
    first = {
        "model": U_REPO,
        "messages": first_turn,
        "enable_thinking": False,
        "stream": stream,
    }
    options = {"session": True, "generator": generator}
    (live,) = _endpoint(
        base._TREE,
        tmp_path,
        [first],
        uniform,
        reply=["Print </think> exactly."],
        **options,
    )
    assert live["status"] == 200, live["error"]
    retained = live["retained"]
    assert retained is not None and retained["suffix"], live
    echo = {
        **first,
        "messages": first_turn
        + [{"role": "assistant", "content": live["content"]}, base._user(".")],
    }
    (nxt,) = _endpoint(base._TREE, tmp_path, [echo], uniform, reply=["ok"], **options)
    assert nxt["status"] == 200, nxt["error"]
    boundary, suffix = retained["boundary"], retained["suffix"]
    assert nxt["ids"][:boundary] == live["ids"][:boundary]
    assert nxt["ids"][boundary : boundary + len(suffix)] == suffix
    assert nxt["ids"][boundary + len(suffix)] == uniform.spellings["<|im_start|>"]
    # the echoed content is client text: no control id inside it
    assert base._contains(nxt["ids"], uniform.ordinary(live["content"])), live
