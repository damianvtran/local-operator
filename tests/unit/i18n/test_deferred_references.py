"""No deferred namespace may silently gain a render point.

``catalogues.DEFERRED_NAMESPACES`` takes a namespace OUT of the eager bundle:
its messages reach a client only if that client fetches the namespace's own
route. That is safe exactly while every producer renders the copy IN-PROCESS
and puts a finished string on the wire. The first desktop or relay screen that
starts sending one of these namespaces' keys as an ENVELOPE IDENTITY would
render English on every non-English client until someone noticed — with no
failing test to point at the cause, because the deferred set is what makes the
keys absent from the bundle.

So the reviewed census lives in the repository, not in an MR description:

* ``local_operator/i18n/deferred_wire_inventory.json`` records, per
  deferred namespace, its reason (asserted EQUAL to the dict's, so the two
  cannot drift), the render points a human verified as plain-string consumers
  (path, symbol, note), and the per-file reference count at review time.
* The counts are a RATCHET: they may fall when a render point moves out, and a
  rise or an unlisted file fails. The failure message names both legitimate
  responses — make the namespace eager again (its catalogue returns to the
  bundle), or move the new use to a listed render point — and the third case
  this policy needs: record it as one more verified plain-string consumer.

The counting rule itself lives in ``scripts/i18n/deferred_watch.py`` (one
implementation, so the tool that writes the census and the test that checks it
cannot disagree), and is stated in that module's docstring.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import Any

from local_operator.i18n import catalogues

REPO = Path(__file__).resolve().parents[3]
INVENTORY = REPO / "local_operator" / "i18n" / "deferred_wire_inventory.json"


def _inventory() -> dict[str, Any]:
    """The parsed inventory: a ``note`` string beside the ``namespaces`` map.

    The two value shapes are why this is ``Any`` and not a TypedDict; it is a
    review artifact read by a dev tool, not a runtime contract.
    """
    return json.loads(INVENTORY.read_text(encoding="utf-8"))


def test_the_inventory_names_exactly_the_deferred_namespaces() -> None:
    """The inventory is the policy's other half: same keys, same reasons."""
    inventory = _inventory()["namespaces"]
    assert set(inventory) == set(catalogues.DEFERRED_NAMESPACES), (
        "Every deferred namespace needs a recorded reason and its verified "
        "render points, and the inventory may not keep a namespace that is no "
        "longer deferred: local_operator/i18n/deferred_wire_inventory.json"
    )
    for namespace, reason in catalogues.DEFERRED_NAMESPACES.items():
        assert inventory[namespace]["reason"] == reason, (
            f"{namespace}: the inventory's reason and DEFERRED_NAMESPACES' "
            "reason must be the same text, so neither can rot unnoticed"
        )
        points = inventory[namespace]["render_points"]
        assert points, f"{namespace} has no verified render point recorded"
        for point in points:
            assert (
                point["path"] and point["symbol"] and point["note"]
            ), f"{namespace}: a render point needs path, symbol and note: {point!r}"
            assert (REPO / point["path"]).is_file(), (
                f"{namespace}: render point {point['path']} no longer exists; "
                "re-verify what renders this namespace"
            )


def test_no_deferred_namespace_gained_a_reference(
    i18n_deferred_watch: ModuleType,
) -> None:
    """A new render point for deferred copy fails here, by file and by count."""
    recorded = i18n_deferred_watch.recorded_references(_inventory())
    live = i18n_deferred_watch.census()
    failures = i18n_deferred_watch.new_references(recorded, live)
    assert not failures, (
        "A deferred namespace gained a reference — most likely a new render "
        "point. Either the namespace has gained a render point, in which case "
        "remove it from DEFERRED_NAMESPACES in "
        "local_operator/i18n/catalogues.py (its catalogue returns to the eager "
        "set), or move the new use to an existing listed render point. If the "
        "use is a plain-string consumer like the ones recorded, re-verify it "
        "and refresh the census with "
        "`python scripts/i18n/deferred_watch.py --write`. Failures: " + "; ".join(failures)
    )


def test_bedrock_deferred_copy_remains_resolvable_without_the_eager_bundle(monkeypatch) -> None:
    """Login callbacks and refusal envelopes must not need a client catalogue."""
    import inspect

    from local_operator.i18n import resolve
    from local_operator.i18n.keys import wire_login_bedrock
    from local_operator.i18n.messages import render_resolved
    from local_operator.providers.bedrock.login import _t
    from local_operator.server.routes.auth import _bedrock_keys, _bedrock_refusal

    for locale in ("en", "hi"):
        monkeypatch.setattr(resolve, "resolve_language", lambda: locale)
        bundle = catalogues.wire_bundle(locale)
        # Both namespaces stay fetchable on demand, but no eager client copy
        # is needed to render their text at the process boundary.
        for namespace in ("wire.login.bedrock", "wire.errors.bedrock"):
            assert namespace in catalogues.DEFERRED_NAMESPACES
            assert namespace not in bundle["namespaces"]
        for name, key in inspect.getmembers(wire_login_bedrock, inspect.isfunction):
            if name.startswith("_"):
                continue
            message = key(
                **{
                    arg: "1" if arg == "count" else "fixture"
                    for arg in inspect.signature(key).parameters
                }
            )
            text = _t(message)
            assert text == render_resolved(message)
            assert text and not text.startswith("wire.login.bedrock.")
        response = _bedrock_refusal(
            422, "bedrock_input_invalid", _bedrock_keys().input_invalid(field="region")
        )
        # The desktop contract keys on a MAPPING envelope (``code``/``text``).
        # Starlette annotates ``HTTPException.detail`` as ``str | None`` while
        # this refusal carries a dict, so the payload is observed across that
        # boundary and then asserted to be the mapping the contract names.
        payload: object = getattr(response, "detail")
        assert isinstance(payload, dict), "the refusal envelope is a mapping"
        assert payload["code"] == "bedrock_input_invalid"
        assert payload["text"]
        assert "wire.errors.bedrock" not in str(payload)


def test_sdk_spec_refusals_render_without_the_eager_bundle() -> None:
    """Deferring ``wire.errors.sdk_spec`` (PR #4349) must not cost a translation.

    WHY. The namespace left the eager bundle so hi's eager total fits
    ``EAGER_TOTAL_MAX_BYTES`` again. That is safe only while the refusal is a
    FINISHED sentence rendered in the embedding process: both render points
    (``session/spec.py`` and ``sdk.py``) are driven here in a non-English locale,
    and the raised text must be the locale's catalogue sentence with no catalogue
    key or code attribute left for a client to resolve.
    """
    from local_operator import sdk
    from local_operator.i18n import text
    from local_operator.session.spec import SessionSpec, SessionSpecError

    namespace = "wire.errors.sdk_spec"
    assert namespace in catalogues.DEFERRED_NAMESPACES
    for locale in ("en", "hi"):
        bundle = catalogues.wire_bundle(locale)
        assert namespace not in bundle["namespaces"]
        assert namespace in {entry["namespace"] for entry in bundle["deferred"]}

    hi = catalogues.load_catalogue("hi", namespace)
    guards = {
        # session/spec.py: SessionSpec.__post_init__
        "mcp_ready_timeout_invalid": lambda: SessionSpec(mcp_ready_timeout_s=-1.0),
        # sdk.py: the attach guard, the other recorded render point (no params,
        # so the raised sentence is the catalogue value verbatim)
        "attach_output_unsupported": lambda: sdk._refuse_attach_extras(
            SessionSpec(output_format="json")
        ),
    }
    text.set_active_locale("hi")
    try:
        for key, guard in guards.items():
            try:
                guard()
            except SessionSpecError as error:
                raised = error
            else:  # pragma: no cover - the guard is the subject under test
                raise AssertionError(f"{key} did not refuse")
            assert raised.args == (hi[f"{namespace}.{key}"],)
            assert namespace not in str(raised)
            assert not hasattr(raised, "code")
    finally:
        text.set_active_locale("en")
    assert sdk.SessionSpecError is SessionSpecError


def test_session_host_refusals_render_without_the_eager_bundle(monkeypatch) -> None:
    """The host status is diagnostic; clients receive finished actionable text."""
    from local_operator.i18n import resolve
    from local_operator.session.runtime.launch import (
        RuntimeStartupError,
        SessionHostStartupError,
    )

    namespace = "wire.errors.session_host"
    assert namespace in catalogues.DEFERRED_NAMESPACES
    for locale in resolve.shipped_locales():
        monkeypatch.setenv("LOP_LANG", locale)
        bundle = catalogues.wire_bundle(locale)
        assert namespace not in bundle["namespaces"]
        assert namespace in {entry["namespace"] for entry in bundle["deferred"]}
        messages = catalogues.load_catalogue(locale, namespace)
        assert messages.keys().isdisjoint(bundle["messages"])

        bootstrap = RuntimeStartupError.dead_bootstrap()
        expected = "macos_bootstrap_dead: " + messages[f"{namespace}.dead_bootstrap"]
        assert str(bootstrap) == bootstrap.actionable == expected
        for code in ("unsupported", "refused", "unavailable"):
            refusal = SessionHostStartupError("synthetic", code, "diagnostic only")
            assert refusal.code == code
            assert "diagnostic only" in str(refusal)
            assert refusal.actionable == messages[f"{namespace}.{code}"]


def test_team_integration_consent_renders_without_the_eager_bundle() -> None:
    """Consent cards carry finished strings, not deferred keys a client needs.

    Keep the safety-critical approve/cancel labels in the same locale as the
    question after deferral, without changing the audited catalogue bytes.
    """
    from local_operator.i18n import text
    from local_operator.team_bridge.integrations import AskCopy, ask_question

    namespace = "wire.team_integrations"
    assert namespace in catalogues.DEFERRED_NAMESPACES
    for locale in ("en", "hi"):
        bundle = catalogues.wire_bundle(locale)
        assert namespace not in bundle["namespaces"]
        assert namespace in {entry["namespace"] for entry in bundle["deferred"]}
        messages = catalogues.load_catalogue(locale, namespace)
        text.set_active_locale(locale)
        try:
            question, affirm, decline = ask_question(
                AskCopy(op="mint_token", app_name="Review app", org_name="Review org")
            )
        finally:
            text.set_active_locale("en")
        assert question["question"].startswith(
            messages[f"{namespace}.ask.mint_token.question"]
            .replace("{app_name}", "Review app")
            .replace("{org_name}", "Review org")
        )
        assert affirm == messages[f"{namespace}.option.approve"]
        assert decline == messages[f"{namespace}.option.cancel"]
        assert [option["label"] for option in question["options"]] == [decline, affirm]
        assert namespace not in json.dumps(question)


def test_hub_pull_and_team_subscription_consent_render_without_the_eager_bundle() -> None:
    """Both host-filed cards carry translated questions and choices, not keys."""
    from local_operator.hub_org.consent import ask_question, team_subscription_question
    from local_operator.i18n import text

    namespace = "wire.hub_pull"
    org = "Review org"
    previous_locale = text.active_locale()
    try:
        for locale in ("en", "hi"):
            bundle = catalogues.wire_bundle(locale)
            assert namespace not in bundle["namespaces"]
            assert namespace in {entry["namespace"] for entry in bundle["deferred"]}
            messages = catalogues.load_catalogue(locale, namespace)
            text.set_active_locale(locale)
            pull, affirm = ask_question(
                {"org_name": org, "updates": [{"kind": "team", "name": "Review team"}]}
            )
            subscription = team_subscription_question(org)
            pull_title = messages[f"{namespace}.ask.title"]
            subscription_title = messages[f"{namespace}.team_subscription.ask.title"]
            assert pull["question"].splitlines()[0] == pull_title.replace("{org}", org)
            assert "Review team" in pull["question"]
            assert subscription["question"] == subscription_title.replace("{org}", org)
            decline = {
                "label": messages[f"{namespace}.ask.option.not_now"],
                "description": messages[f"{namespace}.ask.option.not_now.description"],
            }
            for card, key in (
                (pull, "ask.option.update"),
                (subscription, "team_subscription.ask.enable"),
            ):
                assert card["options"] == [
                    {
                        "label": messages[f"{namespace}.{key}"],
                        "description": messages[f"{namespace}.{key}.description"],
                    },
                    decline,
                ]
            assert affirm == pull["options"][0]["label"]
            assert namespace not in json.dumps([pull, subscription])
    finally:
        text.set_active_locale(previous_locale)


def test_providers_connect_renders_without_the_eager_bundle(monkeypatch) -> None:
    """Deferred ``wire.providers.connect`` renders in-process with no bundle entry."""
    from local_operator.i18n import resolve
    from local_operator.model import defaults
    from local_operator.providers import key_check
    from local_operator.providers.registry import get_provider_definition

    namespace = "wire.providers.connect"
    assert namespace in catalogues.DEFERRED_NAMESPACES
    google = get_provider_definition("google")
    assert google is not None

    for locale in ("en", "hi"):
        monkeypatch.setattr(resolve, "resolve_language", lambda loc=locale: loc)
        bundle = catalogues.wire_bundle(locale)
        assert namespace not in bundle["namespaces"]
        assert namespace in {entry["namespace"] for entry in bundle["deferred"]}
        messages = catalogues.load_catalogue(locale, namespace)
        verdict = key_check.classify(google, 401, "")
        assert verdict.reason == messages[f"{namespace}.key_rejected"].replace("{label}", "Google")
        assert namespace not in (verdict.reason or "")
        suggestion = defaults.suggested_model_for("radient")
        assert suggestion is not None
        assert suggestion.name == messages[f"{namespace}.suggested_automatic"]
        assert namespace not in suggestion.name


def test_voice_lock_renders_without_the_eager_bundle() -> None:
    """Deferred ``wire.voice_lock`` renders in-process via settings_io._t with no bundle entry."""
    from local_operator import settings_io
    from local_operator.i18n import text
    from local_operator.i18n.keys import wire_voice_lock

    namespace = "wire.voice_lock"
    assert namespace in catalogues.DEFERRED_NAMESPACES

    previous_locale = text.active_locale()
    try:
        for locale in ("en", "hi"):
            text.set_active_locale(locale)
            bundle = catalogues.wire_bundle(locale)
            assert namespace not in bundle["namespaces"]
            assert namespace in {entry["namespace"] for entry in bundle["deferred"]}
            assert not any(key.startswith(f"{namespace}.") for key in bundle["messages"])
            messages = catalogues.load_catalogue(locale, namespace)
            assert (
                settings_io._t(wire_voice_lock.section_title())
                == messages[f"{namespace}.section.title"]
            )
            assert (
                settings_io._t(wire_voice_lock.mode_label()) == messages[f"{namespace}.mode.label"]
            )
            mode_setting = settings_io.BY_KEY["stt.voice_lock.mode"]
            assert mode_setting.label == messages[f"{namespace}.mode.label"]
            assert mode_setting.help == messages[f"{namespace}.mode.help"]
            assert namespace not in mode_setting.label
            assert namespace not in mode_setting.help
    finally:
        text.set_active_locale(previous_locale)


def test_the_census_catches_one_added_reference(
    i18n_deferred_watch: ModuleType, tmp_path: Path
) -> None:
    """Negative control: the guard fails on a reference the repo does not have.

    PROOF, not decoration: a ratchet that cannot name a violation on a known
    input is indistinguishable from a ratchet that never fires, and this file's
    other tests pass on today's tree either way. The scratch tree carries the
    two shapes a new render point takes — a fresh file importing the key
    module under an alias, and one more call site inside an already-listed
    file — and both must be reported.
    """
    package = tmp_path / "local_operator"
    (package / "harness").mkdir(parents=True)
    clean = package / "harness" / "bridge_copy.py"
    clean.write_text("def render() -> str:\n    return 'text'\n", encoding="utf-8")
    namespaces = ("wire.tool_rows.bridge",)

    baseline = i18n_deferred_watch.census(package, namespaces)
    assert baseline == {namespace: {} for namespace in namespaces}

    # (a) a NEW file renders one of the namespace's keys through an alias
    (package / "harness" / "bridge_extra.py").write_text(
        "from local_operator.i18n.keys import wire_tool_rows_bridge as _k\n\n"
        "def verb() -> str:\n    return _k.verb_running()\n",
        encoding="utf-8",
    )
    after_new_file = i18n_deferred_watch.census(package, namespaces)
    assert after_new_file["wire.tool_rows.bridge"] == {
        "harness/bridge_extra.py": 2
    }, "one import of the key module and one attribute call"
    assert i18n_deferred_watch.new_references(baseline, after_new_file) == [
        "wire.tool_rows.bridge: harness/bridge_extra.py (0 -> 2)"
    ]

    # (b) one more call inside an ALREADY-LISTED file raises that file's count
    clean.write_text(
        "from local_operator.i18n.keys import wire_tool_rows_bridge as _k\n\n"
        "def render() -> str:\n    return _k.verb_running()\n",
        encoding="utf-8",
    )
    after_rise = i18n_deferred_watch.census(package, namespaces)
    assert i18n_deferred_watch.new_references(after_new_file, after_rise) == [
        "wire.tool_rows.bridge: harness/bridge_copy.py (0 -> 2)"
    ]

    # A count that FALLS is not a failure: a render point may move out.
    assert i18n_deferred_watch.new_references(after_rise, baseline) == []


def test_every_deferred_key_call_is_rendered_through_a_wrapper(
    i18n_deferred_watch: ModuleType,
) -> None:
    """The census counts references; this checks what each one DOES.

    A reference that gains an envelope hop still counts exactly once, so the
    ratchet cannot see it. Every deferred key call today sits inside `_t(`,
    `_desc(` or `render(` — the in-process render seam — and that is the
    property to keep: an edit that hands the `Msg` (or its `code`) onward is
    the failure this test names.
    """
    live = i18n_deferred_watch.census()
    violations = i18n_deferred_watch.unwrapped_key_calls(live, i18n_deferred_watch.PACKAGE)
    assert not violations, (
        "A deferred key is called outside a render wrapper. These namespaces "
        "are not in the eager bundle, so a Msg or code leaving the process "
        "renders English on every non-English client: render it with "
        "_t()/_desc()/render(), or return the Msg for the caller to render. "
        "Offenders: " + "; ".join(violations)
    )


def test_the_parent_child_exclusion_counts_each_namespace_separately(
    i18n_deferred_watch: ModuleType, tmp_path: Path
) -> None:
    """`wire.slash` must not be charged for `wire.slash.library`'s keys.

    The two namespaces are both deferred and one is a string prefix of the
    other, so a plain substring count would move the parent's baseline when a
    child render point appears — the wrong file would fail, for the wrong
    reason. This pins the lookahead that keeps them apart.
    """
    package = tmp_path / "local_operator"
    package.mkdir()
    child = package / "child.py"
    parent = package / "parent.py"
    namespaces = ("wire.slash", "wire.slash.library")

    child.write_text(
        "from local_operator.i18n.keys import wire_slash_library as _lib\n\n"
        "def text() -> str:\n    return _lib.help()\n",
        encoding="utf-8",
    )
    parent.write_text(
        "from local_operator.i18n.keys import wire_slash as _slash\n\n"
        "def text() -> str:\n    return _slash.help()\n",
        encoding="utf-8",
    )
    counts = i18n_deferred_watch.census(package, namespaces)
    assert counts["wire.slash.library"] == {"child.py": 2}, "import + call"
    assert counts["wire.slash"] == {"parent.py": 2}, "child.py must not be counted here"


def test_the_wrapper_check_catches_an_envelope_edit(
    i18n_deferred_watch: ModuleType, tmp_path: Path
) -> None:
    """The teeth: a key call edited to hand the Msg onward is reported.

    Both files below compile and count identically as references; only the
    rendered one is acceptable. Without this control the wrapper assertion
    could rot into a test that cannot fail.
    """
    package = tmp_path / "local_operator"
    package.mkdir()
    namespaces = ("wire.tool_rows.bridge",)
    good = package / "good.py"
    bad = package / "bad.py"
    good.write_text(
        "from local_operator.i18n.keys import wire_tool_rows_bridge as _k\n"
        "from local_operator.i18n.text import tr\n\n"
        '_t = tr("wire.tool_rows.bridge")\n\n'
        "def text() -> str:\n    return _t(_k.verb_running())\n",
        encoding="utf-8",
    )
    bad.write_text(
        "from local_operator.i18n.keys import wire_tool_rows_bridge as _k\n\n"
        "def envelope() -> dict:\n    return _k.verb_running().envelope()\n",
        encoding="utf-8",
    )
    references = i18n_deferred_watch.census(package, namespaces)
    problems = i18n_deferred_watch.unwrapped_key_calls(references, package, namespaces)
    assert len(problems) == 1, problems
    assert problems[0].startswith("bad.py:"), problems
    assert "is not inside a render wrapper (envelope)" in problems[0], problems


def test_key_module_counting_requires_identifier_word_boundaries(
    i18n_deferred_watch: ModuleType, tmp_path: Path
) -> None:
    """Unrelated identifiers containing a key module name as a substring do not count.

    Regression for ``wire_settings_default`` in ``session/session.py`` and
    ``test_wire_slash.py`` in comments: raw substring counting mischarged
    ``wire.settings`` and ``wire.slash`` on identifiers that merely contained
    ``wire_settings`` / ``wire_slash`` as a prefix or suffix.
    """
    package = tmp_path / "local_operator"
    package.mkdir()
    unrelated = package / "unrelated.py"
    unrelated.write_text(
        "# see tests/unit/i18n/test_wire_slash.py\n"
        "def check() -> bool:\n"
        "    wire_settings_default = True\n"
        "    return wire_settings_default\n",
        encoding="utf-8",
    )
    real = package / "real.py"
    real.write_text(
        "from local_operator.i18n.keys import wire_settings\n\n"
        "def label() -> str:\n"
        "    return wire_settings.title()\n",
        encoding="utf-8",
    )
    namespaces = ("wire.settings", "wire.slash")
    counts = i18n_deferred_watch.census(package, namespaces)
    assert counts["wire.slash"] == {}, "substring in test_wire_slash.py must not count"
    assert counts["wire.settings"] == {
        "real.py": 2
    }, "only exact wire_settings identifiers count, not wire_settings_default"
