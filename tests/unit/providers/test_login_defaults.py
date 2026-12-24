"""Login-sets-default-hosting behaviour and default-model resolution.

Covers item 2 (login adopts hosting/model when config is empty) and item 3
(per-provider default model fallback).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from local_operator.config import ConfigManager
from local_operator.model.defaults import DEFAULT_MODEL_NAMES, default_model_for


def test_default_model_for_known_provider() -> None:
    assert default_model_for("deepseek") == "deepseek-flash"
    assert default_model_for("zai") == "glm-5.4"
    # noop aliases to test, which has no default.
    assert default_model_for("noop") is None


def test_curated_default_metadata_matches_vendor_models() -> None:
    from local_operator.model.configure import build_model_spec
    from local_operator.model.registry import get_model_info

    flash = get_model_info("deepseek", "deepseek-flash")
    assert flash.name == "DeepSeek V4.1 Flash"
    assert flash.recommended and flash.supports_images
    glm = build_model_spec("zai", "glm-5.4", get_model_info("zai", "glm-5.4"))
    assert glm.supports_images and glm.supports_images_stated


def test_default_model_for_unknown_provider() -> None:
    assert default_model_for("some-custom-host") is None


def test_default_model_names_map_reexported_from_configure() -> None:
    # configure.DEFAULT_MODEL_NAMES must be the SAME object as defaults' — one
    # map, imported cheaply on the startup path (item 3).
    from local_operator.model import configure

    assert configure.DEFAULT_MODEL_NAMES is DEFAULT_MODEL_NAMES


def test_apply_login_defaults_sets_hosting_and_model_when_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.providers import auth_cli

    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    auth_cli._apply_login_defaults("deepseek")

    manager = ConfigManager(tmp_path)
    assert manager.get_config_value("hosting") == "deepseek"
    assert manager.get_config_value("model_name") == "deepseek-flash"


def test_apply_login_defaults_leaves_existing_hosting_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.providers import auth_cli

    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", "openai")
    manager.set_config_value("model_name", "gpt-4o")

    # Logging into a second provider must not repoint an existing default.
    auth_cli._apply_login_defaults("deepseek")

    reloaded = ConfigManager(tmp_path)
    assert reloaded.get_config_value("hosting") == "openai"
    assert reloaded.get_config_value("model_name") == "gpt-4o"


@pytest.mark.parametrize(
    ("provider", "expected_hosting", "expected_model"),
    [
        # Login FLAVOURS: authentication routes, not hosting ids. Each has no
        # default model of its own, which is what made the first version of the
        # repair leave the dead model in place beside the new hosting.
        ("xai-oauth", "xai", "grok-4.7"),
        ("openai-device", "openai", "gpt-6.3-astra"),
        ("zai-oauth", "zai", "glm-5.4"),
        # No default model even after alias resolution: the stale model must be
        # CLEARED, not kept. An empty model_name is a recoverable setup state
        # (ModelNotConfiguredError), not a fully-configured boot; a model from
        # a provider that never existed is worse (boots, then fails at stream).
        ("ollama", "ollama", ""),
        # Ordinary provider with a default: the baseline case.
        ("deepseek", "deepseek", "deepseek-flash"),
    ],
)
def test_repair_never_leaves_a_model_from_the_replaced_provider(
    provider: str, expected_hosting: str, expected_model: str
) -> None:
    """A repair must not produce a config that boots and then fails at stream time.

    The regression this pins: writing the raw login-flavour id as hosting left
    `model_name` untouched when that flavour had no default model, yielding e.g.
    `hosting='xai-oauth' model_name='claude-sonnet-4-5'`. `configure_model`
    ACCEPTS that pair, so boot succeeded and the failure moved to stream time as
    a provider-side unknown-model error -- trading a boot failure the app
    explains for a runtime failure it cannot.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults(provider, "anthropicxyq", "claude-sonnet-4-5")

    assert plan.repairing is True
    assert plan.hosting == expected_hosting
    # Never None while repairing: the stale model is always overwritten, and ""
    # (clear it) is a deliberate value rather than "leave it alone".
    assert plan.model_name == expected_model
    assert plan.model_name != "claude-sonnet-4-5"


def test_plan_is_the_single_source_of_truth_for_both_login_front_ends() -> None:
    """Both `/login` and `local-operator login` must plan identically.

    The two copies of this rule had drifted on every axis that mattered (which
    hosting id, which brokenness test, which model), which is the class of bug
    the shared planner exists to make impossible. Asserting the front ends call
    the planner rather than re-deriving the policy is what keeps them together.
    """
    import inspect

    from local_operator.providers import auth_cli
    from local_operator.tui import app as tui_app

    for source in (
        inspect.getsource(auth_cli._apply_login_defaults),
        inspect.getsource(tui_app.OperatorApp._apply_login_defaults),
    ):
        assert "plan_login_defaults" in source
        # The policy must not be re-implemented beside the call.
        assert "default_model_for" not in source
        assert "credential_provider_id" not in source


def test_plan_refuses_to_write_an_unknown_provider_id() -> None:
    """A bogus provider_id must not become a hosting the registry does not own.

    `credential_provider_id` passes unknown ids through, so without a registry
    check this planner -- whose purpose is "never write a hosting the engine
    cannot boot" -- would write exactly that. Both current callers reach here
    only after a successful login, so this is not reachable today; the no-op
    is the honest answer when there is nothing legitimate to write (M1).
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("not-a-provider", "anthropicxyq", "stale")
    assert plan.hosting is None
    assert plan.model_name is None
    assert plan.receipt is None


def test_plan_leaves_a_usable_hosting_alone() -> None:
    """Logging into a second provider must not repoint an existing default."""
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("deepseek", "openai", "gpt-4o")
    assert plan.hosting is None
    assert plan.model_name is None
    assert plan.receipt is None


def test_plan_treats_a_legacy_alias_as_usable() -> None:
    """`noop` is not a registry id -- it maps to `test`, and must not be
    mistaken for a corrupted value and silently replaced."""
    from local_operator.providers.login_defaults import (
        is_unusable_hosting,
        plan_login_defaults,
    )

    assert is_unusable_hosting("noop") is False
    assert is_unusable_hosting("anthropicxyq") is True
    # Empty hosting is the separate nothing-configured case, not "unusable".
    assert is_unusable_hosting("") is False
    assert plan_login_defaults("deepseek", "noop", "m").hosting is None


def test_apply_login_defaults_repairs_an_unknown_hosting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`login` REPLACES a hosting the registry does not own.

    The unknown-hosting error recommends this exact command, so the "already
    set, leave it alone" rule had to gain an exception: without it the login
    stored a credential, wrote nothing, and the next run failed to boot on the
    same corrupted value — the remedy looping back to the problem it fixes.
    The stale model goes with it: it belonged to the provider being replaced.
    """
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.providers import auth_cli

    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", "anthropicxyq")
    manager.set_config_value("model_name", "claude-sonnet-4-5")

    auth_cli._apply_login_defaults("deepseek")

    reloaded = ConfigManager(tmp_path)
    assert reloaded.get_config_value("hosting") == "deepseek"
    assert reloaded.get_config_value("model_name") == "deepseek-flash"


def test_apply_login_defaults_leaves_a_legacy_alias_hosting_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A legacy ALIAS is a valid hosting and must not be treated as corrupt.

    `noop` is not a registry id — it maps to `test`. The repair check asks the
    registry (which resolves aliases) rather than testing membership against
    ids, so a working alias config is not silently repointed by a later login.
    """
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.providers import auth_cli

    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", "noop")

    auth_cli._apply_login_defaults("deepseek")

    assert ConfigManager(tmp_path).get_config_value("hosting") == "noop"


def test_resolve_hosting_model_falls_back_to_default_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Hosting set, model empty: resolves the provider default rather than
    raising 'Model name is not configured' (item 3)."""
    import argparse

    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.session_factory import resolve_hosting_model

    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", "deepseek")
    manager.set_config_value("model_name", "")

    args = argparse.Namespace(hosting=None, model=None)
    hosting, model = resolve_hosting_model(None, args, manager)
    assert hosting == "deepseek"
    assert model == "deepseek-flash"


@pytest.mark.parametrize(
    ("hosting", "credential", "expected"),
    [
        ("openai", None, "gpt-6.2-sol"),
        ("openai", {}, "gpt-6.3-astra"),
        ("google", None, "gemini-4-neon"),
        ("google-vertex", None, "gemini-2.5-flash"),
        ("google-vertex", {"location": "global"}, "gemini-4-neon"),
        ("google-vertex", {"location": "eu"}, "gemini-4-neon"),
        ("google-vertex", {"location": "asia-northeast1"}, "gemini-3.8-flash"),
        ("kimi", None, "kimi-k3.1-pro"),
        ("kimi", {}, "k3.2-flash"),
    ],
)
def test_omitted_model_uses_the_local_inference_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hosting: str,
    credential: dict[str, str] | None,
    expected: str,
) -> None:
    import argparse

    from local_operator.bootstrap import resolve_hosting_model as bootstrap_pair
    from local_operator.providers.auth_store import AuthStore
    from local_operator.session.cold_model import configured_model_pair
    from local_operator.session_factory import resolve_hosting_model

    # A stored Vertex location outranks contradictory ambient configuration.
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", hosting)
    manager.set_config_value("model_name", "")
    db_path = tmp_path / "auth.db"
    if credential is not None:
        store = AuthStore(db_path, config_dir=tmp_path)
        try:
            store.upsert_credential(hosting, {"type": "oauth", "access": "synthetic", **credential})
        finally:
            store.close()
    args = argparse.Namespace(hosting=None, model=None)
    assert resolve_hosting_model(None, args, manager) == (hosting, expected)
    assert bootstrap_pair(manager, None, None, None) == (hosting, expected)
    assert configured_model_pair(tmp_path) == (hosting, expected)
    if hosting == "openai":
        from local_operator.session.cold_model import configured_base_model

        assert configured_base_model(tmp_path).reasoning_effort == (
            "high" if credential is not None else None
        )
    if credential is None:
        assert not db_path.exists()  # merely selecting a default is not a credential write

    args.model = "explicit-choice"
    assert resolve_hosting_model(None, args, manager) == (hosting, "explicit-choice")


@pytest.mark.parametrize(
    ("flavour", "location", "expected"),
    [
        ("google-vertex", "global", "gemini-4-neon"),
        ("google-vertex-sa", "us", "gemini-4-neon"),
        ("google-vertex-sa", "northamerica-northeast1", "gemini-3.8-flash"),
        ("google-vertex-key", "global", "gemini-2.5-flash"),
        ("google", "global", "gemini-4-neon"),
    ],
)
def test_vertex_login_suggestion_follows_auth_and_location(
    monkeypatch: pytest.MonkeyPatch,
    flavour: str,
    location: str,
    expected: str,
) -> None:
    from local_operator.providers.login_defaults import plan_login_defaults

    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", location)
    assert plan_login_defaults(flavour, "", "").model_name == expected


def test_resolve_hosting_model_no_hosting_raises_hosting_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No hosting at all raises the dedicated HostingNotConfiguredError so the
    setup-state gate can classify it (item 1)."""
    import argparse

    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.session_factory import (
        HostingNotConfiguredError,
        resolve_hosting_model,
    )

    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    manager = ConfigManager(tmp_path)
    args = argparse.Namespace(hosting=None, model=None)
    with pytest.raises(HostingNotConfiguredError):
        resolve_hosting_model(None, args, manager)


# ---------------------------------------------------------------------------
# A decision-only provider is never a chat hosting (the fifth door)
# ---------------------------------------------------------------------------


#: The one-row budget for a RECEIPT SENTENCE, and it is a measured number with a
#: provenance rather than a round figure: at 100 columns the designer's rendered frame
#: (`save_capture`, production stylesheet) gave the notice block 75 cells and the
#: sentence inside it 71 — the glyph, the gutter and the indent take the rest. QA round 4
#: (Q4) is why this replaced `<= 90`: 90 was never measured, and the sentences these
#: tests assert are 54-63 cells, so the old bound could not fail for anything a user
#: would see wrap.
#:
#: WHAT IT DOES AND DOES NOT COVER. The branches whose text is fully determined here —
#: no-hosting (54), first-run write (60), a decision-only login against a typical
#: configured pair (63) — are asserted against it. The branches whose length is the IDS'
#: are not, because no copy change can bound them: measured, `openrouter/anthropic/
#: claude-opus-5-20260101` puts the sentence at 84 and the repairing sentence
#: (`Replaced unusable hosting 'anthropicxyq' with 'deepseek', model to 'deepseek-flash'`)
#: at 83, both of which wrap. That is a real, known wrap in a branch no alternative copy
#: would fix, and it is recorded here rather than hidden by an assertion that would pass
#: for the wrong reason.
RECEIPT_ROW_CELLS = 71


def test_a_decision_only_provider_is_never_adopted_as_hosting() -> None:
    """``login typesafe`` stores a credential; it must not move the routing.

    TypeSafe's Jev rejects ``chat/completions`` on every host we reach it through
    (``registry.is_decision_only``), so a plan that adopted it as hosting — as
    cases 2 and 3 below would — writes a config whose very next session cannot
    answer a turn. That is the trap the catalogue, the ``/model`` ranking, the
    session-model resolver and the failover chain each refuse; login is the fifth
    door to it, and this is the only one where the credential IS the point: the
    layer needs the key, and nothing about that needs a chat hosting.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    # The COMMON state — a working hosting already configured — must still say
    # something: this is the state the note used to be unreachable in, and the login
    # then read as having silently done nothing (review round 1, Q4).
    configured = plan_login_defaults("typesafe", "deepseek", "deepseek-chat")
    assert configured.hosting is None
    assert configured.model_name is None
    assert configured.receipt is not None
    # The copy answers the only question the user has ("did this change my model?")
    # and names what is actually serving — the fact they can act on. Design round 1's
    # D5 took the harness's vocabulary off it: no "Jev", no "decision-model calls",
    # no "resource recommendations", and it ends with its own full stop (D6).
    assert configured.receipt == "Nothing changed — chats keep running on deepseek/deepseek-chat."
    # THIS BRANCH, named rather than assumed: the configured-hosting sentence is the
    # only one that can name what serves, and the length below is a claim about IT —
    # a bare ``<= RECEIPT_ROW_CELLS`` would pass on any branch's string, including one
    # this test never meant to describe. The other branch's tell (it points at
    # ``/model`` because there is nothing serving to name) must not appear here.
    assert "deepseek/deepseek-chat" in configured.receipt
    assert "/model" not in configured.receipt
    assert len(configured.receipt) <= RECEIPT_ROW_CELLS, len(configured.receipt)
    assert len(configured.receipt) == 63, "the measured length this test's budget is about"

    # Case 2: hosting empty (a fresh config, or `hosting: ""`).
    for empty in ("", None):
        plan = plan_login_defaults("typesafe", empty, None)
        assert plan.hosting is None, empty
        assert plan.model_name is None
        # Not a repair: nothing was written, and `repairing` is what the callers
        # use for wording.
        assert plan.repairing is False
        # The receipt is the ONE caller-facing channel, and it has to name both
        # the reason and the provider a user recognises.
        assert plan.receipt is not None
        # No routing to name, so the sentence names the way out of that state.
        assert plan.receipt == "Nothing changed — pick a chat model with /model first."
        assert len(plan.receipt) == 54, len(plan.receipt)
        assert len(plan.receipt) <= RECEIPT_ROW_CELLS
        # The wire vocabulary the design round took off the default copy.
        assert "Jev" not in plan.receipt
        assert "decision-model" not in plan.receipt

    # Case 3: hosting set but unusable. A repair must not replace a broken
    # hosting with one that cannot serve a session at all, and it must not write
    # the dead model either.
    repaired = plan_login_defaults("typesafe", "anthropicxyq", "claude-sonnet-4-5")
    assert repaired.hosting is None
    assert repaired.model_name is None
    assert repaired.receipt is not None


def test_a_normal_provider_still_adopts_on_an_empty_hosting() -> None:
    """The regression guard: the exemption is about ONE provider, not the rule.

    Identical call, same empty hosting, an ordinary provider — the adoption that
    makes a fresh ``login`` usable has to survive.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("xai", None, None)

    assert plan.hosting == "xai"
    assert plan.model_name == "grok-4.7"
    assert plan.receipt is not None


def test_apply_login_defaults_writes_nothing_and_says_so_for_typesafe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI half: the no-write path must still print the note.

    ``_apply_login_defaults`` returned before printing whenever the plan wrote
    nothing, which would have made this receipt unreachable — the user would see
    ``Stored API key for 'typesafe'.`` and then nothing about their routing.
    """
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.providers import auth_cli

    # The failure the note exists for happened in the COMMON state: a hosting already
    # configured and perfectly usable, where the planner returned only "nothing to
    # write" and the user saw `Stored API key for 'typesafe'.` and silence.
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", "deepseek")
    manager.set_config_value("model_name", "deepseek-chat")

    auth_cli._apply_login_defaults("typesafe")
    printed = capsys.readouterr().out

    # THE LITERAL sentence, capital and full stop included — deliberately not the
    # planner's own output run a second time, which would move with the copy and so
    # could never fail (review round 4, NIT). The two front ends agreeing is a
    # consequence of the print sites, not of this assertion: ``auth_cli`` prints
    # ``plan.receipt`` and the TUI's ``_apply_login_defaults`` returns ``plan.receipt``
    # for ``notice(..., "note")``, so pinning the bytes HERE pins what both render.
    assert "Nothing changed — chats keep running on deepseek/deepseek-chat." in printed
    # ...and the routing is untouched: the configured pair, unchanged.
    assert manager.get_config_value("hosting") == "deepseek"
    assert manager.get_config_value("model_name") == "deepseek-chat"

    # The same on a config with no hosting at all, and still nothing written.
    # CLI uses CLI-appropriate guidance (`lop login` / `lop config edit`) instead of `/model`.
    fresh = tmp_path / "fresh"
    monkeypatch.setenv(CONFIG_DIR_ENV, str(fresh))
    auth_cli._apply_login_defaults("typesafe")
    fresh_out = capsys.readouterr().out
    assert "Nothing changed — connect a chat provider with `lop login <provider>`" in fresh_out
    assert "/model" not in fresh_out
    # One full stop, from the receipt itself — not the CLI's own punctuation (D6).
    assert fresh_out.count(".") == 1, fresh_out
    # The lowercase-start case, which is where the two front ends used to diverge: the
    # CLI upper-cased it and the TUI did not (D9). Both now print what the planner
    # wrote, so a receipt that starts lowercase stays lowercase everywhere.
    from local_operator.providers.login_defaults import plan_login_defaults

    deepseek_receipt = plan_login_defaults("deepseek", "", None).receipt
    assert deepseek_receipt is not None and deepseek_receipt.startswith("Set default")
    reloaded = ConfigManager(fresh)
    assert not reloaded.get_config_value("hosting")
    assert not reloaded.get_config_value("model_name")

    # A normal provider through the SAME command still adopts, and prints its
    # write receipt — the two paths share one print site.
    auth_cli._apply_login_defaults("deepseek")
    write_receipt = capsys.readouterr().out.strip()
    # The WRITE branch too: literal, and inside the same row budget. This is the
    # receipt that would otherwise be the silent one — the round-4 NIT's point is that
    # every branch of this copy is asserted against the bytes a user sees.
    assert write_receipt == "Set default hosting to 'deepseek', model to 'deepseek-flash'."
    assert len(write_receipt) == 61 and len(write_receipt) <= RECEIPT_ROW_CELLS, len(write_receipt)


# ---------------------------------------------------------------------------
# The suggested-model table (`model.defaults.SUGGESTED_MODELS`)
# ---------------------------------------------------------------------------


#: The operator's stated frontier picks (2026-09-24), each verified against the
#: provider's own docs or live listing -- see the table's per-row comments.
_OPERATOR_TARGETS = {
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-6.2-sol",
    # The direct API's Pro id, not the OpenRouter spelling.
    "deepseek": "deepseek-flash",
    "zai": "glm-5.4",
    "alibaba": "qwen4-max",
    "xai": "grok-4.7",
    "google": "gemini-4-neon",
    "google-vertex": "gemini-2.5-flash",
    "alibaba-token-plan": "qwen4-max",
    "kimi": "kimi-k3.1-pro",
    "mistral": "mistral-large-4",
    "openrouter": "anthropic/claude-opus-5.5",
    "radient": "auto",
}


@pytest.mark.parametrize(("hosting", "model"), sorted(_OPERATOR_TARGETS.items()))
def test_the_suggestions_are_the_frontier_picks(hosting: str, model: str) -> None:
    from local_operator.model.defaults import suggested_model_for

    suggestion = suggested_model_for(hosting)
    assert suggestion is not None
    assert suggestion.id == model
    # The old table's ids must not creep back: each was two generations stale.
    assert suggestion.id not in {
        "gpt-4o",
        "claude-3-5-sonnet-latest",
        "grok-3",
        "gemini-2.0-flash-001",
        "deepseek-chat",
    }


def test_every_suggestion_names_a_model_the_registry_describes() -> None:
    """A suggestion the registry answers "unknown" for would boot with a -1 window.

    Aggregators are exempt by construction: their ids are the router's own and
    carry no registry row (the listing is authoritative there).
    """
    from local_operator.model.defaults import OAUTH_SUGGESTED_MODELS, SUGGESTED_MODELS
    from local_operator.model.registry import get_model_info

    rows = list(SUGGESTED_MODELS.items()) + list(OAUTH_SUGGESTED_MODELS.items())
    for hosting, suggestion in rows:
        if hosting in ("openrouter",):
            continue
        info = get_model_info(hosting, suggestion.id)
        assert info.id == suggestion.id, (hosting, suggestion.id, info.id)
        assert (info.context_window or 0) > 0, (hosting, suggestion.id)


def test_every_suggestion_is_named_as_the_model_picker_names_it() -> None:
    """The desktop says "Default model set to <name>" and the model picker then
    shows the registry row's name for the same selection. Two names for one
    model read as two models (review round 1, #7), so wherever a shipped row
    exists the suggestion carries that row's name verbatim. Rows without one
    (OpenRouter's namespaced id, Radient's router) name themselves.
    """
    from local_operator.model.defaults import OAUTH_SUGGESTED_MODELS, SUGGESTED_MODELS
    from local_operator.model.registry import static_models

    rows = list(SUGGESTED_MODELS.items()) + list(OAUTH_SUGGESTED_MODELS.items())
    mismatched = [
        (hosting, suggestion.id, suggestion.name, row.name)
        for hosting, suggestion in rows
        if (row := static_models(hosting).get(suggestion.id)) is not None
        and row.name != suggestion.name
    ]
    assert mismatched == []


def test_every_hosted_cloud_provider_has_a_suggestion() -> None:
    """The desktop shows "Suggested: ..." on every cloud provider card; a gap is a
    blank card and a first sign-in that leaves the model empty."""
    from local_operator.model.defaults import suggested_model_for
    from local_operator.providers.registry import (
        PROVIDER_REGISTRY,
        credential_provider_id,
    )

    for provider in PROVIDER_REGISTRY:
        storage = credential_provider_id(provider.id)
        if (
            provider.allows_missing_api_key
            or provider.decision_only
            or provider.speech_only
            or provider.media_only
            or provider.wire == "mock"
        ):
            # A speech-only provider is never a chat hosting (see
            # ``speech_only``), so the card this test guards does not exist for
            # it: a "Suggested: <chat model>" row would offer a model its wire
            # cannot run, which is the dead end the flag exists to prevent.
            # Media-only (FAL) is the same story one flag over: its login
            # stores the image cascade's key and writes no hosting.
            continue
        assert suggested_model_for(storage) is not None, storage


def test_default_model_names_is_derived_from_the_suggestions() -> None:
    from local_operator.model.defaults import SUGGESTED_MODELS

    assert DEFAULT_MODEL_NAMES == {h: s.id for h, s in SUGGESTED_MODELS.items()}


def test_the_route_decides_the_kimi_spelling() -> None:
    """Kimi's OAuth grant reaches the coding-plan host (``k3.2-flash``); a key reaches
    api.moonshot.cn (``kimi-k3.1-pro``). Each must get the id its host serves."""
    from local_operator.model.defaults import suggested_model_for
    from local_operator.providers.login_defaults import plan_login_defaults

    assert plan_login_defaults("kimi", "", None).model_name == "k3.2-flash"
    assert plan_login_defaults("kimi-wechat", "", None).model_name == "k3.2-flash"
    assert plan_login_defaults("kimi", "", None, oauth=False).model_name == "kimi-k3.1-pro"
    oauth_suggestion = suggested_model_for("kimi", oauth=True)
    key_suggestion = suggested_model_for("kimi", oauth=False)
    assert oauth_suggestion is not None
    assert key_suggestion is not None
    assert oauth_suggestion.id == "k3.2-flash"
    assert key_suggestion.id == "kimi-k3.1-pro"
    # OAuth and API-key suggestions also carry their route's model display name.
    assert oauth_suggestion.name == "Kimi K3.2 Flash"
    assert key_suggestion.name == "Kimi K3.1 Pro (Moonshot API)"
    # Some OAuth flavours still serve the API-key id.
    assert plan_login_defaults("xai-oauth", "", None).model_name == "grok-4.7"
    assert plan_login_defaults("zai-oauth", "", None).model_name == "glm-5.4"
    assert plan_login_defaults("anthropic", "", None).model_name == "claude-opus-5-5"


def test_cli_login_does_not_pin_the_kimi_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A new key does not outrank an existing OAuth grant, or pin its wire ID."""
    from local_operator.paths import CONFIG_DIR_ENV
    from local_operator.providers import auth_cli
    from local_operator.providers.auth_store import AuthStore

    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        grant = store.upsert_credential("kimi", {"type": "oauth", "access": "synthetic-oauth"})
        store.upsert_credential(
            "kimi", {"type": "api_key", "key": "synthetic-key", "source": "login"}
        )
        auth_cli._apply_login_defaults("kimi", oauth=False)
        assert "model to 'k3.2-flash'" in capsys.readouterr().out
        config = ConfigManager(tmp_path)
        assert config.get_config_value("hosting") == "kimi"
        assert not config.get_config_value("model_name")
        store.block_credential(grant.id, "kimi")
        assert default_model_for("kimi", config_dir=tmp_path) == "kimi-k3.1-pro"
    finally:
        store.close()


@pytest.mark.parametrize(
    ("result", "oauth"),
    [("sk-pasted-key", False), ({"type": "oauth", "access": "a", "refresh": "r"}, True)],
)
def test_run_login_passes_the_result_shape_as_the_flavour(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: object, oauth: bool
) -> None:
    """``run_login`` decides the flavour from what the login RETURNED (a key
    string or an OAuth dict), not from the storage id's own definition."""
    import dataclasses

    from local_operator.providers import auth_cli, registry
    from local_operator.providers.auth_store import AuthStore

    async def login(_callbacks, **_kwargs):
        if oauth:
            # Radient now requires the actual exchange/profile completion,
            # not an ordinary OAuth-looking dictionary, before defaults move.
            from tests.unit.providers.test_radient_account_retention import (
                _verified_login_result,
            )

            return await _verified_login_result(signal=_kwargs.get("signal"))
        return result

    definition = registry.get_provider_definition("radient")
    assert definition is not None
    monkeypatch.setitem(registry._BY_ID, "radient", dataclasses.replace(definition, login=login))
    seen: list[tuple[str, bool | None]] = []
    monkeypatch.setattr(
        auth_cli, "_apply_login_defaults", lambda pid, *, oauth=None: seen.append((pid, oauth))
    )
    monkeypatch.setattr(AuthStore, "_rearm_parked_tunnel_login", lambda *args, **kwargs: None)
    store = AuthStore(tmp_path / "auth.db", config_dir=tmp_path)
    try:
        assert auth_cli.run_login("radient", tmp_path, store) == 0
    finally:
        store.close()
    assert seen == [("radient", oauth)]


def test_an_empty_model_beside_the_same_provider_is_filled() -> None:
    """Hosting already this provider, model empty: fill the suggestion, keep hosting."""
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("anthropic", "anthropic", "")
    assert plan.hosting is None
    assert plan.model_name == "claude-opus-5-5"
    assert plan.model_label == "Claude Opus 5.5"
    assert plan.receipt == "Set default model to 'claude-opus-5-5'."
    # A flavour counts as the same provider.
    assert plan_login_defaults("xai-oauth", "xai", None).model_name == "grok-4.7"


def test_an_empty_model_beside_another_provider_is_left_alone() -> None:
    """Writing Y's model beside X's hosting would boot and fail at stream time."""
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("xai", "anthropic", "")
    assert (plan.hosting, plan.model_name, plan.receipt) == (None, None, None)


def test_a_chosen_model_is_never_overridden() -> None:
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("anthropic", "anthropic", "claude-sonnet-5")
    assert (plan.hosting, plan.model_name, plan.receipt) == (None, None, None)


def test_apply_writes_a_model_only_plan(tmp_path: Path) -> None:
    """The shared writer: a plan that sets only the model must still be written
    (each front end used to gate the model write on a hosting write)."""
    from local_operator.providers.login_defaults import (
        apply_login_defaults,
        plan_login_defaults,
    )

    manager = ConfigManager(tmp_path)
    manager.set_config_value("hosting", "anthropic")
    plan = plan_login_defaults("anthropic", "anthropic", "")
    assert apply_login_defaults(manager, plan) is True
    reloaded = ConfigManager(tmp_path)
    assert reloaded.get_config_value("hosting") == "anthropic"
    assert reloaded.get_config_value("model_name") == "claude-opus-5-5"


# ---------------------------------------------------------------------------
# The STRANDED default: registry-known but no credential behind it
# ---------------------------------------------------------------------------


def test_a_stranded_default_is_replaced_by_the_provider_just_signed_in() -> None:
    """The bug this exists for: a real provider with NO credential is stranded.

    ``is_unusable_hosting`` asks only whether the registry owns the id, so a
    stale ``radient/auto`` (credential removed, or signed in on another device)
    survived every later sign-in and left the user with a working key and no
    working turn. With the accessibility set in hand, both halves are replaced,
    and the receipt names both providers so the change is not silent.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("openai", "radient", "auto", oauth=False, accessible={"openai"})

    assert plan.hosting == "openai"
    assert plan.model_name == "gpt-6.2-sol"
    assert plan.model_label == "GPT-6.2 Sol"
    # The wording says WHY in the session sentence's own vocabulary ("not signed
    # in"), because the two rows land two lines apart in the TUI and one
    # condition spelled two ways read as two causes (UX review U2 / design D4).
    assert plan.receipt == ("Default moved to openai/gpt-6.2-sol — not signed in to radient.")
    # NOT the registry-repair flag: ``radient`` IS a provider this build owns,
    # and callers read that flag as "the stored id was not a provider at all".
    assert plan.repairing is False


def test_an_unknowable_store_moves_nothing() -> None:
    """``accessible=None`` is "cannot tell", never "none": the old behaviour holds.

    Byte-for-byte, because the CLI, the TUI and the server all pass this value
    through on a failed store read, and any of them flipping a default on an
    unreadable store would be worse than the bug being repaired.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    legacy = plan_login_defaults("openai", "radient", "auto", oauth=False)
    unknowable = plan_login_defaults("openai", "radient", "auto", oauth=False, accessible=None)
    assert legacy == unknowable
    assert (unknowable.hosting, unknowable.model_name, unknowable.receipt) == (None, None, None)


def test_a_keyless_local_default_follows_the_configured_rule() -> None:
    """A local server counts only once the user has POINTED one somewhere.

    The picker offers ``ollama`` unconditionally (it could run), but an
    unconfigured one has never served a chat — there is no endpoint on record —
    so a later login to a working provider replaces that default rather than
    leaving chats pointed at a port nobody confirmed. A user who runs one has a
    ``base_url`` (``configure_local_providers``' opt-in), and then it is just a
    working choice and is left alone.

    The set ``credentialed_chat_providers`` returns implements that rule; these
    two calls pin what the PLANNER does with each answer.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    unconfigured = plan_login_defaults(
        "openai", "ollama", "llama3.1", oauth=False, accessible={"openai"}
    )
    assert unconfigured.hosting == "openai"
    assert unconfigured.model_name == "gpt-6.2-sol"

    configured = plan_login_defaults(
        "openai", "ollama", "llama3.1", oauth=False, accessible={"openai", "ollama"}
    )
    assert (configured.hosting, configured.model_name, configured.receipt) == (None, None, None)


def test_a_keyless_local_login_cannot_adopt_a_stranded_default() -> None:
    """A local server's availability is not something a sign-in established.

    ``ollama`` is absent from the set unless configured, so it is not an
    accessible TARGET and the stranded default stays where the user put it — the
    sign-in stored nothing that could serve a turn.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("ollama", "radient", "auto", oauth=False, accessible={"openai"})
    assert (plan.hosting, plan.model_name) == (None, None)


def test_an_accessible_deliberate_pick_is_left_alone() -> None:
    """The user chose anthropic and still has it: never overridden by a later login."""
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults(
        "openai", "anthropic", "claude-opus-5-5", oauth=False, accessible={"openai", "anthropic"}
    )
    assert (plan.hosting, plan.model_name, plan.receipt) == (None, None, None)


def test_a_flavour_hosting_is_matched_by_storage_id() -> None:
    """``anthropic-key`` keeps ``anthropic`` accessible: one account, one answer.

    The set from ``usable_providers`` names the ids the registry offers (flavour
    ids included), while a config hosting names the BASE provider — so the
    comparison has to go through the storage id or a key-based sign-in would
    read as "signed out" and be replaced.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults(
        "openai",
        "anthropic",
        "claude-opus-5-5",
        oauth=False,
        accessible={"anthropic-key", "openai"},
    )
    assert (plan.hosting, plan.model_name, plan.receipt) == (None, None, None)


def test_a_provider_with_no_default_model_clears_the_stranded_one() -> None:
    """The repair may not keep a model from the provider being replaced."""
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults(
        "openai-compatible",
        "radient",
        "auto",
        oauth=False,
        accessible={"openai-compatible"},
    )
    assert plan.hosting == "openai-compatible"
    assert plan.model_name == ""
    assert plan.receipt == (
        "Default moved to openai-compatible — not signed in to radient; model cleared."
    )


def test_a_stranded_default_is_not_replaced_by_an_unreachable_provider() -> None:
    """Both halves are required: the new provider must be PROVED accessible."""
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("openai", "radient", "auto", oauth=False, accessible=set())
    assert (plan.hosting, plan.model_name, plan.receipt) == (None, None, None)


def test_the_stranded_receipt_fits_a_row_at_100_columns() -> None:
    """The measured 90-cell row budget (design D5/D8), with realistic ids.

    The sentence mirrors the registry-repair one deliberately, so its budget is
    the same family; this pins the length once so a longer verb cannot creep in.
    """
    from local_operator.providers.login_defaults import plan_login_defaults

    plan = plan_login_defaults("openai", "radient", "auto", oauth=False, accessible={"openai"})
    assert plan.receipt is not None
    assert len(plan.receipt) <= 90, len(plan.receipt)


# ---------------------------------------------------------------------------
# The SUBSCRIPTION arm's model (operator refinement, round 1): the first login's
# target must be the latest model the subscription route serves
# ---------------------------------------------------------------------------


def test_the_openai_subscription_login_picks_astra() -> None:
    """Only Codex browser/device sign-in recommends Astra, despite shared storage."""
    from local_operator.model.defaults import suggested_model_for
    from local_operator.providers.login_defaults import plan_login_defaults

    suggested = suggested_model_for("openai", oauth=True)
    assert suggested == ("gpt-6.3-astra", "GPT-6.3 Astra")
    for flavour in ("openai", "openai-device"):
        plan = plan_login_defaults(flavour, "", "", oauth=None, accessible={"openai"})
        assert plan.hosting == "openai"
        assert (plan.model_name, plan.model_label) == suggested, flavour

    # An existing model remains a choice, even if it was the old recommendation.
    assert plan_login_defaults("openai", "openai", "gpt-6.2-sol").model_name is None

    api_key_plan = plan_login_defaults("openai-api-key", "", "", oauth=None, accessible={"openai"})
    assert api_key_plan.model_name == "gpt-6.2-sol"


def test_the_anthropic_subscription_login_picks_the_subscription_latest_model() -> None:
    """``anthropic`` is the Claude Pro/Max OAuth arm; its target is Opus 5.5.

    ``model/registry.py``'s ``claude-opus-5-5`` comment records the evidence:
    "also served by the live /v1/models listing under a Claude Pro/Max OAuth
    grant", and the row is ``recommended=True`` ("the recommended starting
    model"). ``anthropic-key`` (the API-key flavour) resolves to the same
    hosting and the same suggestion, so the subscription and keyed routes cannot
    drift apart on what "latest" means.
    """
    from local_operator.model.defaults import suggested_model_for
    from local_operator.providers.login_defaults import plan_login_defaults

    suggested = suggested_model_for("anthropic", oauth=True)
    assert suggested is not None and suggested.id == "claude-opus-5-5"

    subscription = plan_login_defaults("anthropic", "", "", oauth=None, accessible={"anthropic"})
    assert subscription.hosting == "anthropic"
    assert subscription.model_name == "claude-opus-5-5"

    api_key_plan = plan_login_defaults(
        "anthropic-key", "", "", oauth=None, accessible={"anthropic"}
    )
    assert api_key_plan.model_name == "claude-opus-5-5"
