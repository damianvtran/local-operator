"""The CLI surface: flags, the deprecated --force alias, teams sync/link, hub status."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

from local_operator import cli
from local_operator.agent_shell import AGENT_SHELL_ENV
from local_operator.agents import AgentRegistry
from local_operator.config import ConfigManager
from local_operator.hub_sync import provenance as prov
from local_operator.teams import TeamEditFields, TeamMember, TeamRegistry
from tests.unit.hub_sync.test_service import BASE, Hub, _make_legacy, _pull_agent


@pytest.fixture()
def parser() -> argparse.ArgumentParser:
    return cli.build_cli_parser()


@pytest.fixture()
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / ".local-operator"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    hub = Hub()
    monkeypatch.setattr(
        "local_operator.agents._fetch_hub_profile", lambda _c, h, **_k: hub.agents[h]
    )
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync",
        lambda _cm: ((lambda _t: hub.client()), "ok"),
    )
    return root, hub, AgentRegistry(root)


def test_new_flags_and_subcommands_parse(parser) -> None:
    a = parser.parse_args(
        [
            "agents",
            "sync",
            "--name",
            "x",
            "--check",
            "--prefer",
            "local",
            "--accept-unknown-baseline",
            "--dry-run",
            "--json",
        ]
    )
    assert (a.check, a.prefer, a.accept_unknown_baseline, a.dry_run, a.json) == (
        True,
        "local",
        True,
        True,
        True,
    )
    t = parser.parse_args(["teams", "sync", "--all", "--replace", "--yes"])
    assert t.teams_command == "sync" and t.replace and t.yes
    link = parser.parse_args(
        ["teams", "link", "release", "hub-id", "--org", "o", "--accept-unknown-baseline"]
    )
    assert (link.name, link.hub_team_id, link.org) == ("release", "hub-id", "o")
    assert parser.parse_args(["hub", "status", "--json"]).hub_command == "status"
    with pytest.raises(SystemExit):
        parser.parse_args(["agents", "sync", "--prefer", "both"])


def _run(parser, argv, root, registry):
    args = parser.parse_args(argv)
    return cli.agents_sync_command(args, registry, root)


def test_a_default_sync_merges_and_names_what_it_did(rig, parser, capsys) -> None:
    root, hub, agents = rig
    row = _pull_agent(agents, hub, root)
    agents.set_agent_system_prompt(row.id, BASE.replace("\n\n## Legacy\nOld advice.", ""))
    hub.agents["h1"] = (BASE + "\n\n## New\nAdded upstream.", "d")
    assert _run(parser, ["agents", "sync", "--name", "coder"], root, agents) == 0
    out = capsys.readouterr().out
    assert "coder: updated from the hub" in out and "overwritten" not in out
    text = agents.get_agent_system_prompt(row.id)
    assert "Added upstream" in text and "Legacy" not in text


def test_check_only_reports_and_changes_nothing(rig, parser, capsys) -> None:
    root, hub, agents = rig
    row = _pull_agent(agents, hub, root)
    hub.agents["h1"] = (BASE + "\n\n## New\nX.", "d")
    assert _run(parser, ["agents", "sync", "--name", "coder", "--check"], root, agents) == 0
    assert "hub update available" in capsys.readouterr().out
    assert "## New" not in agents.get_agent_system_prompt(row.id)


def test_dry_run_writes_nothing_and_json_is_the_route_shape(rig, parser, capsys) -> None:
    root, hub, agents = rig
    row = _pull_agent(agents, hub, root)
    hub.agents["h1"] = (BASE + "\n\n## New\nX.", "d")
    assert (
        _run(parser, ["agents", "sync", "--name", "coder", "--dry-run", "--json"], root, agents)
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["reports"][0]["outcome"] == "would-merge"
    assert "## New" not in agents.get_agent_system_prompt(row.id)


def test_replace_needs_yes_and_force_is_a_deprecated_alias_that_echoes(rig, parser, capsys) -> None:
    root, hub, agents = rig
    row = _pull_agent(agents, hub, root)
    agents.set_agent_system_prompt(row.id, "MY TEXT")
    hub.agents["h1"] = ("HUB TEXT", "d")
    assert _run(parser, ["agents", "sync", "--name", "coder", "--replace"], root, agents) == 1
    assert agents.get_agent_system_prompt(row.id) == "MY TEXT"
    assert _run(parser, ["agents", "sync", "--name", "coder", "--force"], root, agents) == 0
    captured = capsys.readouterr()
    assert "--force is deprecated" in captured.err
    assert "your instructions was" in captured.out or "MY TEXT" in captured.out
    assert agents.get_agent_system_prompt(row.id).strip() == "HUB TEXT"


def test_check_refuses_to_combine_with_write_flags(rig, parser, capsys) -> None:
    root, hub, agents = rig
    assert _run(parser, ["agents", "sync", "--check", "--prefer", "local"], root, agents) == 1


def test_hub_status_prints_the_store_and_json_matches_the_route_payload(
    rig, parser, capsys
) -> None:
    root, hub, agents = rig
    _pull_agent(agents, hub, root)
    hub.agents["h1"] = (BASE + "\n\n## New\nX.", "d")
    _run(parser, ["agents", "sync", "--check"], root, agents)
    capsys.readouterr()
    assert cli.hub_status_command(parser.parse_args(["hub", "status"]), root) == 0
    assert "coder: available" in capsys.readouterr().out
    cli.hub_status_command(parser.parse_args(["hub", "status", "--json"]), root)
    assert set(json.loads(capsys.readouterr().out)) == {
        "generated_at",
        "credential",
        "settings",
        "counts",
        "items",
    }


def test_hub_status_survives_an_unreadable_credential_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, caplog
) -> None:
    """A corrupt credential store must not turn a read-only status read into a crash.

    Before Q-4 the command never opened ``auth.db``: resolving the credential so
    ``login ok|none`` is a checked fact rather than a dataclass default added
    this failure mode (review round 2, M-8). A store that cannot be opened means
    no usable credential, so the honest degradation is ``login none`` — not a
    traceback, and not the pre-fix unchecked "ok". This runs the REAL resolver
    (no ``build_clients_sync`` stub) against a genuinely unreadable file, and it
    asserts the degradation is LOGGED, so a future silent failure is not the
    only evidence it happened (review round 3, N-5).
    """

    root = tmp_path / ".local-operator"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("RADIENT_API_KEY", raising=False)
    root.mkdir(parents=True, exist_ok=True)
    (root / "auth.db").write_bytes(b"not a sqlite database!")

    with caplog.at_level(logging.WARNING):
        rc = cli.hub_status_command(cli.build_cli_parser().parse_args(["hub", "status"]), root)

    assert rc == 0
    assert "login none" in capsys.readouterr().out
    assert any("credential store could not be read" in r.message for r in caplog.records)


def test_hub_status_does_not_swallow_an_unexpected_resolution_bug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The corrupt-store fallback is scoped to store-open failures, not to everything.

    An unconditional ``except Exception`` around the credential read would make a
    genuine bug inside ``sync_context`` present forever as the checked fact
    "login none" — the same instrument-returns-a-reading shape the Q-4 fix
    removed. Only the store-open class degrades; anything else is left to raise
    (review round 3, N-5).
    """

    from local_operator.hub_sync import service as svc

    def boom(_cm: object) -> object:
        raise ValueError("a genuine bug, not an unreadable store")

    monkeypatch.setattr(svc, "sync_context", boom)
    root = tmp_path / ".local-operator"
    root.mkdir(parents=True, exist_ok=True)

    with pytest.raises(ValueError):
        cli.hub_status_command(cli.build_cli_parser().parse_args(["hub", "status"]), root)


def test_teams_link_refuses_a_differing_copy_until_accepted_and_then_never_deletes(
    rig, parser, capsys, monkeypatch
) -> None:
    root, hub, _ = rig
    teams = TeamRegistry(root)
    team = teams.create_team(
        TeamEditFields(
            name="release", manager="m", members=[TeamMember(role="coder")], instructions="mine"
        )
    )
    hub.teams["ht"] = {
        "id": "ht",
        "tenant_id": "org",
        "name": "release",
        "description": "",
        "manager": "m",
        "members": [{"role": "coder", "kind": "agent", "count": 1}],
        "instructions": "theirs",
        "project": "",
    }
    monkeypatch.setattr(cli, "_org_target_or_picker", lambda _a, _b: (hub.client(), "org"))
    args = parser.parse_args(["teams", "link", "release", "ht", "--org", "org"])
    assert cli.teams_link_command(args, teams, root) == 1
    assert prov.read_baseline(root, "team", team.id) is None
    args = parser.parse_args(
        ["teams", "link", "release", "ht", "--org", "org", "--accept-unknown-baseline"]
    )
    assert cli.teams_link_command(args, teams, root) == 0
    record = prov.read_baseline(root, "team", team.id)
    assert record and record.recorded_by == prov.UNKNOWN_BASELINE
    # Linked-but-unknown: a sync must ask for the acknowledgement, never delete.
    sync = parser.parse_args(["teams", "sync", "--name", "release"])
    assert cli.teams_sync_command(sync, teams, root) == 0
    assert teams.get_team(team.id).instructions == "mine"


def test_agent_shell_can_sync_a_muted_public_team_without_resubscribing(
    rig, parser, capsys, monkeypatch
) -> None:
    root, hub, _ = rig
    teams = TeamRegistry(root)
    doc = {
        "id": "ht",
        "tenant_id": "publisher",
        "name": "release",
        "description": "d",
        "manager": "manager",
        "members": [{"kind": "agent", "role": "coder", "count": 1}],
        "instructions": "Check it. Ship it.",
        "project": "",
    }
    pulled = teams.import_hub_team(doc)
    assert (
        cli._finish_team_pull(
            teams, pulled, doc, source="public", origin=cli._link_origin(hub.base_url, "public")
        )
        == 0
    )
    team_id = pulled.team.id
    record = prov.read_baseline(root, "team", team_id)
    assert record and record.identity
    link_id = record.identity.link_id
    assert _set(root, link_id, subscribe=False) == 0
    capsys.readouterr()
    mine = "Check it. Ship it.\n\n## Local\nKeep this."
    teams.update_team(team_id, TeamEditFields(project="My project", instructions=mine))
    hub.teams["ht"] = {**doc, "instructions": "Check it. Ship it. Verify delivery."}
    monkeypatch.setenv(AGENT_SHELL_ENV, "1")

    for flags, expected in [
        (["--check"], "available"),
        (["--dry-run"], "would-merge"),
        ([], "merged"),
    ]:
        args = parser.parse_args(["teams", "sync", "--name", "release", "--json", *flags])
        assert cli.teams_sync_command(args, teams, root) == 0
        (report,) = json.loads(capsys.readouterr().out)["reports"]
        assert (report["local_id"], report["hub_id"]) == (team_id, "ht")
        assert report["outcome"] == expected and report["applied"] == (not flags)
        saved = teams.get_team(team_id)
        assert saved.project == "My project"
        assert saved.instructions == (
            mine if flags else mine.replace("Ship it.", "Ship it. Verify delivery.")
        )
        assert _policy_values(root, link_id) == {"subscribe": False, "auto_push": False}


def test_agent_shell_cannot_repair_a_legacy_team_link(rig, parser, capsys, monkeypatch) -> None:
    root, hub, _ = rig
    teams = TeamRegistry(root)
    team = teams.create_team(TeamEditFields(name="release", manager="reviewer"))
    doc = {
        "id": "ht",
        "name": team.name,
        "description": team.description,
        "manager": team.manager,
        "members": [],
        "instructions": team.instructions,
        "project": team.project,
    }
    assert prov.record_team_pull(root, team, doc, tenant_id="", origin=None)
    path = prov.baseline_path(root, "team", team.id)
    before = path.read_bytes()
    hub.teams["ht"] = {**doc, "instructions": "Remote update."}
    monkeypatch.setattr(prov, "canonical_hub_source", lambda _cm: hub.base_url)
    monkeypatch.setenv(AGENT_SHELL_ENV, "1")
    check = parser.parse_args(["teams", "sync", "--check", "--name", "release"])
    sync = parser.parse_args(["teams", "sync", "--name", "release"])
    assert cli.teams_sync_command(check, teams, root) == 0
    assert cli.teams_sync_command(sync, teams, root) == 1
    assert "Ask the operator to run this command themselves" in capsys.readouterr().out
    assert path.read_bytes() == before
    assert teams.get_team(team.id).instructions == team.instructions

    # The same check from the operator can establish the proven public link.
    monkeypatch.delenv(AGENT_SHELL_ENV)
    assert cli.teams_sync_command(check, teams, root) == 0
    record = prov.read_baseline(root, "team", team.id)
    assert record is not None and record.identity is not None


@pytest.mark.parametrize(
    "tail",
    [["pull", "ht"], ["pull", "ht", "--org", "org"], ["link", "release", "ht", "--org", "org"]],
)
def test_agent_shell_does_not_bootstrap_team_links(rig, tail, monkeypatch, capsys) -> None:
    root, _, _ = rig
    teams = TeamRegistry(root)
    team = teams.create_team(TeamEditFields(name="release", manager="reviewer"))
    monkeypatch.chdir(root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv(AGENT_SHELL_ENV, "1")
    monkeypatch.setattr(sys, "argv", ["lop", "teams", *tail])

    assert cli.main() == 1
    assert "Ask the operator to run this command themselves" in capsys.readouterr().err
    assert prov.iter_baselines(root) == []
    assert [row.id for row in TeamRegistry(root).list_teams()] == [team.id]


def test_hub_links_and_link_set_parse(parser) -> None:
    links = parser.parse_args(["hub", "links", "--kind", "agent", "--json"])
    assert links.hub_command == "links" and links.kind == "agent" and links.json

    setp = parser.parse_args(
        ["hub", "link", "set", "abc", "--subscribe", "false", "--auto-push", "true"]
    )
    assert setp.hub_command == "link" and setp.hub_link_command == "set"
    assert setp.link_id == "abc" and setp.subscribe == "false" and setp.auto_push == "true"


def test_hub_links_command_lists_a_local_link(rig, capsys) -> None:
    root, hub, agents = rig
    _pull_agent(agents, hub, root)

    rc = cli.hub_links_command(argparse.Namespace(kind=None, json=True), root)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["capability"] == "hub_links:1"
    # A pull records the origin it was served under, so the link is CONFIRMED:
    # it is listed with its link id and is not an unresolved row.
    assert len(payload["links"]) == 1 and payload["unresolved"] == []
    assert payload["links"][0]["hub_id"] == "h1"
    assert payload["links"][0]["link_id"]


def test_hub_links_command_still_lists_a_legacy_row_as_unresolved(rig, capsys) -> None:
    """A row pulled BEFORE the fix carries no origin, and says so honestly."""
    root, hub, agents = rig
    row = _pull_agent(agents, hub, root)
    _make_legacy(root, "agent", row.id)

    rc = cli.hub_links_command(argparse.Namespace(kind=None, json=True), root)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["links"] == [] and len(payload["unresolved"]) == 1
    assert payload["unresolved"][0]["hub_id"] == "h1"


def test_hub_link_set_edits_subscribe_and_rejects_a_stale_revision(rig, capsys) -> None:
    root, hub, agents = rig
    row = _pull_agent(agents, hub, root)

    # The pull CONFIRMS the link now: it records the origin it was served
    # under, so the link already has the identity a policy is keyed by.
    record = prov.read_baseline(root, "agent", row.id)
    assert record is not None and record.identity is not None
    link_id = record.identity.link_id

    rc = cli.hub_link_set_command(
        argparse.Namespace(
            link_id=link_id,
            subscribe="false",
            auto_push=None,
            expected_revision=None,
            confirm_public_egress=False,
            json=True,
        ),
        root,
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["policy"]["subscribe"] is False and out["policy"]["auto_push"] is False

    # A WRONG explicit revision is refused (CAS), not applied.
    bad = cli.hub_link_set_command(
        argparse.Namespace(
            link_id=link_id,
            subscribe="true",
            auto_push=None,
            expected_revision="not-it",
            confirm_public_egress=False,
            json=True,
        ),
        root,
    )
    assert bad == 1
    assert "error:" in capsys.readouterr().out


@pytest.mark.parametrize("subscribe", ["true", "false"])
def test_agent_shell_cannot_change_existing_subscription(
    rig, subscribe, monkeypatch, capsys
) -> None:
    root, _, _ = rig
    link_id = _seed_public_link(root)
    # Start at the opposite setting, so silently succeeding would be visible.
    assert _set(root, link_id, subscribe=(subscribe != "true")) == 0
    capsys.readouterr()
    before = (root / "config.yml").read_bytes()
    monkeypatch.chdir(root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv(AGENT_SHELL_ENV, "1")
    monkeypatch.setattr(
        sys, "argv", ["lop", "hub", "link", "set", link_id, "--subscribe", subscribe]
    )

    assert cli.main() == 1
    assert "Ask the operator to run this command themselves" in capsys.readouterr().err
    assert (root / "config.yml").read_bytes() == before


@pytest.mark.parametrize("verb", ["edit", "set"])
@pytest.mark.parametrize("kind", ["teams", "agents"])
def test_agent_shell_cannot_change_subscription_defaults(
    rig, verb, kind, monkeypatch, capsys
) -> None:
    root, _, _ = rig
    ConfigManager(root).set_config_value("hub", {"auto_update": {kind: False}})
    before = (root / "config.yml").read_bytes()
    monkeypatch.chdir(root)
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    monkeypatch.setenv(AGENT_SHELL_ENV, "1")
    monkeypatch.setattr(sys, "argv", ["lop", "config", verb, f"hub.auto_update.{kind}", "true"])
    assert cli.main() == 1
    assert "Ask the operator to run this command themselves" in capsys.readouterr().err
    assert (root / "config.yml").read_bytes() == before

    monkeypatch.delenv(AGENT_SHELL_ENV)
    assert cli.main() == 0
    assert ConfigManager(root).get_config().values["hub"]["auto_update"][kind] is True


def test_agent_auto_push_edit_cannot_materialize_an_implicit_team_subscription(
    rig, monkeypatch, capsys
) -> None:
    from local_operator.hub_sync.identity import link_origin

    root, hub, _ = rig
    team = TeamRegistry(root).create_team(TeamEditFields(name="release", manager="reviewer"))
    record = prov.record_team_pull(
        root, team, {"id": "ht"}, tenant_id="", origin=link_origin(hub.base_url, "public")
    )
    assert record is not None and record.identity is not None
    link_id = record.identity.link_id
    assert _policy_values(root, link_id) == {}
    monkeypatch.setenv(AGENT_SHELL_ENV, "1")
    assert _set(root, link_id, auto_push=False) == 1
    assert "Ask the operator to run this command themselves" in capsys.readouterr().out
    assert _policy_values(root, link_id) == {}

    # Editing auto-push alone is still independent when a policy already exists.
    monkeypatch.delenv(AGENT_SHELL_ENV)
    assert _set(root, link_id, subscribe=False) == 0
    monkeypatch.setenv(AGENT_SHELL_ENV, "1")
    assert _set(root, link_id, auto_push=False) == 0
    assert _policy_values(root, link_id) == {"subscribe": False, "auto_push": False}


def _seed_public_link(
    root: Path, *, lineage: str = "clean", recorded_by: str = "pull", cas: bool = True
) -> str:
    """A CONFIRMED public link the way a real pull + capability probe leaves it.

    A baseline record with a source-scoped remote revision and known scope, plus
    (unless ``cas`` is False) the persisted revision-CAS attestation — the facts
    ``_eligibility`` reads. ``lineage``/``recorded_by``/``cas`` are varied to
    reach each earlier gate in order: capability first (unsupported-
    precondition), then the baseline (baseline-unknown), then lineage.
    """

    import dataclasses

    from local_operator.config import ConfigManager
    from local_operator.hub_sync import provenance as prov
    from local_operator.hub_sync import service as svc
    from local_operator.hub_sync.identity import LinkIdentity

    source = "https://api.radienthq.com/v1"
    identity = LinkIdentity("agent", "synthetic-local", source, "public", None, "h1")
    record = prov.make_record(
        "agent", "synthetic-local", "h1", None, {"instructions": "x"}, recorded_by
    )
    record = dataclasses.replace(
        record,
        identity=identity,
        remote_revision='"rev-1"',
        lineage=lineage,
        scope_known=True,
        local_alias="coder",
    )
    prov.write_baseline(root, record)
    cm = ConfigManager(root)
    cm.set_config_value(
        "hub", {"links": {identity.link_id: {"subscribe": True, "auto_push": False}}}
    )
    if cas:
        svc.record_server_capabilities(
            svc.HubSyncContext(
                config_dir=root, config_manager=cm, client_for_tenant=lambda _t: None
            ),
            {"revision_cas": 1},
            source=source,
        )
    return identity.link_id


def _set(root: Path, link_id: str, **over: Any) -> int:
    base: dict[str, Any] = dict(
        link_id=link_id,
        subscribe=None,
        auto_push=None,
        expected_revision=None,
        confirm_public_egress=False,
        json=True,
    )
    base.update(over)
    # The parser hands the command STRINGS ("true"/"false"); mirror that here.
    for key in ("subscribe", "auto_push"):
        if isinstance(base[key], bool):
            base[key] = "true" if base[key] else "false"
    return cli.hub_link_set_command(argparse.Namespace(**base), root)


def _grant_written(root: Path, link_id: str) -> bool:
    from local_operator.config import ConfigManager

    hub = ConfigManager(root).get_config().values.get("hub", {})
    return link_id in (hub.get("public_egress_grants") or {})


def _policy_values(root: Path, link_id: str) -> dict[str, Any]:
    """The persisted per-link policy subtree (N1: assert the refusal wrote nothing)."""

    from local_operator.config import ConfigManager

    hub = ConfigManager(root).get_config().values.get("hub", {})
    return dict((hub.get("links") or {}).get(link_id) or {})


def test_cli_can_mint_the_first_public_grant_with_confirm(rig, capsys) -> None:
    """The cross-surface fix: the REAL CLI can create a public link's first grant.

    ``can_enable_auto_push`` is False for a public origin with no grant (reason
    ``unsafe-publication``); the carve-out inside ``update_policy`` mints the
    grant only when ``--confirm-public-egress`` is given.
    """

    root, _hub, _agents = rig
    link_id = _seed_public_link(root)
    # WITHOUT consent: refused, naming the missing public consent, NO grant.
    assert _set(root, link_id, auto_push=True) == 1
    assert "public publication consent is required" in capsys.readouterr().out
    assert not _grant_written(root, link_id)
    # WITH consent: rc 0 and the grant persisted.
    assert _set(root, link_id, auto_push=True, confirm_public_egress=True) == 0
    assert _grant_written(root, link_id)


def test_cli_refuses_when_an_earlier_gate_fails_even_with_consent(rig, capsys) -> None:
    """No CAS attestation ⇒ refused ``unsupported-precondition``, NO grant (consent and all)."""

    root, _hub, _agents = rig
    link_id = _seed_public_link(root, recorded_by="adopt-unknown")
    assert _set(root, link_id, auto_push=True, confirm_public_egress=True) == 1
    assert "not eligible for this origin" in capsys.readouterr().out
    assert not _grant_written(root, link_id)
    # N1: the refusal must not have flipped auto_push either.
    assert _policy_values(root, link_id)["auto_push"] is False


def test_cli_refuses_mixed_lineage_with_consent(rig, capsys) -> None:
    """D34: a MIXED-LINEAGE public origin refuses even with --confirm-public-egress."""

    root, _hub, _agents = rig
    link_id = _seed_public_link(root, lineage="mixed-lineage")
    assert _set(root, link_id, auto_push=True, confirm_public_egress=True) == 1
    assert "not eligible for this origin" in capsys.readouterr().out
    assert not _grant_written(root, link_id)
    # N1: the refusal must not have flipped auto_push either.
    assert _policy_values(root, link_id)["auto_push"] is False


def test_cli_second_write_after_the_grant_uses_the_served_revision(rig, capsys) -> None:
    """F1: `hub link set` works AGAIN after the grant (served revision must match).

    The command reads the current revision from the inventory when none is given;
    with the grant-unaware served token the second edit 409'd on every public
    link that held a grant.
    """

    root, _hub, _agents = rig
    link_id = _seed_public_link(root)
    assert _set(root, link_id, auto_push=True, confirm_public_egress=True) == 0
    capsys.readouterr()
    # The user's second edit: no explicit revision, so the SERVED one is used.
    assert _set(root, link_id, subscribe=False) == 0
    out = capsys.readouterr().out
    assert "changed" not in out, out
    values = _policy_values(root, link_id)
    assert values["subscribe"] is False and values["auto_push"] is True


# -- ``lop skills``: the bundle-aware CLI surface --------------------------------------


def test_skills_publish_parses_the_bundle_form_and_flags(parser) -> None:
    a = parser.parse_args(
        [
            "skills",
            "publish",
            "pdf-forms",
            "--public",
            "--bundle",
            "--alias",
            "pdf-forms",
            "--no-subscribe",
            "--yes",
            "--json",
        ]
    )
    assert a.subcommand == "skills" and a.skills_command == "publish"
    assert (a.name, a.public, a.bundle, a.alias) == ("pdf-forms", True, True, "pdf-forms")
    assert (a.no_subscribe, a.yes, a.json) == (True, True, True)


def test_skills_pull_parses_the_publisher_confirmation(parser) -> None:
    a = parser.parse_args(
        [
            "skills",
            "pull",
            "sk-1",
            "--org",
            "org-1",
            "--confirm-publisher",
            "acct-9",
            "--confirm-hash",
            "a" * 64,
        ]
    )
    assert (a.skills_command, a.hub_id, a.org) == ("pull", "sk-1", "org-1")
    assert a.confirm_publisher == "acct-9"
    assert a.confirm_hash == "a" * 64


def test_skills_sync_parses_check_and_all(parser) -> None:
    a = parser.parse_args(["skills", "sync", "--name", "pdf-forms", "--check", "--json"])
    assert (a.skills_command, a.name, a.check, a.json) == ("sync", "pdf-forms", True, True)


def test_skills_status_reads_the_empty_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Dispatch smoke through the REAL service: an isolated root has no links."""

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".local-operator"
    rc = cli.skills_command(argparse.Namespace(skills_command="status", json=True), root)

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["links"] == []


def test_skills_push_parses(parser) -> None:
    a = parser.parse_args(["skills", "push", "pdf-forms", "--yes", "--json"])
    assert (a.skills_command, a.name, a.yes, a.json) == ("push", "pdf-forms", True, True)


def test_skills_push_without_a_link_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".local-operator"

    rc = cli.skills_command(
        argparse.Namespace(skills_command="push", name="no-such-skill", yes=True, json=True),
        root,
    )

    assert rc == 1
    assert "no linked skill named" in capsys.readouterr().out


# --- #3394: receipts that start with '-' (secrets.token_urlsafe ~1 in 64) ---


def test_space_separated_receipt_never_starts_with_dash() -> None:
    """The printed `--adopt-receipt <receipt>` form must always parse.

    argparse treats a separate value beginning with '-' as an option, so a
    receipt minted as ``-BdA57...`` made the CLI's own instruction fail with
    "expected one argument". New receipts must never begin with '-'.
    """
    from local_operator.hub_sync.skill_adoption_service import mint_adoption_receipt

    receipts = [mint_adoption_receipt() for _ in range(4000)]
    assert not any(r.startswith("-") for r in receipts)
    assert len(set(receipts)) == len(receipts)
    # 24 random bytes; the first-symbol constraint costs ~0.02 bits.
    assert all(len(r) >= 32 for r in receipts)


def test_existing_dash_receipt_still_parses_with_equals_form(parser) -> None:
    a = parser.parse_args(
        ["skills", "pull", "sk-1", "--org", "org-1", "--adopt-receipt=-BdA57x", "--yes"]
    )
    assert a.adopt_receipt == "-BdA57x"
