"""What the surfaces say about a GitHub lend: its kind, its expiry, its one step.

The listing, the agent tool and readiness each name what really travels: a GitHub
App, a limited token with the date GitHub gave for it, or nothing, with the step
that fixes it, when a ``gh`` login or another kind of token is all there is.

Each source is seeded the way the ladder reads it, so ``resolve_source`` runs
unpatched, and a token's check runs against a loopback GitHub.
"""

from __future__ import annotations

import datetime
import json
import time
from argparse import Namespace
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from local_operator.network import cli as net_cli
from local_operator.network import readiness
from local_operator.network.credentials import github as github_mod
from local_operator.paths import CONFIG_DIR_ENV

NETWORK = "n_0123456789abcdef01234567"
PEER = "d_" + "b" * 32
#: Made up, and too short to be a real one; only the prefix matters to these cells.
TOKEN = github_mod.LIMITED_TOKEN_PREFIX + "made-up"
CLASSIC = "ghp_made_up_listing_token_00000000000000001"
GH_LABEL = "gh CLI login (not lent)"


@pytest.fixture()
def github_api() -> Iterator[Any]:
    from tests.unit.network.test_credentials_github import _FakeGithub

    api = _FakeGithub("unused: nothing is minted here")
    yield api
    api.close()


def _expires_in(days: float) -> str:
    """GitHub's header for a token ending ``days`` from now (a minute of slack)."""
    end = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=days, minutes=-1)
    return end.strftime("%Y-%m-%d %H:%M:%S UTC")


def _check(api: Any) -> None:
    """The owner's own check of the stored token, as a share or a borrow runs it."""
    try:
        github_mod.lendable_token(_root(), minter=github_mod.GithubMinter(base_url=api.url))
    except github_mod.GithubTokenError:
        pass


def _names_the_step(text: str, command: str) -> bool:
    return github_mod.limited_token_url() in text and command in text


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A scratch HOME and config root; no secret broker, no relay, no gh binary."""
    from local_operator.secrets import client as secrets_client

    home = tmp_path / "home"
    root = tmp_path / "config"
    home.mkdir()
    root.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root))
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(secrets_client, "ensure_broker", lambda *a, **k: False)
    # The listing asks the relay first; there is none here, and a stub keeps the
    # cell from dialling a socket a developer's own relay might be holding.
    monkeypatch.setattr(net_cli, "_relay_call", lambda *a, **k: None)
    # ``gh auth token`` must never run: a resolution that tried would fail loudly.
    monkeypatch.setattr(
        github_mod,
        "find_gh",
        lambda *a, **k: pytest.fail("source resolution must not look for gh"),
    )


def _root() -> Path:
    import os

    return Path(os.environ[CONFIG_DIR_ENV])


def _seed_secret(name: str, value: str = TOKEN) -> None:
    from local_operator.secrets.keys import load_master_key
    from local_operator.secrets.store import SecretStore

    master_key = load_master_key(_root(), create=True)
    store = SecretStore(master_key, base=_root())
    store.initialize()
    store.set(name, value.encode(), description=f"test {name}")


def _seed_gh_login() -> None:
    import os

    path = Path(os.environ["HOME"]) / ".config" / "gh" / "hosts.yml"
    path.parent.mkdir(parents=True)
    # gh's keyring shape: the entry names the account, the token lives elsewhere.
    path.write_text(
        yaml.safe_dump({"github.com": {"user": "octo", "git_protocol": "https"}}),
        encoding="utf-8",
    )


def _arm(source: str) -> None:
    if source == github_mod.SOURCE_APP:
        _seed_secret(github_mod.APP_SECRET_NAME)
    elif source == github_mod.SOURCE_TOKEN:
        _seed_secret(github_mod.TOKEN_SECRET_NAME)
    else:
        _seed_gh_login()
    assert github_mod.resolve_source(_root()) == source


def _github_row(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    assert net_cli._cmd_credentials(Namespace(json=True, network="")) == 0  # noqa: SLF001
    payload = json.loads(capsys.readouterr().out)
    rows = [row for row in payload["shareable"] if row.get("provider") == "github"]
    assert len(rows) == 1, payload["shareable"]
    return rows[0]


def _listing_text(capsys: pytest.CaptureFixture[str]) -> str:
    assert net_cli._cmd_credentials(Namespace(json=False, network="")) == 0  # noqa: SLF001
    return capsys.readouterr().out


def test_selection_order_prefers_app_then_token_then_gh() -> None:
    """The ladder the PR documents: app > token > gh, first match wins."""
    _seed_gh_login()
    assert github_mod.resolve_source(_root()) == github_mod.SOURCE_GH
    _seed_secret(github_mod.TOKEN_SECRET_NAME)
    assert github_mod.resolve_source(_root()) == github_mod.SOURCE_TOKEN
    _seed_secret(github_mod.APP_SECRET_NAME)
    assert github_mod.resolve_source(_root()) == github_mod.SOURCE_APP


def test_a_gh_login_alone_is_not_offered_and_is_no_finding(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A device nobody asked to lend: its own ``gh`` login is its own business."""
    _arm(github_mod.SOURCE_GH)
    assert net_cli._cmd_credentials(Namespace(json=True, network="")) == 0  # noqa: SLF001
    payload = json.loads(capsys.readouterr().out)
    assert [row for row in payload["shareable"] if row.get("provider") == "github"] == []
    assert readiness.local_github_source_rows(_root(), device_id="d_self") == []


def test_a_share_standing_on_a_gh_login_says_not_lent_with_the_step(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The share an earlier version made: named on every surface, with the step."""
    _arm(github_mod.SOURCE_GH)
    _declare_github_lend()
    out = _listing_text(capsys)
    assert GH_LABEL in out and _names_the_step(out, github_mod.SAVE_TOKEN_COMMAND), out
    rows = readiness.local_github_source_rows(_root(), device_id="d_self")
    (warn,) = rows
    assert warn["capability"] == "github_lend"
    assert readiness.row_state(warn) == readiness.ROW_STATE_WARN
    # Non-gating: it is named, never an onboarding failure.
    assert readiness.onboarding_failures(rows) == []
    line, *remedies = readiness.render_check_lines(rows)
    assert line.startswith("warn readiness github_lend this device: "), line
    assert _names_the_step("\n".join(remedies), github_mod.SAVE_TOKEN_COMMAND), remedies
    # ``ready`` with no relay answers from ``_ready_locally``: the row rides that too.
    payload = net_cli._ready_locally(Namespace(peer="", model="", session=""))  # noqa: SLF001
    assert "github_lend" in [check.get("capability") for check in payload["checks"]]


def test_the_app_lists_by_name_with_nothing_to_do(capsys: pytest.CaptureFixture[str]) -> None:
    _arm(github_mod.SOURCE_APP)
    _declare_github_lend()
    row = _github_row(capsys)
    assert (row["source"], row["label"], row["lend_notes"]) == ("app", "GitHub App", [])
    assert "expires" not in _listing_text(capsys)
    (ready,) = readiness.local_github_source_rows(_root(), device_id="d_self")
    assert ready["ok"] is True and "GitHub App" in ready["detail"]


def test_a_token_nobody_checked_yet_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    """The listing never calls GitHub, so it cannot call an unchecked token limited."""
    _arm(github_mod.SOURCE_TOKEN)
    assert _github_row(capsys)["label"] == "token (not checked with GitHub yet)"


@pytest.mark.parametrize(
    ("days", "words", "warns"),
    [
        (15, "expires on {date}", False),
        (14, "expires on {date} — 14 days left", True),
        (1, "expires on {date} — 1 day left", True),
        (-1, "expired on {date}", True),
        (None, "no expiry date", False),
    ],
)
def test_the_token_expiry_on_the_owner(
    github_api: Any,
    capsys: pytest.CaptureFixture[str],
    days: float | None,
    words: str,
    warns: bool,
) -> None:
    _arm(github_mod.SOURCE_TOKEN)
    _declare_github_lend()
    github_api.user_expires = "" if days is None else _expires_in(days)
    _check(github_api)
    words = words.format(date=github_api.user_expires[:10])

    row = _github_row(capsys)
    assert row["label"] == "limited token"
    out = _listing_text(capsys)
    assert out.count(f"      {words}\n") == 2, out  # the network row and the shareable row
    assert _names_the_step(out, github_mod.REPLACE_TOKEN_COMMAND) is warns, out

    (ready,) = rows = readiness.local_github_source_rows(_root(), device_id="d_self")
    assert ready["capability"] == "github_lend"
    assert ready["ok"] is (not warns)
    assert "limited token" in ready["detail"] and words in ready["detail"]
    assert readiness.onboarding_failures(rows) == [], "named, never an onboarding failure"
    if warns:
        assert readiness.row_state(ready) == readiness.ROW_STATE_WARN
        assert _names_the_step(ready["remedies"][0], github_mod.REPLACE_TOKEN_COMMAND)
    fact = readiness.github_fact(_root())
    assert fact["expires"] == github_mod.token_check(_root())["expires"]
    assert TOKEN not in out + json.dumps([row, rows, fact])


def test_a_token_that_expired_keeps_its_date_after_github_rejects_it(
    github_api: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _arm(github_mod.SOURCE_TOKEN)
    github_api.user_expires = _expires_in(-1)
    _check(github_api)
    github_api.user_status = 401
    _check(github_api)
    out = _listing_text(capsys)
    assert "token (not lent)" in out and "GitHub no longer accepts" in out, out
    assert f"expired on {github_api.user_expires[:10]}" in out, out


def test_a_classic_token_lists_as_not_lent(
    github_api: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _seed_secret(github_mod.TOKEN_SECRET_NAME, CLASSIC)
    _check(github_api)
    out = _listing_text(capsys)
    assert "token (not lent)" in out, out
    assert _names_the_step(out, github_mod.REPLACE_TOKEN_COMMAND), out
    assert CLASSIC not in out


def test_ready_without_a_relay_names_a_share_a_gh_login_cannot_fund() -> None:
    """``lop network ready`` with no relay answers from ``_ready_locally``; the
    row must ride that path too, not only the relay composer."""
    _arm(github_mod.SOURCE_GH)
    # Nobody asked this device to lend: its own gh login is not a finding.
    assert readiness.local_github_source_rows(_root(), device_id="d_self") == []
    _declare_github_lend()
    payload = net_cli._ready_locally(Namespace(peer="", model="", session=""))  # noqa: SLF001
    (row,) = [check for check in payload["checks"] if check.get("capability") == "github_lend"]
    assert row["ok"] is False
    assert _names_the_step(" ".join(row["remedies"]), github_mod.SAVE_TOKEN_COMMAND)


def _declare_borrow() -> Any:
    """This device borrows ``github`` from a peer; returns its observation document."""
    from local_operator.network import identity as identity_mod
    from local_operator.network import store, types
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.network.credentials.state import PlacementState

    me = identity_mod.load_or_mint(name="node2").device_id
    record = types.NetworkRecord(
        network_id=NETWORK, name="home", self_device_id=me, self_role="admin"
    )
    record.members.append(types.MemberRecord(device_id=me, name="node2"))
    record.members.append(types.MemberRecord(device_id=PEER, name="laptop"))
    store.save(record, _root())
    document = placement_mod.PlacementDocument(NETWORK, root=_root())
    document.declare(
        github_mod.GITHUB_KEY,
        owner_device=PEER,
        owner_device_name="laptop",
        kind=github_mod.GITHUB_KIND,
        by=PEER,
    )
    document.grant(github_mod.GITHUB_KEY, me, scope="device", by=PEER)
    document.save()
    return PlacementState.load(NETWORK, _root())


@pytest.mark.parametrize(
    ("days", "words", "warns"),
    [(15, "expires on {date}", False), (14, "14 days left", True), (-1, "expired on {date}", True)],
)
def test_the_borrower_sees_the_kind_and_the_date(
    capsys: pytest.CaptureFixture[str], days: float, words: str, warns: bool
) -> None:
    state = _declare_borrow()
    expires = github_mod._expires_from_header(_expires_in(days))  # noqa: SLF001
    state.note_grant(
        "github",
        "g_1",
        owner_device=PEER,
        grant_expires_at_ms=int((time.time() + 600) * 1000),
        lent_source=github_mod.SOURCE_TOKEN,
        lent_expires=expires,
    )
    state.save()
    words = words.format(date=expires[:10])
    out = _listing_text(capsys)
    assert "limited token" in out and words in out, out
    assert _names_the_step(out, github_mod.REPLACE_TOKEN_COMMAND) is warns, out
    (row,) = readiness.local_github_source_rows(_root(), device_id="d_self")
    assert row["ok"] is (not warns)
    assert "borrowed from laptop" in row["detail"] and words in row["detail"]


def test_the_borrower_of_an_ended_lend_sees_the_step(capsys: pytest.CaptureFixture[str]) -> None:
    from local_operator.network.credentials import mcp_state

    state = _declare_borrow()
    code = github_mod.CODE_LIMITED_TOKEN_REQUIRED
    state.observe("github", code, owner_device=PEER)
    state.save()
    mcp_state.record(
        NETWORK, "github", state=mcp_state.state_for_code(code), code=code, root=_root()
    )
    out = _listing_text(capsys)
    assert _names_the_step(out, github_mod.SAVE_TOKEN_COMMAND) and "On laptop" in out, out
    (row,) = readiness.local_github_source_rows(_root(), device_id="d_self")
    assert row["ok"] is False
    assert _names_the_step(row["detail"], github_mod.SAVE_TOKEN_COMMAND)


def _declare_github_lend() -> str:
    """This device owns a ``github`` placement shared with a peer: node2's shape."""
    from local_operator.network import identity as identity_mod
    from local_operator.network import store, types
    from local_operator.network.credentials import placement as placement_mod

    network = NETWORK
    self_device = identity_mod.load_or_mint(name="node2").device_id
    peer = PEER
    record = types.NetworkRecord(
        network_id=network, name="home", self_device_id=self_device, self_role="admin"
    )
    record.members.append(types.MemberRecord(device_id=self_device, name="node2"))
    record.members.append(types.MemberRecord(device_id=peer, name="laptop"))
    store.save(record, _root())
    document = placement_mod.PlacementDocument(network, root=_root())
    document.declare(
        github_mod.GITHUB_KEY,
        owner_device=self_device,
        owner_device_name="node2",
        kind=github_mod.GITHUB_KIND,
        by=self_device,
    )
    document.grant(github_mod.GITHUB_KEY, peer, scope="device", by=self_device)
    document.save()
    return self_device


@pytest.mark.parametrize(
    ("source", "label"),
    [
        (github_mod.SOURCE_GH, GH_LABEL),
        (github_mod.SOURCE_APP, "GitHub App"),
        (github_mod.SOURCE_TOKEN, "limited token"),
    ],
)
def test_owned_github_lend_row_names_its_serving_arm(
    source: str, label: str, github_api: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """The network block's owner row — the lend itself — reads the same label."""
    _arm(source)
    if source == github_mod.SOURCE_TOKEN:
        _check(github_api)
    _declare_github_lend()
    assert net_cli._cmd_credentials(Namespace(json=True, network="")) == 0  # noqa: SLF001
    payload = json.loads(capsys.readouterr().out)
    (network,) = payload["networks"]
    (row,) = [r for r in network["credentials"] if r["credential_name"] == "github"]
    assert row["owned_here"] is True
    assert row["kind"] == "github-app"
    assert (row["source"], row["label"]) == (source, label)
    out = _listing_text(capsys)
    # The type column widens to the longest label, so ``owner:`` stays aligned
    # (review n1 / QA Q3).
    assert f"  github         {label:<{max(15, len(label))}} owner: this device" in out, out


def test_listing_type_column_aligns_owner_across_rows(capsys: pytest.CaptureFixture[str]) -> None:
    """A wide label sizes the column for every row of that network (review n1)."""
    from local_operator.network.credentials import placement as placement_mod

    _arm(github_mod.SOURCE_GH)
    self_device = _declare_github_lend()
    document = placement_mod.PlacementDocument.load(NETWORK, _root(), self_device=self_device)
    document.declare(
        "OPENAI_API_KEY",
        owner_device=self_device,
        owner_device_name="node2",
        kind="api_key",
        by=self_device,
    )
    document.save()
    out = _listing_text(capsys)
    rows = [line for line in out.splitlines() if "owner: this device" in line]
    assert len(rows) == 2, out
    assert len({line.index("owner:") for line in rows}) == 1, out


def test_agent_tool_digest_names_the_serving_arm() -> None:
    """The agent's ``credentials`` digest reads ``label``, not ``kind`` (review M1/S1)."""
    from local_operator.network import tool as net_tool

    def payload(source: str) -> dict[str, object]:
        return {
            "ok": True,
            "networks": [
                {
                    "network": "n1",
                    "credentials": [
                        {
                            "credential_name": "github",
                            "kind": github_mod.GITHUB_KIND,
                            "source": source,
                            "label": github_mod.source_label(source, _root()),
                            "lend_notes": github_mod.lend_lines(source, _root()),
                            "owned_here": True,
                        }
                    ],
                }
            ],
            "shareable": [],
        }

    # Through ``_scrub`` like the production path, so a field it drops would show.
    gh = net_tool._render(
        "credentials", net_tool._scrub(payload(github_mod.SOURCE_GH))
    )  # noqa: SLF001
    assert gh[:2] == ["n1:", f"  github  {GH_LABEL}  owner: this device"]
    assert _names_the_step("\n".join(gh[2:]), github_mod.SAVE_TOKEN_COMMAND), gh
    app = net_tool._render(
        "credentials", net_tool._scrub(payload(github_mod.SOURCE_APP))
    )  # noqa: SLF001
    assert app == ["n1:", "  github  GitHub App  owner: this device"]
