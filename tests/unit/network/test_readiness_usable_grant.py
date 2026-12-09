"""F-READY-1: readiness asks the runtime's question — "is there a grant it would USE?".

The MCP SDK writes a credential row (``client_info`` only) the moment it DISCOVERS
a server. The runtime never counts that row — or a tombstoned one — as a local
grant (``mcp.auth.server_has_stored_grant``), so a session on that node borrows
the owner's share and works. Readiness counted ANY row as a login and told the
operator "sign in again on <node>": for a non-technical user, a trip to a headless
node to repair a login that never existed. The ``lop network credentials`` ledger
and the join-time offer had the same mismatch.

Every store here is a real ``AuthStore`` written through ``McpTokenStorage``'s own
writers, so the row shapes are the ones a node actually holds — not dict fixtures
that agree with the code by construction.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.shared.auth import OAuthToken

from local_operator.mcp.auth import McpTokenStorage, server_has_stored_grant
from local_operator.network import readiness
from local_operator.network import store as net_store
from local_operator.network.credentials import mcp_state
from local_operator.network.credentials.types import credential_key_for_mcp
from local_operator.providers.auth_store import AuthStore
from tests.unit.mcp.test_credential_status import NETWORK
from tests.unit.mcp.test_credential_status import PEER as OWNER
from tests.unit.mcp.test_credential_status import SELF, URL, _place, _record
from tests.unit.network.test_readiness import _facts, _FakeViewer

HOLDER = SimpleNamespace(device_id=SELF, name="holder")
OWNER_PLACEMENT = {
    "owner_device": OWNER,
    "owner_device_name": "macbook",
    "holders": [{"device": SELF, "scope": "session"}],
}


def _write_shape(root: Path, shape: str) -> None:
    """Write one real row shape for ``URL`` into ``root/auth.db``, then close it."""
    auth = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        storage = McpTokenStorage(URL, auth)

        def put(token: dict[str, Any]) -> None:
            asyncio.run(storage.set_tokens(OAuthToken.model_validate(token)))

        if shape == "registration-only":
            # What the SDK leaves behind on first discovery: a client, no tokens.
            storage.seed_client_info("synthetic-client")
        elif shape == "dead":
            put({"access_token": "synthetic-access", "refresh_token": "synthetic-refresh"})
            assert storage.mark_grant_dead(rejected_refresh_token="synthetic-refresh")
        elif shape == "expired-access-only":
            put({"access_token": "synthetic-access", "expires_in": 0})
        elif shape == "refresh-present":
            put(
                {
                    "access_token": "synthetic-access",
                    "refresh_token": "synthetic-refresh",
                    "expires_in": 0,
                }
            )
        elif shape == "valid":
            put({"access_token": "synthetic-access", "expires_in": 3600})
        else:  # pragma: no cover — a typo in the parametrize list
            raise AssertionError(shape)
    finally:
        auth.close()


def _holder_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, placed: bool) -> Path:
    root = tmp_path / "cfg"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    net_store.save(_record(), root)
    if placed:
        _place(root)
    (root / "mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": {"type": "http", "url": URL}}}),
        encoding="utf-8",
    )
    return root


def _holder_row(root: Path, *, viewer: _FakeViewer) -> dict[str, Any]:
    fact = readiness.mcp_servers_fact(root)
    rows = readiness.mcp_credential_rows(
        HOLDER, _facts(mcp=fact), viewer=viewer, peer_label="holder"
    )
    assert len(rows) == 1
    return rows[0]


def test_registration_only_row_with_synced_share_borrows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The F-READY-1 report: the share works, so the row says it borrows."""
    root = _holder_root(tmp_path, monkeypatch, placed=True)
    _write_shape(root, "registration-only")
    mcp_state.record(
        NETWORK,
        credential_key_for_mcp(URL),
        state="synced",
        owner_device=OWNER,
        owner_name="macbook",
        root=root,
    )

    row = _holder_row(
        root, viewer=_FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT, holds_mcp=True)
    )

    assert row["ok"] is True, row
    # The verdict names the OWNER's store as the source, not just the placement
    # document: this viewer holds the login the borrow would be served from.
    assert "holds a shareable login for linear" in row["detail"]
    assert row["observed"]["shareable_here"] is True
    assert "sign in again" not in json.dumps(row)


def test_owner_share_with_no_login_in_the_store_is_not_a_borrow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-11-06: the placement promised a borrow this device cannot fund.

    The reported defect: ``ready`` said the peer borrows this device's login while
    the store the share path reads held nothing (a UI re-authentication left the
    row ``absent``), so the borrow then refused at ``no_local_credential``. The
    verdict now comes from that store, and the remedy is the exact command.
    """
    root = _holder_root(tmp_path, monkeypatch, placed=True)
    _write_shape(root, "registration-only")

    # ``root`` is this device's own config dir here, so the row can resolve the
    # name it would tell the operator to run (review R2/R2).
    row = _holder_row(
        root,
        viewer=_FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT, holds_mcp=False, root=root),
    )

    assert row["ok"] is False, row
    assert row["code"] == readiness.CODE_NO_CREDENTIAL
    assert "a borrow there would be refused" in row["detail"]
    # The command is the NAME the config lists, never the URL (agent review R1-1).
    assert "run `/mcp login linear` here first" in row["remedies"][0]
    assert row["observed"]["shareable_here"] is False
    # The old sentence must be gone: it promised a borrow from a device with no row.
    assert "borrows the login" not in row["detail"]


def test_registration_only_row_with_owner_expiry_names_the_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing local to repair, the owner's refusal sends the user to the OWNER."""
    root = _holder_root(tmp_path, monkeypatch, placed=True)
    _write_shape(root, "registration-only")
    mcp_state.record(
        NETWORK,
        credential_key_for_mcp(URL),
        state="expired",
        code="interactive_required",
        owner_device=OWNER,
        owner_name="macbook",
        root=root,
    )

    row = _holder_row(root, viewer=_FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT))

    assert row["ok"] is False
    assert row["code"] == readiness.CODE_OBSERVED_FAILURE
    assert row["remedies"] == ["sign in again on macbook"]
    assert "holder's stored login" not in row["detail"]


@pytest.mark.parametrize(
    "shape", ["registration-only", "dead", "expired-access-only", "refresh-present", "valid"]
)
def test_readiness_local_answer_matches_the_runtime(
    shape: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The share row answers the SHARE path's question, not the placement's.

    ``holds_grant`` is what ``lop network credential share mcp:<url>`` reads to
    decide it can lend (2026-11-06): a row is shareable whenever a grant was ever
    issued, including a tombstoned one, so the sentence is "holds a shareable
    login" exactly then and "nothing to serve from here" otherwise. That is a
    DIFFERENT question from ``server_has_stored_grant`` (would the runtime prefer
    the local grant), which is why the two are asserted separately here.
    """
    root = _holder_root(tmp_path, monkeypatch, placed=True)
    _write_shape(root, shape)
    auth = AuthStore(db_path=root / "auth.db", config_dir=root)
    try:
        runtime_uses_local = server_has_stored_grant(URL, auth)
        shareable_here = McpTokenStorage(URL, auth).holds_grant()
    finally:
        auth.close()

    row = _holder_row(
        root,
        viewer=_FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT, holds_mcp=shareable_here),
    )
    if runtime_uses_local:
        # A LOCAL grant the runtime would use answers first, so the row attributes
        # the server to it — as the peer's own login, or as the local repair when
        # its diagnostics say the grant is unavailable — and never to the share.
        assert "holds a shareable login" not in row["detail"], (shape, row)
        assert "borrows" not in row["detail"], (shape, row)
    else:
        shares_here = "holds a shareable login" in row["detail"]
        assert shares_here is shareable_here, (shape, row)
        assert row["ok"] is shareable_here, (shape, row)
        if not shareable_here:
            assert "no MCP login" in row["detail"], (shape, row)
    diagnostics = readiness.mcp_servers_fact(root)["servers"][0]["auth_diagnostics"]
    assert diagnostics["usable_grant"] is runtime_uses_local
    # The row itself still exists in every shape: ``has_row`` keeps meaning ANY row.
    assert diagnostics["has_row"] is True


def _old_node_server(**diagnostics: Any) -> dict[str, Any]:
    """A peer fact from a node that predates ``usable_grant`` (v0.90.14 shape)."""
    return {
        "name": "linear",
        "url": URL,
        "transport": "http",
        "has_row": True,
        "has_placement": True,
        "auth_diagnostics": {"has_row": True, "sharing_mode": "unavailable", **diagnostics},
    }


def test_old_node_without_usable_grant_absent_absent_is_no_row() -> None:
    server = _old_node_server(access_state="absent", refresh_presence="absent")
    rows = readiness.mcp_credential_rows(
        HOLDER,
        _facts(mcp={"servers": [server]}),
        viewer=_FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT, holds_mcp=True),
        peer_label="holder",
    )
    # The borrow branch: an old node's absent/absent shape is no row, so the
    # verdict falls through to the share this device holds (2026-11-06: and only
    # says so because the viewer's STORE answers True).
    assert rows[0]["ok"] is True and "holds a shareable login" in rows[0]["detail"], rows[0]


def test_old_node_real_expired_login_is_still_a_local_repair() -> None:
    """Negative control: the fallback must not swallow a REAL expired local login."""
    server = _old_node_server(access_state="expired", refresh_presence="absent")
    server["has_placement"] = False
    rows = readiness.mcp_credential_rows(
        HOLDER, _facts(mcp={"servers": [server]}), viewer=_FakeViewer(), peer_label="holder"
    )
    assert rows[0]["code"] == "local_grant_unavailable"
    assert rows[0]["remedies"] == ["sign in again on holder"]


@pytest.mark.parametrize(("shape", "login_here"), [("registration-only", False), ("valid", True)])
def test_shareable_ledger_counts_only_a_usable_login(
    shape: str, login_here: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import cli as net_cli

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, shape)

    rows = net_cli._shareable_servers(SELF)  # noqa: SLF001

    assert [row["login_here"] for row in rows] == [login_here]
    if not login_here:
        # The ledger names the server by its config KEY, the argument ``/mcp
        # login`` resolves (agent review R1-1).
        assert rows[0]["remedy"] == readiness.mcp_login_remedy(URL, name=rows[0]["server"])


@pytest.mark.parametrize(("shape", "offered"), [("registration-only", False), ("valid", True)])
def test_offer_serves_only_a_usable_login(
    shape: str, offered: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.credentials import offers

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, shape)

    keys = [row["key"] for row in offers.build_items(root) if row["kind"] == "mcp-rotating"]

    assert keys == ([credential_key_for_mcp(URL)] if offered else [])


def test_header_reference_server_takes_the_reference_path() -> None:
    """Slack's shape: an http server whose header names a secret, no auth block and
    no login row. Its question is whether the peer reports the ref present — not a read
    of this device's (possibly WAL-locked) auth.db, which answered "unknown"."""
    server = {
        "name": "slack",
        "url": "https://mcp.slack.example.test/mcp",
        "transport": "http",
        "has_row": False,
        "has_placement": False,
        "refs": [{"id": "SLACK_TOKEN", "set": True}],
    }
    rows = readiness.mcp_credential_rows(
        HOLDER,
        _facts(mcp={"servers": [server]}),
        viewer=_FakeViewer(holds_mcp=None),
        peer_label="holder",
    )
    assert rows[0]["ok"] is True, rows[0]
    assert "code" not in rows[0]
    assert rows[0]["observed"] == {"server": "slack", "refs": ["SLACK_TOKEN"]}
    assert readiness.render_check_lines(rows) == [
        "ok  readiness mcp_credential holder: Credential references for slack are present "
        "on holder; usability was not verified"
    ]


# ---------------------------------------------------------------------------
# Round 1 remediation: the viewer/owner side and the share seams (M1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shape", "held"),
    # A tombstoned grant is still the owner's ISSUED login: sharing it is how the
    # holder learns "sign in again on <owner>" (McpTokenStorage.holds_grant).
    [("registration-only", False), ("dead", True), ("valid", True)],
)
def test_viewer_holds_mcp_login_counts_only_an_issued_grant(
    shape: str, held: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, shape)
    viewer = readiness.ViewerFacts(root, device_id=OWNER)
    try:
        assert viewer.holds_mcp_login(URL) is held
    finally:
        viewer.close()


def test_registration_only_viewer_is_not_told_to_share_a_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reviewer's repro: same root, ledger said 'sign in here first' while the
    readiness row said 'this device holds a login … share it'. One answer now."""
    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, "registration-only")
    server = {"name": "linear", "url": URL, "transport": "http", "has_row": False}
    viewer = readiness.ViewerFacts(root, device_id=OWNER)
    try:
        rows = readiness.mcp_credential_rows(
            SimpleNamespace(device_id=SELF, name="peer"),
            _facts(mcp={"servers": [server]}),
            viewer=viewer,
            peer_label="peer",
        )
    finally:
        viewer.close()
    assert "holds a login" not in rows[0]["detail"], rows[0]
    assert rows[0]["code"] == readiness.CODE_NO_CREDENTIAL


@pytest.mark.parametrize(
    ("shape", "held"),
    # A tombstoned grant is still the owner's ISSUED login: sharing it is how the
    # holder learns "sign in again on <owner>" (McpTokenStorage.holds_grant).
    [("registration-only", False), ("dead", True), ("valid", True)],
)
def test_credential_here_and_shape_count_only_an_issued_grant(
    shape: str, held: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network.credentials import offers

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, shape)
    key = credential_key_for_mcp(URL)
    assert offers.credential_here(key, root) is held
    assert offers.shape_for_key(key, root) == ("mcp-rotating", "mcp-oauth", "")


def test_share_verb_refuses_a_registration_only_row_with_the_runnable_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-1: the refusal names a command that RESOLVES, and the same one everywhere."""
    from local_operator.network import cli as net_cli
    from local_operator.network.types import MeshRefusal

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, "registration-only")
    with pytest.raises(MeshRefusal) as refused:
        net_cli._require_local_credential(  # noqa: SLF001 — the share verb's own guard
            credential_key_for_mcp(URL), "mcp-oauth"
        )
    assert refused.value.code == "no_local_credential"
    # The server is configured here under the name "linear", so the command can
    # name it. ``/mcp login`` resolves a NAME (``mcp.grants.resolve_server`` →
    # ``manager.get_server_config``), never the URL (agent review R1-1).
    assert "run `/mcp login linear` here first" in refused.value.sentence
    # ONE spelling across the three surfaces (QA row 1): the share verb, the
    # readiness row and the ledger all compose ``mcp_login_remedy``.
    assert refused.value.sentence.endswith(readiness.mcp_login_remedy(URL, name="linear"))


def test_the_sign_in_clause_is_one_string_on_all_three_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA row 1, closed by construction: the share verb's refusal is captured and
    compared with the ledger row and the readiness row for the SAME server.

    Three surfaces compose ``mcp_login_remedy``; before this test nothing proved
    they agreed, because the refusal text was never captured.
    """
    from local_operator.network import cli as net_cli
    from local_operator.network.types import MeshRefusal

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, "registration-only")
    expected = readiness.mcp_login_remedy(URL, name="linear")

    with pytest.raises(MeshRefusal) as refused:
        net_cli._require_local_credential(  # noqa: SLF001 — the share verb's guard
            credential_key_for_mcp(URL), "mcp-oauth"
        )
    assert refused.value.sentence.endswith(expected)

    ledger = net_cli._shareable_servers(SELF)  # noqa: SLF001
    assert [row["remedy"] for row in ledger] == [expected]

    server = {"name": "linear", "url": URL, "transport": "http", "has_row": False}
    viewer = readiness.ViewerFacts(root, device_id=SELF)
    try:
        rows = readiness.mcp_credential_rows(
            SimpleNamespace(device_id=OWNER, name="peer"),
            _facts(mcp={"servers": [server]}),
            viewer=viewer,
            peer_label="peer",
        )
    finally:
        viewer.close()
    assert rows[0]["remedies"][0].startswith(expected)


@pytest.mark.parametrize(("shape", "granted"), [("registration-only", False), ("valid", True)])
def test_join_admission_recheck_places_only_an_issued_grant(
    shape: str, granted: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The relay's admission re-check (``_grant_pair_shares``) must not declare a
    share whose owner cannot mint the grant, even when the decision names it."""
    from local_operator.network import audit as audit_mod
    from local_operator.network import relay, types
    from local_operator.network.credentials import placement as placement_mod

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, shape)
    key = credential_key_for_mcp(URL)
    record = _record()
    audit = audit_mod.AuditLog(root)
    try:
        done, _reduced = relay._grant_pair_shares(  # noqa: SLF001 — the admission helper
            record,
            joiner_id=OWNER,
            decision=types.PairDecision(
                invite_id="inv_1", decision="admit", matched=True, shares=[key]
            ),
            # Offered out of band: the re-check is what must hold the line.
            offer_items=[{"key": key, "kind": "mcp-rotating", "label": "", "share": True}],
            owner_name="holder",
            root=root,
            audit=audit,
        )
    finally:
        audit.close()
    document = placement_mod.PlacementDocument.load(NETWORK, root, self_device=SELF)
    assert done == ([key] if granted else [])
    assert (document.entry(key) is not None) is granted


# ---------------------------------------------------------------------------
# Round 1 remediation: the header-ref path is only for an unshared server (M2)
# ---------------------------------------------------------------------------

REFS = [{"id": "LINEAR_TOKEN", "set": True}]


def _ref_server(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "linear",
        "url": URL,
        "transport": "http",
        "has_row": False,
        "has_placement": False,
        "refs": REFS,
    }
    base.update(over)
    return base


def _row_for(server: dict[str, Any], viewer: _FakeViewer) -> dict[str, Any]:
    rows = readiness.mcp_credential_rows(
        HOLDER, _facts(mcp={"servers": [server]}), viewer=viewer, peer_label="holder"
    )
    return rows[0]


def test_refs_with_a_dead_local_row_and_an_unpulled_share_stay_on_the_login_path() -> None:
    """Reviewer cell 1: refs + a tombstoned row + a share the holder has not pulled.
    The ref row hid this as ok; the login path names the repair."""
    row = _row_for(
        _ref_server(
            has_row=True,
            auth_diagnostics={
                "has_row": True,
                "usable_grant": False,
                "sharing_mode": "unavailable",
                "access_state": "dead",
                "refresh_presence": "present",
            },
        ),
        _FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT),
    )
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_NOT_SHARED, row


def test_refs_with_no_row_and_an_unpulled_share_report_the_pull_gap() -> None:
    row = _row_for(_ref_server(), _FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT))
    assert row["ok"] is False and row["code"] == readiness.CODE_NOT_SHARED, row
    assert "has not pulled the placement" in row["detail"]


def test_refs_with_a_placed_share_and_owner_expiry_report_the_owner() -> None:
    # A fresh refusal (the age rule is covered by its own tests below).
    evidence = {
        "state": "expired",
        "owner_device": OWNER,
        "owner_name": "macbook",
        "at": time.time() - 30,
    }
    row = _row_for(
        _ref_server(has_placement=True, auth_evidence=evidence),
        _FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT),
    )
    assert row["code"] == readiness.CODE_OBSERVED_FAILURE, row
    assert row["remedies"] == ["sign in again on macbook"]


# ---------------------------------------------------------------------------
# Round 1 remediation: a dead login with no share is a definite local repair (m1)
# ---------------------------------------------------------------------------


def test_dead_local_login_without_a_share_says_sign_in_again_on_the_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, "dead")
    row = _holder_row(root, viewer=_FakeViewer(holds_mcp=False))
    assert row["code"] == "local_grant_unavailable", row
    assert row["remedies"] == ["sign in again on holder"]


def test_dead_local_login_with_a_share_is_named_as_dead_not_borrowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-11-06: a share of a TOMBSTONED grant is not a working borrow.

    ``holds_grant`` keeps a dead row shareable on purpose, so placement and store
    both look fine — but every request a holder makes against it comes back telling
    it to sign in again on this device. The row says that, and its remedy is the
    same repair sentence the ledger and the share receipt print.
    """
    root = _holder_root(tmp_path, monkeypatch, placed=True)
    _write_shape(root, "dead")

    class _DeadLoginViewer(_FakeViewer):
        """Shareable (``holds_grant``) but not usable (``server_has_stored_grant``)."""

        def mcp_login_usable(self, url: str) -> bool | None:
            return False

    row = _holder_row(
        root,
        viewer=_DeadLoginViewer(device_id=OWNER, placement=OWNER_PLACEMENT, holds_mcp=True),
    )
    assert row["ok"] is False, row
    assert row["code"] == "local_grant_unavailable"
    assert "no longer valid" in row["detail"]
    assert readiness.MCP_DEAD_LOGIN_REMEDY in row["remedies"][0]


# ---------------------------------------------------------------------------
# n1 and Q2
# ---------------------------------------------------------------------------


def test_a_non_boolean_has_row_is_unknown_not_false() -> None:
    assert readiness.mcp_server_login_here({"has_row": 0}) is None
    assert readiness.mcp_server_login_here({"has_row": False}) is False
    assert readiness.mcp_server_login_here({"has_row": None}) is None


def test_ledger_omits_an_unshared_header_ref_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA Q2: a ``${REF}`` server is not a login, so the ledger must not say
    'sign in here first' for it; its credential travels as a secret share."""
    from local_operator.network import cli as net_cli

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    (root / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "slack": {
                        "type": "http",
                        "url": "https://mcp.slack.example.test/mcp",
                        "headers": {"Authorization": "Bearer ${SLACK_TOKEN}"},
                    },
                    "linear": {"type": "http", "url": URL},
                }
            }
        ),
        encoding="utf-8",
    )
    rows = net_cli._shareable_servers(SELF)  # noqa: SLF001
    assert [row["server"] for row in rows] == ["linear"]


# ---------------------------------------------------------------------------
# Round 2 remediation: any local row is OAuth evidence on the ref path (M1-r2)
# ---------------------------------------------------------------------------


def _ref_holder_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An OAuth server that ALSO carries a set ``${REF}`` header, no share anywhere."""
    from local_operator.network import mcpdefs

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    (root / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "linear": {
                        "type": "http",
                        "url": URL,
                        "headers": {"X-Workspace": "${LINEAR_WS}"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    # The ref is SET: the false green needs a resolving reference to appear.
    monkeypatch.setattr(mcpdefs, "reference_present", lambda _root, _ref: True)
    return root


@pytest.mark.parametrize(
    ("shape", "code", "remedy"),
    [
        ("dead", "local_grant_unavailable", "sign in again on holder"),
        ("registration-only", readiness.CODE_NO_CREDENTIAL, None),
    ],
)
def test_a_local_row_keeps_a_ref_server_on_the_login_path(
    shape: str,
    code: str,
    remedy: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _ref_holder_root(tmp_path, monkeypatch)
    _write_shape(root, shape)
    fact = readiness.mcp_servers_fact(root)
    assert fact["servers"][0]["refs"][0]["set"] is True  # the discriminating setup

    row = _holder_row(root, viewer=_FakeViewer(holds_mcp=False))

    assert row["ok"] is False and row["code"] == code, row
    assert "usability was not verified" not in row["detail"]
    if remedy is not None:
        assert row["remedies"] == [remedy]


@pytest.mark.parametrize("shape", ["dead", "registration-only"])
def test_the_ledger_keeps_a_ref_server_with_a_local_row(
    shape: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import cli as net_cli

    root = _ref_holder_root(tmp_path, monkeypatch)
    _write_shape(root, shape)
    rows = net_cli._shareable_servers(SELF)  # noqa: SLF001
    assert [row["server"] for row in rows] == ["linear"]
    assert rows[0]["login_here"] is False


# ---------------------------------------------------------------------------
# Round 2 remediation: a dead OWNER login says one thing on three surfaces (m1/Q3)
# ---------------------------------------------------------------------------


def test_a_dead_owner_login_reads_the_same_on_ledger_viewer_and_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    from local_operator.network import cli as net_cli

    root = _holder_root(tmp_path, monkeypatch, placed=False)
    _write_shape(root, "dead")
    # The one sentence plus the runnable repair for the server this device lists
    # under that name (``/mcp reauth`` = logout + login as one grant).
    remedy = readiness.mcp_dead_login_remedy(name="linear")
    assert readiness.MCP_DEAD_LOGIN_REMEDY in remedy

    # 1. Ledger: not "login held", not "sign in here first".
    ledger = net_cli._shareable_servers(SELF)  # noqa: SLF001
    assert ledger[0]["login_here"] is False and ledger[0]["login_dead"] is True
    assert ledger[0]["remedy"] == remedy
    assert "login no longer valid" in "\n".join(readiness.shareable_lines(ledger))

    # 2. Readiness viewer row for an unshared peer: not "holds a login … share it".
    server = {"name": "linear", "url": URL, "transport": "http", "has_row": False}
    viewer = readiness.ViewerFacts(root, device_id=SELF)
    try:
        rows = readiness.mcp_credential_rows(
            SimpleNamespace(device_id=OWNER, name="peer"),
            _facts(mcp={"servers": [server]}),
            viewer=viewer,
            peer_label="peer",
        )
    finally:
        viewer.close()
    assert "holds a login" not in rows[0]["detail"], rows[0]
    # The row names the share COMMAND and the device that runs it (2026-11-05):
    # the shared dead-login sentence, then the verb, spelled once by the module.
    assert rows[0]["remedies"] == [
        f"{remedy}, then on this device run `{readiness.mcp_share_command(URL, 'peer')}` "
        "(the share runs where the login is, not on peer)"
    ]

    # 3. The share still succeeds (the repair path) and its receipt says the same.
    record = net_store.load(NETWORK, root)
    record.members[1].name = "peer"
    net_store.save(record, root)
    monkeypatch.setattr(net_cli, "_apply_capability_change", lambda *_a, **_k: ({}, "test"))
    from local_operator.network import identity as identity_mod

    monkeypatch.setattr(
        identity_mod,
        "load",
        lambda *_a, **_k: SimpleNamespace(device_id=SELF, name="holder"),
    )
    rc = net_cli._cmd_credential(  # noqa: SLF001
        Namespace(
            credential_command="share",
            key=credential_key_for_mcp(URL),
            device="peer",
            network="",
            scope="",
            json=True,
        )
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["login_dead"] is True


# ---------------------------------------------------------------------------
# 2026-11-23: a recorded owner refusal is dated, and a stale one is not a verdict
# ---------------------------------------------------------------------------


def _expired_evidence(at: float | None) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "state": "expired",
        "code": "interactive_required",
        "owner_device": OWNER,
        "owner_name": "macbook",
    }
    if at is not None:
        evidence["at"] = at
    return evidence


def _evidence_row(evidence: dict[str, Any]) -> dict[str, Any]:
    return _row_for(
        _ref_server(has_placement=True, auth_evidence=evidence),
        _FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT),
    )


def test_fresh_owner_refusal_keeps_the_verdict_and_says_when() -> None:
    import time as _time

    at = _time.time() - 120
    row = _evidence_row(_expired_evidence(at))
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row
    clock = _time.strftime("%H:%M UTC", _time.gmtime(at))
    assert f"until then (refusal observed {clock}, 2 min ago)" in row["detail"], row["detail"]
    assert "sign in again — holder cannot borrow the login for linear" in row["detail"]
    assert row["remedies"] == ["sign in again on macbook"]
    # --json carries the same observation as the sentence, from the same reading.
    observed = row["observed"]
    assert observed["auth_evidence_at"] == _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime(at))
    assert observed["auth_evidence_fresh"] is True
    assert 110 <= observed["auth_evidence_age_s"] <= 180
    json.loads(json.dumps(row))  # the JSON surface serialises it as-is


# Literal offsets, not the constant: collection must not depend on the module
# shape, so RED on the base fails on the sentence rather than at import. 960 s
# sits just past the 900 s bound; 3245 s is the live row's age (54 min).
@pytest.mark.parametrize("at_offset", [960.0, 3245.0, None])
def test_stale_or_undated_owner_refusal_is_not_presented_as_live(
    at_offset: float | None,
) -> None:
    """Live 2026-11-23: a 54-minute-old ``interactive_required`` row read as a
    current "sign in again" while the owner's own client was authenticated."""
    import time as _time

    at = None if at_offset is None else _time.time() - at_offset
    row = _evidence_row(_expired_evidence(at))
    # Never weakened: a failed validation stays a failure with the same code.
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row
    assert "synced" not in json.dumps(row)
    assert "sign in again —" not in row["detail"]
    assert "last borrow of the login for linear" in row["detail"]
    # Design D2: one ask, no "re-check" (re-running `ready` returns this row).
    assert "which may be out of date; try the borrow again before anyone signs in on macbook" in (
        row["detail"]
    ), row["detail"]
    assert "re-check" not in row["detail"]
    assert row["observed"]["auth_evidence_fresh"] is False
    if at is None:
        assert "at a time that was not recorded" in row["detail"]
        # Design D6: unknown reads one way in --json, null for both fields.
        assert row["observed"]["auth_evidence_at"] is None
        assert row["observed"]["auth_evidence_age_s"] is None
    else:
        clock = _time.strftime("%H:%M UTC", _time.gmtime(at))
        assert f"was refused at {clock}" in row["detail"], row["detail"]
    assert "lop network mcp credentials --repair" in row["remedies"][0]
    assert "only if it is refused again" in row["remedies"][0]


def test_freshness_boundary_is_inclusive() -> None:
    now = 1_000_000.0
    edge = readiness.auth_evidence_observed(now - readiness.AUTH_EVIDENCE_FRESH_S, now=now)
    past = readiness.auth_evidence_observed(now - readiness.AUTH_EVIDENCE_FRESH_S - 1, now=now)
    assert edge["fresh"] is True and past["fresh"] is False
    # Peer clock ahead of ours: skew, not a future observation.
    assert readiness.auth_evidence_observed(now + 30, now=now)["age_s"] == 0
    assert readiness.auth_evidence_observed(now - 3 * 86400, now=now)["phrase"].endswith("3 d ago")


_UNDATED = {"at_utc": None, "age_s": None, "fresh": False, "phrase": ""}


def test_a_stamp_far_in_the_future_is_undated_not_fresh_forever() -> None:
    """Review R1-2: clamping every negative age to zero let a peer clock running
    days fast keep a refusal "under a minute ago" indefinitely."""
    now = 1_795_000_000.0
    # Ordinary skew (up to the bound) is still the fresh, clamped reading.
    for ahead in (30.0, 299.0, 300.0):
        seen = readiness.auth_evidence_observed(now + ahead, now=now)
        assert seen["fresh"] is True and seen["age_s"] == 0, (ahead, seen)
    # Past the bound: the same reading as no stamp at all.
    assert readiness.auth_evidence_observed(now + 301, now=now) == _UNDATED
    assert readiness.auth_evidence_observed(now + 3 * 86400, now=now) == _UNDATED
    assert readiness.auth_evidence_observed(float(2**53), now=now) == _UNDATED
    assert readiness.auth_evidence_observed(None, now=now) == _UNDATED


def test_a_future_dated_refusal_renders_the_undated_wording() -> None:
    import time as _time

    row = _evidence_row(_expired_evidence(_time.time() + 3 * 86400))
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE
    assert "at a time that was not recorded" in row["detail"], row["detail"]
    assert "sign in again —" not in row["detail"]
    assert row["observed"]["auth_evidence_fresh"] is False


def test_fresh_window_is_derived_from_the_interactive_grant_timeout() -> None:
    """Review R1-4: the mirror cannot drift from ``mcp.auth``'s constant."""
    from local_operator.mcp.auth import INTERACTIVE_GRANT_TIMEOUT_S

    assert readiness._INTERACTIVE_GRANT_TIMEOUT_S == INTERACTIVE_GRANT_TIMEOUT_S  # noqa: SLF001
    assert readiness.AUTH_EVIDENCE_FRESH_S == INTERACTIVE_GRANT_TIMEOUT_S + 300.0


def test_revoked_owner_evidence_is_untouched_by_the_age_rule() -> None:
    import time as _time

    def revoked(at: float) -> dict[str, Any]:
        row = _evidence_row({**_expired_evidence(at), "state": "revoked", "code": "not_a_holder"})
        row["observed"].pop("auth_evidence", None)
        return row

    fresh, stale = revoked(_time.time() - 60), revoked(_time.time() - 86400)
    assert fresh == stale
    assert "auth_evidence_at" not in fresh["observed"]


# ---------------------------------------------------------------------------
# 2026-11-23: the copied auth_diagnostics are the PEER's — the payload says so
# ---------------------------------------------------------------------------


def test_owner_share_row_names_whose_diagnostics_it_carries() -> None:
    """A healthy borrow: the borrower has no login of its own (its diagnostics say
    ``usable_grant: false``), this device holds a usable one. The verdict stays
    green; the payload names the diagnostics' device and this device's own answer,
    so the two cannot be read as one store contradicting itself."""

    class _UsableViewer(_FakeViewer):
        def mcp_login_usable(self, url: str) -> bool | None:
            return True

    peer_diagnostics = {
        "has_row": False,
        "usable_grant": False,
        "access_state": "absent",
        "refresh_presence": "absent",
        "identity_verified": False,
    }
    row = _row_for(
        _ref_server(has_placement=True, auth_diagnostics=peer_diagnostics),
        _UsableViewer(device_id=OWNER, placement=OWNER_PLACEMENT, holds_mcp=True),
    )
    assert row["ok"] is True, row
    assert "holds a shareable login for linear and shares it with holder" in row["detail"]
    observed = row["observed"]
    assert observed["shareable_here"] is True
    assert observed["local_grant_usable"] is True
    assert observed["auth_diagnostics"] == peer_diagnostics
    assert observed["auth_diagnostics_device"] == HOLDER.device_id


def test_owner_share_row_without_a_usable_probe_reports_unknown_not_true() -> None:
    row = _row_for(
        _ref_server(has_placement=True),
        _FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT, holds_mcp=True),
    )
    assert row["ok"] is True, row
    assert row["observed"]["local_grant_usable"] is None


def test_a_later_synced_borrow_outranks_an_older_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live 2026-11-23: rows refused at 17:05 UTC, then a session on the node
    borrowed the same servers successfully within the hour. The client writes
    ``synced`` on every successful borrow (``client._resolve_grant``), and the
    evidence document keeps ONE row per key, so the later success REPLACES the
    refusal: the ordering is the write order on that key, not a comparison of
    two rows — this cell pins that a replaced refusal never renders."""
    root = _holder_root(tmp_path, monkeypatch, placed=True)
    _write_shape(root, "registration-only")
    key = credential_key_for_mcp(URL)
    viewer = _FakeViewer(device_id=OWNER, placement=OWNER_PLACEMENT)
    mcp_state.record(
        NETWORK,
        key,
        state="expired",
        code="interactive_required",
        owner_device=OWNER,
        owner_name="macbook",
        root=root,
    )
    assert _holder_row(root, viewer=viewer)["code"] == readiness.CODE_OBSERVED_FAILURE
    mcp_state.record(
        NETWORK, key, state="synced", owner_device=OWNER, owner_name="macbook", root=root
    )
    assert mcp_state.load(NETWORK, root)[key]["state"] == "synced"
    row = _holder_row(root, viewer=viewer)
    assert row.get("code") != readiness.CODE_OBSERVED_FAILURE, row
    assert "sign in again" not in row["detail"]
    assert "was refused" not in row["detail"]
