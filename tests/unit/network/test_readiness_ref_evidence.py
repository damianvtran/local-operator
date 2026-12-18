"""Per-reference MCP readiness reads the peer's recorded sync outcome (2026-12-18).

THE FALSE GREEN: a stdio/header-ref server whose every ``${NAME}`` resolved in
the peer's store read ``ok=True`` ("references present") even when the peer's
own durable ``mcp_state`` evidence recorded the OWNER refusing the last sync of
that shared secret. These tests pin both halves:

* the PEER fact (``mcp_servers_fact``) attaches the value-free evidence row only
  for a share this device holds, does not own, and whose evidence names the
  same owner; and
* the VIEWER row (``mcp_credential_rows``) turns a refusal into
  ``observed_failure`` (definite when fresh, hedged when stale/undated), dates a
  synced record, and leaves every other branch byte-identical.

All ids are synthetic; no value is read anywhere (negative control below).
"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import readiness
from local_operator.network import store as net_store
from local_operator.network.credentials import mcp_state
from local_operator.network.credentials.types import credential_key_for_secret
from tests.unit.mcp.test_credential_status import NETWORK
from tests.unit.mcp.test_credential_status import PEER as OWNER
from tests.unit.mcp.test_credential_status import SELF, _place, _record
from tests.unit.network.test_readiness import _facts, _FakeViewer

REF = "NOTES_TOKEN"
SENTINEL = "SENTINEL-REF-VALUE-NEVER-READ"
HOLDER = type("Member", (), {"device_id": "d_" + "3" * 32})()
PRESENT = "Credential references for notes are present on holder; usability was not verified"


# ---------------------------------------------------------------------------
# Viewer side: synthetic peer facts.
# ---------------------------------------------------------------------------


def _evidence(state: str, *, code: str = "", at: float | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "state": state,
        "code": code,
        "owner_device": OWNER,
        "owner_name": "macbook",
    }
    if at is not None:
        row["at"] = at
    return row


def _stdio(*refs: dict[str, Any], **over: Any) -> dict[str, Any]:
    server: dict[str, Any] = {
        "name": "notes",
        "url": "",
        "transport": "stdio",
        "has_row": None,
        "has_placement": False,
        "refs": list(refs),
        "literal_keys": [],
    }
    server.update(over)
    return server


def _ref(ref_id: str = REF, *, set_: Any = True, evidence: dict[str, Any] | None = None):
    row: dict[str, Any] = {
        "id": ref_id,
        "bindings": [{"field": "env", "key": ref_id}],
        "set": set_,
    }
    if evidence is not None:
        row["evidence"] = evidence
    return row


def _row(server: dict[str, Any]) -> dict[str, Any]:
    rows = readiness.mcp_credential_rows(
        HOLDER,
        _facts(mcp={"servers": [server]}),
        viewer=_FakeViewer(),
        peer_label="holder",
    )
    assert len(rows) == 1, rows
    return rows[0]


def test_fresh_refusal_is_an_observed_failure_not_a_green() -> None:
    """RED on base 94e6427b: this row read ok=True "references present"."""
    at = time.time() - 120
    row = _row(_stdio(_ref(evidence=_evidence("revoked", code="not_a_holder", at=at))))
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row
    clock = time.strftime("%H:%M UTC", time.gmtime(at))
    assert row["detail"] == (
        "holder cannot use the shared NOTES_TOKEN for notes: macbook refused its last "
        f"sync (refusal observed {clock}, 2 min ago)"
    )
    assert row["remedies"] == [
        "on macbook, check that NOTES_TOKEN is still set and shared with holder, then run "
        "`lop network mcp credentials --repair` there"
    ]
    (reading,) = row["observed"]["ref_evidence"]
    assert reading["id"] == REF and reading["state"] == "revoked"
    assert reading["code"] == "not_a_holder" and reading["fresh"] is True
    assert reading["at_utc"] == time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))
    assert 110 <= reading["age_s"] <= 180
    # Existing observed keys unchanged; the new one is additive.
    assert row["observed"]["server"] == "notes" and row["observed"]["refs"] == [REF]
    json.loads(json.dumps(row))


@pytest.mark.parametrize(
    ("state", "code"),
    [
        ("expired", "no_local_credential"),
        ("unauthorized", "grant_invalid"),
        ("unavailable", "not_copyable"),
        ("unavailable", "some_future_refusal"),
    ],
)
def test_every_refusal_state_fails_closed(state: str, code: str) -> None:
    row = _row(_stdio(_ref(evidence=_evidence(state, code=code, at=time.time() - 30))))
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row


@pytest.mark.parametrize(
    "evidence",
    [
        _evidence("unavailable", code="owner_offline", at=1.0),
        _evidence("unavailable", code="owner_unreachable", at=1.0),
        _evidence("unavailable", code="", at=1.0),
        {**_evidence("held", at=1.0), "until": 9e12},
    ],
)
def test_absence_and_hold_are_not_refusals(evidence: dict[str, Any]) -> None:
    evidence = {**evidence, "at": time.time() - 10}
    row = _row(_stdio(_ref(evidence=evidence)))
    assert row["ok"] is True, row
    # Unchanged #5020 presence-only row: same sentence, same observed keys.
    assert row["detail"] == PRESENT
    assert row["observed"] == {"server": "notes", "refs": [REF]}


def test_later_synced_evidence_clears_and_dates_the_row() -> None:
    at = time.time() - 300
    row = _row(_stdio(_ref(evidence=_evidence("synced", at=at))))
    assert row["ok"] is True and not row.get("code"), row
    clock = time.strftime("%H:%M UTC", time.gmtime(at))
    assert row["detail"] == (
        "Credential references for notes are present on holder; its copy of NOTES_TOKEN "
        f"from macbook was last accepted at {clock}, 5 min ago; use by the MCP server "
        "was not verified"
    )
    assert "usable" not in row["detail"]
    assert row["observed"]["ref_evidence"][0]["state"] == "synced"


@pytest.mark.parametrize(("offset", "dated"), [(3245.0, True), (None, False), (-86400.0, False)])
def test_stale_or_undated_accepted_is_hedged(offset: float | None, dated: bool) -> None:
    at = None if offset is None else time.time() - offset
    row = _row(_stdio(_ref(evidence=_evidence("synced", at=at))))
    assert row["ok"] is True
    assert "which may be out of date" in row["detail"], row["detail"]
    assert ("not recorded" in row["detail"]) is (not dated)
    if dated:
        assert "54 min ago, which may be out of date" in row["detail"], row["detail"]


# 960 s sits just past the 900 s freshness bound; 3245 s is 54 min; -86400 is a
# stamp a day AHEAD of this clock (peer skew), which must read as undated.
@pytest.mark.parametrize(
    ("offset", "dated"),
    [(960.0, True), (3245.0, True), (None, False), (-86400.0, False)],
)
def test_stale_or_undated_refusal_still_fails_but_is_hedged(
    offset: float | None, dated: bool
) -> None:
    at = None if offset is None else time.time() - offset
    row = _row(_stdio(_ref(evidence=_evidence("expired", code="no_local_credential", at=at))))
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row
    assert "which may be out of date" in row["detail"]
    assert "cannot use" not in row["detail"]
    if dated:
        assert "was refused at " in row["detail"] and " ago, which may" in row["detail"]
    else:
        assert "was refused at a time that was not recorded" in row["detail"]
        assert row["observed"]["ref_evidence"][0]["at_utc"] is None
        assert row["observed"]["ref_evidence"][0]["age_s"] is None
    assert row["remedies"] == ["on holder, run `lop network mcp credentials --repair` to try again"]


def test_one_fresh_refusal_among_several_refs_names_only_it() -> None:
    now = time.time()
    row = _row(
        _stdio(
            _ref("A_TOKEN", evidence=_evidence("synced", at=now - 10)),
            _ref("B_TOKEN", evidence=_evidence("revoked", code="revoked", at=now - 20)),
            _ref("C_TOKEN"),
        )
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE
    assert "shared B_TOKEN for notes" in row["detail"]
    assert "A_TOKEN" not in row["detail"]
    assert [item["id"] for item in row["observed"]["ref_evidence"]] == [
        "A_TOKEN",
        "B_TOKEN",
    ]


def test_no_evidence_keeps_the_presence_only_row() -> None:
    row = _row(_stdio(_ref()))
    assert row["ok"] is True and row["detail"] == PRESENT
    assert row["observed"] == {"server": "notes", "refs": [REF]}


@pytest.mark.parametrize("set_", [None, False])
def test_unset_or_unreadable_refs_keep_their_branch_despite_evidence(set_: Any) -> None:
    """Evidence only reads in the all-set branch; missing/unknown are unchanged."""
    refusal = _evidence("revoked", code="not_a_holder", at=time.time() - 5)
    with_evidence = _row(_stdio(_ref(set_=set_, evidence=refusal)))
    without = _row(_stdio(_ref(set_=set_)))
    assert with_evidence == without
    assert with_evidence["code"] == readiness.CODE_NO_CREDENTIAL
    assert "ref_evidence" not in with_evidence["observed"]


def test_literal_only_row_is_unchanged() -> None:
    row = _row(
        _stdio(
            literal_keys=[{"server": "notes", "field": "env", "key": "TOKEN", "has_value": True}]
        )
    )
    assert row["code"] == readiness.CODE_NO_CREDENTIAL
    assert "still holds its credentials as literal values (env.TOKEN)" in row["detail"]


def test_render_check_lines_reads_each_state() -> None:
    now = time.time()
    fresh = _row(_stdio(_ref(evidence=_evidence("revoked", code="revoked", at=now - 60))))
    stale = _row(_stdio(_ref(evidence=_evidence("revoked", code="revoked", at=now - 3600))))
    accepted = _row(_stdio(_ref(evidence=_evidence("synced", at=now - 60))))
    present = _row(_stdio(_ref()))
    lines = readiness.render_check_lines([fresh, stale, accepted, present])
    text = "\n".join(lines)
    assert "holder cannot use the shared NOTES_TOKEN for notes: macbook refused" in text
    assert "was refused at" in text and "which may be out of date" in text
    assert "was last accepted at" in text
    assert PRESENT in text
    # Fresh and stale rows read as failures, accepted/present as passes.
    head = [line for line in lines if not line.startswith(" ")]
    assert len(head) == 4
    assert head[0].split()[0] == head[1].split()[0] != head[2].split()[0] == head[3].split()[0]


# ---------------------------------------------------------------------------
# Peer side: the real fact from an isolated root.
# ---------------------------------------------------------------------------


def _peer_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owner: str = OWNER,
    holder: bool = True,
    placed: bool = True,
    real_store: bool = False,
) -> Path:
    from local_operator.network import mcpdefs

    root = tmp_path / "cfg"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    net_store.save(_record(), root)
    if placed:
        _place(
            root,
            credential_key_for_secret(REF),
            owner=owner,
            holder=holder,
            kind="store-secret",
        )
    (root / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"notes": {"command": "/bin/echo", "env": {"T": "${" + REF + "}"}}}}
        ),
        encoding="utf-8",
    )
    if real_store:
        # A real encrypted store holding a synthetic value: presence is its
        # ``describe`` (metadata only), which the negative control relies on.
        from local_operator.secrets import access

        secret_store = access.open_store(root, create=True)
        secret_store.initialize()
        secret_store.set(REF, SENTINEL.encode())
    else:
        # Presence pinned so these cases do not depend on store creation.
        monkeypatch.setattr(mcpdefs, "reference_present", lambda _root, _ref: True)
    return root


def _fact_ref(root: Path) -> dict[str, Any]:
    (server,) = readiness.mcp_servers_fact(root)["servers"]
    (ref,) = server["refs"]
    return ref


def test_peer_fact_attaches_owner_matched_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _peer_root(tmp_path, monkeypatch)
    mcp_state.record(
        NETWORK,
        credential_key_for_secret(REF),
        state="revoked",
        code="not_a_holder",
        owner_device=OWNER,
        owner_name="macbook",
        root=root,
    )
    ref = _fact_ref(root)
    assert ref["set"] is True
    assert set(ref["evidence"]) == {"state", "code", "owner_device", "owner_name", "at"}
    assert ref["evidence"]["state"] == "revoked" and ref["evidence"]["owner_device"] == OWNER
    # And the viewer reads it end to end as a fresh refusal.
    row = _row({**readiness.mcp_servers_fact(root)["servers"][0], "name": "notes"})
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE


def test_peer_fact_later_synced_replaces_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _peer_root(tmp_path, monkeypatch)
    key = credential_key_for_secret(REF)
    mcp_state.record(NETWORK, key, state="revoked", code="revoked", owner_device=OWNER, root=root)
    mcp_state.record(NETWORK, key, state="synced", owner_device=OWNER, root=root)
    assert _fact_ref(root)["evidence"]["state"] == "synced"
    assert _row(readiness.mcp_servers_fact(root)["servers"][0])["ok"] is True


@pytest.mark.parametrize(
    ("case", "evidence_owner"),
    [
        ("evidence-from-another-owner", "d_" + "9" * 32),
        ("self-owned-share", SELF),
        ("not-a-holder", OWNER),
        ("no-placement", OWNER),
        ("no-evidence", None),
    ],
)
def test_peer_fact_omits_evidence_outside_the_guard(
    case: str,
    evidence_owner: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _peer_root(
        tmp_path,
        monkeypatch,
        owner=SELF if case == "self-owned-share" else OWNER,
        holder=case != "not-a-holder",
        placed=case != "no-placement",
    )
    if evidence_owner is not None:
        mcp_state.record(
            NETWORK,
            credential_key_for_secret(REF),
            state="revoked",
            code="not_a_holder",
            owner_device=evidence_owner,
            root=root,
        )
    ref = _fact_ref(root)
    assert "evidence" not in ref, (case, ref)
    assert _row(readiness.mcp_servers_fact(root)["servers"][0])["detail"] == PRESENT


@pytest.mark.parametrize("payload", ["{not json", json.dumps([1, 2]), json.dumps({"entries": 3})])
def test_peer_fact_unreadable_evidence_reads_as_none(
    payload: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _peer_root(tmp_path, monkeypatch)
    path = mcp_state.mcp_auth_path(NETWORK, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    assert "evidence" not in _fact_ref(root)


def test_fact_and_row_never_dial_or_read_a_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: evidence is a file read, never a dial or a value read."""
    from local_operator.secrets.store import SecretStore

    root = _peer_root(tmp_path, monkeypatch, real_store=True)
    mcp_state.record(
        NETWORK,
        credential_key_for_secret(REF),
        state="expired",
        code="no_local_credential",
        owner_device=OWNER,
        owner_name="macbook",
        root=root,
    )

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("readiness must not dial or read a secret value")

    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(SecretStore, "get", boom)
    monkeypatch.setattr(SecretStore, "read_for_copy", boom)
    fact = readiness.mcp_servers_fact(root, read_only=True)
    assert fact["servers"][0]["refs"][0]["set"] is True  # the real store answered
    row = _row(fact["servers"][0])
    assert SENTINEL not in json.dumps(fact) and SENTINEL not in json.dumps(row)
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE
    assert row["observed"]["ref_evidence"][0]["state"] == "expired"
