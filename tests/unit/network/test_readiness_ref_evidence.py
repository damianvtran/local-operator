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
    # R2-m1: the published evidence is exactly the closed field list; the
    # reading's network stays local (the repair reads it, a peer never does).
    assert set(ref["evidence"]) == set(readiness._REF_EVIDENCE_FIELDS)
    assert "network_id" not in ref["evidence"]
    local = readiness.latest_ref_evidence(root, REF)
    assert local is not None and local["network_id"] == NETWORK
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
    # Readiness is read-only even though repair now re-pulls a refused ref (R1-M1):
    # neither the pull primitive nor the CLI relay seam may run from here.
    from local_operator.network import cli as net_cli
    from local_operator.network.credentials import sync

    monkeypatch.setattr(sync.SyncEngine, "pull_now", boom)
    monkeypatch.setattr(net_cli, "_relay_answer", boom)
    monkeypatch.setattr(net_cli, "_direct_copy_pull", boom)
    fact = readiness.mcp_servers_fact(root, read_only=True)
    assert fact["servers"][0]["refs"][0]["set"] is True  # the real store answered
    row = _row(fact["servers"][0])
    assert SENTINEL not in json.dumps(fact) and SENTINEL not in json.dumps(row)
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE
    assert row["observed"]["ref_evidence"][0]["state"] == "expired"


# ---------------------------------------------------------------------------
# Review round 1 (2026-12-18): mixed evidence, every network, typed fields.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "b_evidence",
    [
        None,
        _evidence("unavailable", code="owner_offline"),
        _evidence("unavailable", code="owner_unreachable"),
        _evidence("unavailable", code=""),
        {**_evidence("held"), "until": 9e12},
    ],
    ids=["none", "owner_offline", "owner_unreachable", "unavailable-blank", "held"],
)
def test_mixed_evidence_keeps_the_presence_only_row(b_evidence: dict[str, Any] | None) -> None:
    """M-1/D1, RED on f443f560: one synced ref read the whole server as accepted."""
    now = time.time()
    if b_evidence is not None:
        b_evidence = {**b_evidence, "at": now - 10}
    row = _row(
        _stdio(
            _ref("A_TOKEN", evidence=_evidence("synced", at=now - 60)),
            _ref("B_TOKEN", evidence=b_evidence),
        )
    )
    assert row["ok"] is True and row.get("code") is None, row
    assert row["detail"] == PRESENT  # the #5020 sentence, byte for byte
    assert row["remedies"] == []
    assert row["observed"]["server"] == "notes"
    assert row["observed"]["refs"] == ["A_TOKEN", "B_TOKEN"]
    readings = row["observed"]["ref_evidence"]
    assert readings[0]["id"] == "A_TOKEN" and readings[0]["state"] == "synced"
    assert [reading["id"] for reading in readings] == (
        ["A_TOKEN"] if b_evidence is None else ["A_TOKEN", "B_TOKEN"]
    )


def test_every_ref_synced_keeps_the_accepted_row_naming_each() -> None:
    now = time.time()
    row = _row(
        _stdio(
            _ref("A_TOKEN", evidence=_evidence("synced", at=now - 60)),
            _ref("B_TOKEN", evidence=_evidence("synced", at=now - 30)),
        )
    )
    assert row["ok"] is True
    assert "its copy of A_TOKEN, B_TOKEN from macbook was last accepted" in row["detail"]


@pytest.mark.parametrize(
    ("evidence", "refused"),
    [
        ({"state": "revoked"}, True),
        ({"state": "expired"}, True),
        ({"state": "unauthorized", "code": "grant_invalid"}, True),
        ({"state": "unavailable", "code": "not_copyable"}, True),
        ({"state": "unavailable", "code": "apply_failed"}, True),
        ({"state": "unavailable", "code": "owner_offline"}, False),
        ({"state": "unavailable", "code": "owner_unreachable"}, False),
        ({"state": "unavailable", "code": ""}, False),
        ({"state": "held"}, False),
        ({"state": "synced"}, False),
        ({"state": ["revoked"]}, False),
        ({"state": "unavailable", "code": ["owner_offline"]}, False),
        (None, False),
    ],
)
def test_ref_evidence_refused_is_the_shared_predicate(
    evidence: dict[str, Any] | None, refused: bool
) -> None:
    assert readiness.ref_evidence_refused(evidence) is refused


def test_non_string_evidence_fields_are_dropped_not_stringified() -> None:
    """R1-n2: ``{"code": ["x"]}`` must not reach the row as ``"['x']"``."""
    evidence = {**_evidence("revoked", at=time.time() - 30), "code": ["x"], "owner_name": 7}
    row = _row(_stdio(_ref(evidence=evidence)))
    assert row["ok"] is False
    (reading,) = row["observed"]["ref_evidence"]
    assert reading["code"] == ""
    assert "['x']" not in json.dumps(row)
    # owner_name (an int) is dropped, so the sentence falls back to the device id.
    assert f": {OWNER} refused its last sync" in row["detail"], row["detail"]


def test_peer_fact_drops_non_string_evidence_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _peer_root(tmp_path, monkeypatch)
    path = mcp_state.mcp_auth_path(NETWORK, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "entries": {
                    credential_key_for_secret(REF): {
                        "state": "revoked",
                        "code": ["x"],
                        "owner_device": OWNER,
                        "owner_name": {"n": 1},
                        "at": "soon",
                        # Never read from the file: the flag is computed (R3-M1).
                        "retry_here": "nope",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    evidence = _fact_ref(root)["evidence"]
    assert evidence == {"state": "revoked", "owner_device": OWNER, "retry_here": True}


SECOND = "n_" + "b" * 24


OTHER_OWNER = "d_" + "4" * 32


def _second_network(root: Path, *, name: str, holder: bool, owner: str = OWNER) -> None:
    """A second network record carrying the same secret (owned by ``owner``)."""
    from local_operator.network.credentials import placement as placement_mod

    record = _record()
    record.network_id = SECOND
    record.name = name
    net_store.save(record, root)
    with placement_mod.mutate(SECOND, root=root, self_device=owner) as document:
        document.declare(
            credential_key_for_secret(REF),
            owner_device=owner,
            owner_device_name="macbook" if owner == OWNER else "desktop",
            provider="secret",
            kind="store-secret",
            by=owner,
        )
        if holder:
            document.grant(credential_key_for_secret(REF), SELF, by=owner)


def _record_in(
    network_id: str,
    root: Path,
    state: str,
    *,
    at: float | None,
    code: str = "",
    owner: str = OWNER,
) -> None:
    mcp_state.record(
        network_id,
        credential_key_for_secret(REF),
        state=state,
        code=code,
        owner_device=owner,
        owner_name="macbook" if owner == OWNER else "desktop",
        root=root,
    )
    # ``record`` stamps now; pin the stamp so "most recent" is deterministic
    # (``None``: an undated row, which sorts oldest).
    path = mcp_state.mcp_auth_path(network_id, root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if at is None:
        payload["entries"][credential_key_for_secret(REF)].pop("at", None)
    else:
        payload["entries"][credential_key_for_secret(REF)]["at"] = at
    path.write_text(json.dumps(payload), encoding="utf-8")


def _local(root: Path) -> dict[str, Any]:
    """The LOCAL reading (with its ``network_id``), as the repair sees it."""
    evidence = readiness.latest_ref_evidence(root, REF)
    assert evidence is not None
    return evidence


# The first record is "home-net"; "a-net" sorts BEFORE it and "z-net" after, so
# each case runs with the second network first and last in ``list_networks``.
ORDERS = pytest.mark.parametrize("second_name", ["a-net", "z-net"])


@ORDERS
def test_multi_network_refusal_behind_a_non_holder_network_still_fails(
    second_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-M2, RED on f443f560 for ``a-net``: the first network hid the refusal."""
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=False)
    # This device holds the share only in home-net; it is refused there.
    _record_in(NETWORK, root, "revoked", code="not_a_holder", at=time.time() - 30)
    # Evidence in a network where this device is NOT a holder never counts, not
    # even a newer ``synced``.
    _record_in(SECOND, root, "synced", at=time.time() - 5)
    evidence = _local(root)
    assert evidence["state"] == "revoked" and evidence["network_id"] == NETWORK
    row = _row(readiness.mcp_servers_fact(root)["servers"][0])
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row


@ORDERS
@pytest.mark.parametrize("refused_in", ["home", "second"])
def test_multi_network_refusal_from_another_owner_wins_over_a_later_synced(
    second_name: str, refused_in: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 (b): two OWNERS are two claims; one refusing keeps the row red."""
    refusal_owner = OTHER_OWNER if refused_in == "second" else OWNER
    synced_owner = OWNER if refused_in == "second" else OTHER_OWNER
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True, owner=OTHER_OWNER)
    refused, synced = (NETWORK, SECOND) if refused_in == "home" else (SECOND, NETWORK)
    _record_in(
        refused,
        root,
        "unauthorized",
        code="grant_invalid",
        at=time.time() - 30 * 86400,
        owner=refusal_owner,
    )
    _record_in(synced, root, "synced", at=time.time() - 5, owner=synced_owner)
    evidence = _local(root)
    assert evidence["state"] == "unauthorized" and evidence["network_id"] == refused
    assert evidence["owner_device"] == refusal_owner
    row = _row(readiness.mcp_servers_fact(root)["servers"][0])
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row


@ORDERS
@pytest.mark.parametrize("refused_in", ["home", "second"])
def test_multi_network_same_owner_later_synced_clears_an_old_refusal(
    second_name: str, refused_in: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 (a), RED on 46ccf6e: a 30-day refusal outranked a 5 s sync."""
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True)
    refused, synced = (NETWORK, SECOND) if refused_in == "home" else (SECOND, NETWORK)
    _record_in(refused, root, "revoked", code="not_a_holder", at=time.time() - 30 * 86400)
    _record_in(synced, root, "synced", at=time.time() - 5)
    evidence = _local(root)
    assert evidence["state"] == "synced" and evidence["network_id"] == synced
    row = _row(readiness.mcp_servers_fact(root)["servers"][0])
    assert row["ok"] is True and not row.get("code"), row
    assert "last accepted" in row["detail"]


@ORDERS
@pytest.mark.parametrize("refused_in", ["home", "second"])
def test_multi_network_same_owner_newer_refusal_still_wins(
    second_name: str, refused_in: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 (c) / manager (4): an OLDER synced — a delayed old-generation
    reply recorded with an earlier stamp — never clears a newer refusal."""
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True)
    refused, synced = (NETWORK, SECOND) if refused_in == "home" else (SECOND, NETWORK)
    _record_in(refused, root, "revoked", code="not_a_holder", at=time.time() - 60)
    _record_in(synced, root, "synced", at=time.time() - 600)
    evidence = _local(root)
    assert evidence["state"] == "revoked" and evidence["network_id"] == refused
    row = _row(readiness.mcp_servers_fact(root)["servers"][0])
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row


@ORDERS
@pytest.mark.parametrize("refused_in", ["home", "second"])
def test_multi_network_same_owner_undated_refusal_yields_to_dated_synced(
    second_name: str, refused_in: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2 (d): undated sorts oldest, so a dated synced from the owner wins."""
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True)
    refused, synced = (NETWORK, SECOND) if refused_in == "home" else (SECOND, NETWORK)
    _record_in(refused, root, "expired", code="no_local_credential", at=None)
    _record_in(synced, root, "synced", at=time.time() - 3 * 86400)
    evidence = _local(root)
    assert evidence["state"] == "synced" and evidence["network_id"] == synced
    assert _row(readiness.mcp_servers_fact(root)["servers"][0])["ok"] is True


def _reading(state: str, at: float, owner: str, network: str, code: str = "") -> dict[str, Any]:
    row: dict[str, Any] = {"state": state, "owner_device": owner, "network_id": network}
    if code:
        row["code"] = code
    if at:
        row["at"] = at
    return row


@pytest.mark.parametrize(
    ("readings", "expected"),
    [
        # same owner: newest dated verdict
        ([("revoked", 100, "A", "n1"), ("synced", 200, "A", "n2")], ("synced", "n2")),
        ([("revoked", 300, "A", "n1"), ("synced", 200, "A", "n2")], ("revoked", "n1")),
        ([("revoked", 0, "A", "n1"), ("synced", 200, "A", "n2")], ("synced", "n2")),
        # exact tie: the closed direction
        ([("revoked", 200, "A", "n1"), ("synced", 200, "A", "n2")], ("revoked", "n1")),
        # different owners: any owner's refusal wins, the newest such
        ([("revoked", 100, "A", "n1"), ("synced", 200, "B", "n2")], ("revoked", "n1")),
        (
            [("revoked", 100, "A", "n1"), ("expired", 150, "B", "n2"), ("synced", 900, "A", "n3")],
            ("expired", "n2"),
        ),
        # no refusal: newest synced
        ([("synced", 100, "A", "n1"), ("synced", 200, "B", "n2")], ("synced", "n2")),
        # a non-verdict never displaces a verdict, however new
        ([("synced", 100, "A", "n1"), ("held", 900, "A", "n2")], ("synced", "n1")),
        ([("revoked", 100, "A", "n1"), ("unavailable", 900, "A", "n2")], ("revoked", "n1")),
        # only non-verdicts: the newest
        ([("held", 100, "A", "n1"), ("unavailable", 200, "A", "n2")], ("unavailable", "n2")),
    ],
)
def test_ref_reading_selection_is_per_owner_and_order_independent(
    readings: list[tuple[str, float, str, str]], expected: tuple[str, str]
) -> None:
    import itertools

    rows = [
        _reading(
            state,
            at,
            owner,
            network,
            code="owner_offline" if state == "unavailable" else "",
        )
        for state, at, owner, network in readings
    ]
    for permutation in itertools.permutations(rows):
        chosen = readiness._select_ref_reading([dict(row) for row in permutation])
        assert chosen is not None
        assert (chosen["state"], chosen["network_id"]) == expected, permutation


@ORDERS
@pytest.mark.parametrize("newer_in", ["home", "second"])
def test_multi_network_synced_in_both_reads_the_latest(
    second_name: str, newer_in: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True)
    newer, older = (NETWORK, SECOND) if newer_in == "home" else (SECOND, NETWORK)
    newest_at = time.time() - 60
    _record_in(older, root, "synced", at=time.time() - 3000)
    _record_in(newer, root, "synced", at=newest_at)
    evidence = _local(root)
    assert evidence["state"] == "synced" and evidence["network_id"] == newer
    assert evidence["at"] == newest_at
    row = _row(readiness.mcp_servers_fact(root)["servers"][0])
    assert row["ok"] is True and "1 min ago" in row["detail"], row


def test_network_list_is_read_once_per_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-n1: two servers referencing secrets read the network list once."""
    root = _peer_root(tmp_path, monkeypatch)
    (root / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "notes": {"command": "/bin/echo", "env": {"T": "${" + REF + "}"}},
                    "wiki": {"command": "/bin/echo", "env": {"W": "${WIKI_TOKEN}"}},
                }
            }
        ),
        encoding="utf-8",
    )
    calls: list[int] = []
    real = net_store.list_networks

    def counting(*args: Any, **kwargs: Any) -> Any:
        import traceback

        if any(frame.name == "networks" for frame in traceback.extract_stack()):
            calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(net_store, "list_networks", counting)
    readiness.mcp_servers_fact(root)
    assert len(calls) == 1


@ORDERS
def test_a_delayed_old_reply_does_not_clear_a_newer_same_owner_refusal(
    second_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 2: a ``synced`` stamped BEFORE the owner's refusal (a late reply to an
    older generation, landing in either network) is older news, not a clearance."""
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True)
    refused_at = time.time() - 30
    for refused, late in ((NETWORK, SECOND), (SECOND, NETWORK)):
        _record_in(refused, root, "revoked", code="revoked", at=refused_at)
        # Written last (the delayed reply), but stamped earlier than the refusal.
        _record_in(late, root, "synced", at=refused_at - 1)
        evidence = _local(root)
        assert evidence["state"] == "revoked" and evidence["network_id"] == refused
        row = _row(readiness.mcp_servers_fact(root)["servers"][0])
        assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE


@ORDERS
@pytest.mark.parametrize("state", ["revoked", "synced"])
def test_published_fact_and_row_keep_every_network_private(
    second_name: str, state: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-m1: the fact is device-wide, so no network's id may ride it to a peer of
    another network — not in ``refs[].evidence`` and not in the viewer's row."""
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True)
    _record_in(NETWORK, root, state, at=time.time() - 30)
    _record_in(SECOND, root, state, at=time.time() - 20)
    fact = readiness.mcp_servers_fact(root, read_only=True)
    (ref,) = fact["servers"][0]["refs"]
    # ``retry_here`` (R3-M1) rides a refusal only; it is a bool, never an id.
    assert set(ref["evidence"]) == set(readiness._REF_EVIDENCE_FIELDS) - (
        {"retry_here"} if state == "synced" else set()
    )
    row = _row(fact["servers"][0])
    for document in (fact, row):
        text = json.dumps(document)
        assert NETWORK not in text and SECOND not in text and "network_id" not in text
    assert set(row["observed"]["ref_evidence"][0]) == {
        "id",
        "state",
        "code",
        "at_utc",
        "age_s",
        "fresh",
    }


def test_accepted_group_is_dated_by_its_oldest_reading() -> None:
    """D5, RED on 46ccf6e: A synced 60 s ago dated B's 3 h-old sync as current."""
    now = time.time()
    old = now - 3 * 3600
    row = _row(
        _stdio(
            _ref("A_TOKEN", evidence=_evidence("synced", at=now - 60)),
            _ref("B_TOKEN", evidence=_evidence("synced", at=old)),
        )
    )
    assert row["ok"] is True
    clock = time.strftime("%H:%M UTC", time.gmtime(old))
    assert row["detail"] == (
        "Credential references for notes are present on holder; its copy of A_TOKEN, "
        f"B_TOKEN from macbook was last accepted at {clock}, 3 h ago, which may be out "
        "of date; use by the MCP server was not verified"
    )


def test_accepted_group_with_any_undated_reading_is_undated() -> None:
    """D5: one undated reading makes the group's age unknown."""
    now = time.time()
    row = _row(
        _stdio(
            _ref("A_TOKEN", evidence=_evidence("synced", at=now - 60)),
            _ref("B_TOKEN", evidence=_evidence("synced")),
        )
    )
    assert row["ok"] is True
    assert "was last accepted at a time that was not recorded" in row["detail"], row["detail"]


# ---------------------------------------------------------------------------
# Review round 3, R3-M1 / D7: a refusal recorded OUTSIDE the network this peer
# pulls through. The wire cannot target a network, so neither the member
# ``--repair`` nor an owner re-share can retry it; readiness must say so rather
# than prescribe either. The peer publishes one value-free bool, ``retry_here``.
# ---------------------------------------------------------------------------

RETRY = "on holder, run `lop network mcp credentials --repair` to try again"
OWNER_RESHARE = (
    "on macbook, check that NOTES_TOKEN is still set and shared with holder, then run "
    "`lop network mcp credentials --repair` there"
)
OTHER_NETWORK_REMEDY = (
    "holder syncs NOTES_TOKEN through a different network than the one where macbook "
    "refused it, so neither `lop network mcp credentials --repair` on holder nor a "
    "re-share on macbook can retry it in this version; a network-targeted sync is required"
)
NOT_SYNCED_THROUGH = (
    "that refusal was recorded in a network other than the one holder syncs through"
)

# fresh (2 min), stale (3 h) and undated: every freshness arm of the refusal row.
AGES = pytest.mark.parametrize("age", [120.0, 3 * 3600.0, None], ids=["fresh", "stale", "undated"])


def _flagged(age: float | None, retry_here: Any) -> dict[str, Any]:
    evidence = _evidence(
        "revoked", code="not_a_holder", at=None if age is None else time.time() - age
    )
    if retry_here is not None:
        evidence["retry_here"] = retry_here
    return evidence


@AGES
def test_refusal_outside_the_pull_network_gets_the_honest_remedy(age: float | None) -> None:
    """RED on fc5338c: stale/undated prescribed the member retry, fresh the owner
    re-share — both provably leave this row red."""
    row = _row(_stdio(_ref(evidence=_flagged(age, False))))
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE, row
    assert row["remedies"] == [OTHER_NETWORK_REMEDY]
    assert "try the sync again" not in row["detail"]
    if age == 120.0:
        # The definite detail is unchanged; only the remedy moves.
        assert row["detail"].startswith("holder cannot use the shared NOTES_TOKEN for notes")
    elif age is None:
        assert row["detail"] == (
            "holder's last sync of the shared NOTES_TOKEN for notes from macbook was refused "
            "at a time that was not recorded, which may be out of date; " + NOT_SYNCED_THROUGH
        )
    else:
        clock = time.strftime("%H:%M UTC", time.gmtime(time.time() - age))
        assert row["detail"] == (
            "holder's last sync of the shared NOTES_TOKEN for notes from macbook was refused "
            f"at {clock}, 3 h ago, which may be out of date; " + NOT_SYNCED_THROUGH
        )


@AGES
@pytest.mark.parametrize(
    "retry_here", [True, None, "false", 0], ids=["here", "old-peer", "str", "int"]
)
def test_refusal_in_the_pull_network_or_unflagged_keeps_its_remedy(
    age: float | None, retry_here: Any
) -> None:
    """The pull-network twin and an OLDER peer (no flag) render exactly as before;
    only a real ``False`` moves the remedy (a peer's non-bool is "unknown")."""
    row = _row(_stdio(_ref(evidence=_flagged(age, retry_here))))
    assert row["ok"] is False
    assert row["remedies"] == [OWNER_RESHARE if age == 120.0 else RETRY]
    assert NOT_SYNCED_THROUGH not in row["detail"]


def test_mixed_refusals_keep_the_retry_and_name_the_unreachable_ref() -> None:
    """One stale refusal the retry CAN reach beside one it cannot: the hedged
    "try again" detail stands (it is true for one), and each gets its remedy."""
    old = time.time() - 3 * 3600
    here = _evidence("revoked", code="not_a_holder", at=old)
    here["retry_here"] = True
    away = _evidence("revoked", code="not_a_holder", at=old)
    away["retry_here"] = False
    row = _row(_stdio(_ref("A_TOKEN", evidence=here), _ref("B_TOKEN", evidence=away)))
    assert row["ok"] is False
    assert "try the sync again" in row["detail"]
    assert row["remedies"] == [
        RETRY,
        OTHER_NETWORK_REMEDY.replace("NOTES_TOKEN", "B_TOKEN"),
    ]


@ORDERS
@pytest.mark.parametrize("refused_in", ["home", "second"])
@pytest.mark.parametrize("age", [30.0, 3 * 3600.0, None], ids=["fresh", "stale", "undated"])
def test_peer_fact_publishes_retry_here_and_no_network_id(
    second_name: str,
    refused_in: str,
    age: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag is computed from the SAME ``PlacementDocument.resolve`` the relay
    pulls through (home-net, the lowest id); only the bool travels."""
    root = _peer_root(tmp_path, monkeypatch)
    _second_network(root, name=second_name, holder=True)
    refused = NETWORK if refused_in == "home" else SECOND
    _record_in(
        refused, root, "revoked", code="not_a_holder", at=None if age is None else time.time() - age
    )
    fact = readiness.mcp_servers_fact(root, read_only=True)
    (ref,) = fact["servers"][0]["refs"]
    assert set(ref["evidence"]) == set(readiness._REF_EVIDENCE_FIELDS) - (
        {"at"} if age is None else set()
    )
    assert ref["evidence"]["retry_here"] is (refused_in == "home")
    row = _row(fact["servers"][0])
    assert row["ok"] is False and row["code"] == readiness.CODE_OBSERVED_FAILURE
    if refused_in == "home":
        assert NOT_SYNCED_THROUGH not in row["detail"]
        assert "`lop network mcp credentials --repair`" in row["remedies"][0]
        assert "network-targeted" not in json.dumps(row)
    else:
        assert row["remedies"] == [OTHER_NETWORK_REMEDY]
    for document in (fact, row):
        text = json.dumps(document)
        assert NETWORK not in text and SECOND not in text and "network_id" not in text


def test_synced_and_unresolvable_placement_publish_no_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``retry_here`` rides only a refusal; with no readable pull network it is
    omitted (unknown), so the viewer keeps the remedy it always gave."""
    from local_operator.network.credentials import placement as placement_mod

    root = _peer_root(tmp_path, monkeypatch)
    _record_in(NETWORK, root, "synced", at=time.time() - 30)
    assert "retry_here" not in _fact_ref(root)["evidence"]
    _record_in(NETWORK, root, "revoked", code="not_a_holder", at=time.time() - 3 * 3600)

    def broken(*_a: Any, **_k: Any) -> Any:
        raise OSError("unreadable placement")

    monkeypatch.setattr(placement_mod.PlacementDocument, "resolve", classmethod(broken))
    ref = _fact_ref(root)
    assert "retry_here" not in ref["evidence"]
    assert _row(readiness.mcp_servers_fact(root)["servers"][0])["remedies"] == [RETRY]
