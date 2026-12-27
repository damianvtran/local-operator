"""Peer readiness, unit half: the evaluators, their sentences and their codes.

The link-level half (two real relays) lives in ``test_readiness_link.py``; this
file drives the pure functions — the peer-side fact collectors and the L-side
verdict builders — over fakes and tmp roots, because those are where the
verdict MATRIX lives and a matrix belongs in cells, not in one end-to-end run.

Two properties are pinned here rather than only observed in the link tests:

* every row that could not be established is ``ok: False`` with a reason
  ("unknown is not ok" — an absent answer is never rendered as a pass);
* the refusal/silence discriminator: a connection that was REFUSED reads as
  "the host is up; nothing is listening", never as "nothing answered" — the
  conflation this report exists to end, and the reason its renderer is its own
  function rather than ``resume.doctor_detail_words``.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator import procstate
from local_operator.network import readiness, wire

PEER = "d_" + "b" * 32
VIEWER = "d_" + "a" * 32
THIRD = "d_" + "c" * 32


def _member(device_id: str = PEER, name: str = "cloud-node-1") -> SimpleNamespace:
    return SimpleNamespace(device_id=device_id, name=name)


class _FakeViewer:
    """The viewer-side facts a verdict builder reads, as plain answers."""

    def __init__(
        self,
        *,
        rows: list[str] | None = None,
        holds_mcp: bool | None = False,
        placement: dict[str, Any] | None = None,
        device_id: str = VIEWER,
        root: Path | None = None,
    ) -> None:
        self.device_id = device_id
        self._rows = rows
        self._holds_mcp = holds_mcp
        self._placement = dict(placement or {})
        # The config root a readiness row resolves ``/mcp login``'s argument from
        # (review/QA round 2): the command runs on THIS device, so its own
        # ``mcp.json`` is the authority — never the peer's label for the server.
        self.root = root

    def provider_rows(self, provider: str) -> list[str] | None:
        return self._rows

    def holds_mcp_login(self, url: str) -> bool | None:
        return self._holds_mcp

    def placement(
        self, *, provider: str = "", mcp_url: str = "", network_id: str = ""
    ) -> dict[str, Any]:
        return dict(self._placement)

    def close(self) -> None:  # pragma: no cover — duck-typed parity
        pass


def _mcp_config_root(tmp_path: Path, name: str, url: str) -> Path:
    """A config root whose ``mcp.json`` maps a NAME to the URL of interest.

    The row resolves ``/mcp login``'s argument from THIS device's file (review
    R2/Q2), so a test that pins the named form must publish one.
    """
    root = tmp_path / "cfg"
    root.mkdir(exist_ok=True)
    (root / "mcp.json").write_text(
        json.dumps({"mcpServers": {name: {"type": "http", "url": url}}}), encoding="utf-8"
    )
    return root


def _facts(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": readiness.READINESS_SCHEMA,
        "default_model": {
            "hosting": "openai",
            "model_name": "gpt-5",
            "resolved": True,
            "reason": "",
        },
        "provider": "openai",
        "has_local": False,
        "credential_placement": {},
        "mcp": {"servers": [], "withheld": [], "config_path": "/home/x/.local-operator/mcp.json"},
        "git": {"user_name": "", "user_email": ""},
        "operator": {"level": "spawn-capability-only", "reason": "no anchor is installed"},
    }
    base.update(over)
    return base


# ---------------------------------------------------------------------------
# (a) Operator authority
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fact", "ok", "code"),
    [
        ({"level": "operator-presence", "reason": "ok"}, True, ""),
        ({"level": "operator-file-only", "reason": "ok"}, True, ""),
        (
            {"level": "spawn-capability-only", "reason": "no anchor is installed"},
            False,
            readiness.CODE_NOT_INSTALLED,
        ),
        (
            {"level": "anchor-unpinned", "reason": "the anchor is owned by uid 501, not root"},
            False,
            readiness.CODE_ANCHOR_UNPINNED,
        ),
        (
            {"level": "unreported", "reason": "the anchor is not readable JSON"},
            False,
            readiness.CODE_UNUSABLE,
        ),
    ],
    ids=["presence", "file-only", "spawn-only", "unpinned", "unreported"],
)
def test_operator_levels_map_to_codes(fact: dict[str, Any], ok: bool, code: str) -> None:
    row = readiness.operator_row(_member(), _facts(operator=fact), peer_label="cloud-node-1")
    assert row["ok"] is ok, row
    assert row.get("code", "") == code, row
    assert row["capability"] == readiness.CAPABILITY_OPERATOR_AUTHORITY
    if not ok:
        assert any("ask Local Operator to set up" in remedy for remedy in row["remedies"]), row
        assert "parks" in row["detail"], row
    if ok:
        assert row["remedies"] == []


def test_operator_file_only_carries_the_presence_caveat() -> None:
    row = readiness.operator_row(
        _member(),
        _facts(operator={"level": "operator-file-only", "reason": "ok"}),
        peer_label="box",
    )
    assert row["ok"] is True
    assert "0600 file" in row["detail"] and "presence is not enforced" in row["detail"]


def test_operator_not_installed_names_a_staged_anchor() -> None:
    row = readiness.operator_row(
        _member(),
        _facts(
            operator={
                "level": "spawn-capability-only",
                "reason": "no anchor is installed, so the runtime trusts no key yet",
                "anchor_installed": True,
                "anchor_root_owned": False,
            }
        ),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is False
    assert "staged but not installed" in row["detail"], row


def test_operator_row_is_unknown_when_the_answer_lacked_the_section() -> None:
    row = readiness.operator_row(_member(), _facts(operator=None), peer_label="cloud-node-1")
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNKNOWN
    assert "did not carry this check" in row["detail"]


# The two public anchor keys of the operator report (2026-12-26): the Mac's
# installed anchor was replaced (new Secure Enclave key) while the node still
# pinned the old file-only one. The key id is public anchor data; the grouped
# fingerprint a row prints is DERIVED from it (``_short_anchor_fp``).
_OLD_ANCHOR_KEY_ID = "94a6a6c1110d773b208d122b8cb3fb1f"
_OLD_ANCHOR_FP = "94A6-A6C1-110D-773B"
_NEW_ANCHOR_KEY_ID = "780519de825b9f51252ac37af716ea81"
_NEW_ANCHOR_FP = "7805-19DE-825B-9F51"


def _local_anchor(monkeypatch: pytest.MonkeyPatch, key_id: str, *, signs: bool) -> None:
    """Pin THIS device's anchor identity and whether it can sign — seams, not the host."""
    monkeypatch.setattr(readiness, "local_anchor_identity", lambda: {"key_id": key_id})
    monkeypatch.setattr(readiness, "_can_sign_here", lambda *a, **k: signs)


def _peer_anchor(
    key_id: str, *, verify_only: bool, level: str = "operator-presence", **over: Any
) -> dict[str, Any]:
    """A peer's ``operator`` fact: the anchor key id it pins and whether IT signs."""
    return {
        "level": level,
        "reason": "ok",
        "verify_only": verify_only,
        "anchor_key_id": key_id,
        **over,
    }


def test_operator_anchor_key_mismatch_refuses_the_ok_claim(monkeypatch) -> None:
    """The reported defect: the signing Mac's key rotated, the node pins the old one."""
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    row = readiness.operator_row(
        _member(),
        _facts(operator=_peer_anchor(_OLD_ANCHOR_KEY_ID, verify_only=True)),
        peer_label="lop-remote-node-2",
    )
    assert row["ok"] is False, row
    assert row["code"] == readiness.CODE_ANCHOR_KEY_MISMATCH
    assert row["capability"] == readiness.CAPABILITY_OPERATOR_AUTHORITY
    assert row["source"] == readiness.SOURCE_PEER
    assert _OLD_ANCHOR_FP in row["detail"] and _NEW_ANCHOR_FP in row["detail"], row["detail"]
    assert "refused there" in row["detail"], row["detail"]
    remedy = " ".join(row["remedies"])
    assert "lop-remote-node-2" in remedy and "again" in remedy, remedy
    # MINOR-1: the register every other operator-authority remedy uses — no
    # host-specific gesture (Touch ID) and no terminal command (§2.9).
    assert "(one approval and one admin password prompt)" in remedy, remedy
    assert "Touch ID" not in remedy, remedy
    assert "`" not in remedy and "lop " not in remedy, remedy


def test_operator_anchor_mismatch_derives_both_fingerprints_from_the_compared_key_ids(
    monkeypatch,
) -> None:
    """MINOR-2: the row prints the digest it compared — never a peer-claimed fp."""
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    row = readiness.operator_row(
        _member(),
        _facts(
            operator=_peer_anchor(
                _OLD_ANCHOR_KEY_ID, verify_only=True, anchor_spki_fp="DEAD-BEEF-0000-1111"
            )
        ),
        peer_label="cloud-node-1",
    )
    assert row["code"] == readiness.CODE_ANCHOR_KEY_MISMATCH, row
    assert _OLD_ANCHOR_FP in row["detail"] and _NEW_ANCHOR_FP in row["detail"], row["detail"]
    assert "DEAD-BEEF" not in row["detail"], row["detail"]


def test_operator_anchor_mismatch_read_from_the_node_names_this_machines_stale_anchor(
    monkeypatch,
) -> None:
    """A verify-only viewer reading a signing peer: THIS device's anchor is the stale one."""
    _local_anchor(monkeypatch, _OLD_ANCHOR_KEY_ID, signs=False)
    row = readiness.operator_row(
        _member(),
        _facts(operator=_peer_anchor(_NEW_ANCHOR_KEY_ID, verify_only=False)),
        peer_label="damians-mac",
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_ANCHOR_KEY_MISMATCH, row
    assert _OLD_ANCHOR_FP in row["detail"] and _NEW_ANCHOR_FP in row["detail"], row["detail"]
    assert "refused here" in row["detail"], row["detail"]
    remedy = " ".join(row["remedies"])
    assert "this machine" in remedy and "damians-mac" in remedy, remedy
    assert "(one approval and one admin password prompt)" in remedy, remedy
    assert "Touch ID" not in remedy, remedy
    assert "`" not in remedy and "lop " not in remedy, remedy


def test_operator_anchor_mismatch_between_two_verify_only_nodes_claims_no_stale_side(
    monkeypatch,
) -> None:
    """MAJOR-1: a verify-only VIEWER (a node running ``ready``) looking at a healthy
    verify-only node. Neither side signs, so the row cannot say which anchor is
    stale: no side is named broken, the remedy does not re-plant this device's key
    on the peer, and the row still fails — the two nodes pin different operators.
    """
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=False)
    row = readiness.operator_row(
        _member(),
        _facts(operator=_peer_anchor(_OLD_ANCHOR_KEY_ID, verify_only=True)),
        peer_label="lop-remote-node-2",
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_ANCHOR_KEY_MISMATCH, row
    assert _OLD_ANCHOR_FP in row["detail"] and _NEW_ANCHOR_FP in row["detail"], row["detail"]
    assert "only one of them can be the operator's current key" in row["detail"], row["detail"]
    assert "refused there" not in row["detail"], row["detail"]
    remedy = " ".join(row["remedies"])
    assert "set up operator authority on lop-remote-node-2" not in remedy, remedy
    assert "again" not in remedy, remedy
    assert "(one approval and one admin password prompt)" in remedy, remedy
    assert "Touch ID" not in remedy, remedy
    assert "`" not in remedy and "lop " not in remedy, remedy


def test_operator_anchor_mismatch_between_two_signing_devices_claims_no_stale_side(
    monkeypatch,
) -> None:
    """Two operator devices with their own keys: neither side is named stale either."""
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    row = readiness.operator_row(
        _member(),
        _facts(operator=_peer_anchor(_OLD_ANCHOR_KEY_ID, verify_only=False)),
        peer_label="damians-macbook",
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_ANCHOR_KEY_MISMATCH, row
    assert _OLD_ANCHOR_FP in row["detail"] and _NEW_ANCHOR_FP in row["detail"], row["detail"]
    assert "only one of them can be the operator's current key" in row["detail"], row["detail"]
    assert "refused there" not in row["detail"] and "refused here" not in row["detail"]
    remedy = " ".join(row["remedies"])
    assert "again" not in remedy, remedy
    assert "(one approval and one admin password prompt)" in remedy, remedy
    assert "Touch ID" not in remedy, remedy


def test_operator_anchor_mismatch_names_a_file_only_peer_too(monkeypatch) -> None:
    """NIT-3: the shared branch is not reachable only through ``operator-presence``."""
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    row = readiness.operator_row(
        _member(),
        _facts(
            operator=_peer_anchor(
                _OLD_ANCHOR_KEY_ID, verify_only=True, level="operator-file-only"
            )
        ),
        peer_label="lop-remote-node-2",
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_ANCHOR_KEY_MISMATCH, row
    assert "refused there" in row["detail"], row["detail"]


def test_operator_anchor_key_match_keeps_the_ok_row(monkeypatch) -> None:
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    # A matching key is decided by the two key ids alone: the healthy path pays no
    # keychain probe (the probe runs only on the mismatch branch).
    monkeypatch.setattr(
        readiness,
        "_can_sign_here",
        lambda *a, **k: pytest.fail("probed the signer for a matching anchor"),
    )
    row = readiness.operator_row(
        _member(),
        _facts(operator=_peer_anchor(_NEW_ANCHOR_KEY_ID, verify_only=True)),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is True and "code" not in row, row
    assert row["detail"] == (
        "operator authority is installed on cloud-node-1: approvals for offloaded "
        "work can be signed from your devices"
    )


def test_operator_peer_without_an_anchor_key_id_reads_as_before(monkeypatch) -> None:
    """An older peer omits the key id: "not knowable", never a mismatch."""
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    row = readiness.operator_row(
        _member(),
        _facts(operator={"level": "operator-presence", "reason": "ok", "verify_only": True}),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is True and "code" not in row, row
    assert row["detail"] == (
        "operator authority is installed on cloud-node-1: approvals for offloaded "
        "work can be signed from your devices"
    )


def test_operator_unknown_local_anchor_reads_as_before(monkeypatch) -> None:
    """No readable anchor here: the comparison is not knowable, so unchanged."""
    _local_anchor(monkeypatch, "", signs=False)
    row = readiness.operator_row(
        _member(),
        _facts(operator=_peer_anchor(_OLD_ANCHOR_KEY_ID, verify_only=True)),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is True and "code" not in row, row


def test_operator_anchor_mismatch_does_not_mask_an_uninstalled_peer(monkeypatch) -> None:
    """A staged-only anchor already fails with its own code — unchanged."""
    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    row = readiness.operator_row(
        _member(),
        _facts(
            operator={
                "level": "spawn-capability-only",
                "reason": "no anchor is installed",
                "anchor_installed": True,
                "anchor_key_id": _OLD_ANCHOR_KEY_ID,
            }
        ),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_NOT_INSTALLED, row


def test_local_anchor_identity_reads_the_onboarding_trio(monkeypatch) -> None:
    from local_operator.network import approvals

    monkeypatch.setattr(
        approvals,
        "local_anchor_trio",
        lambda *a, **k: {
            "key_id": _NEW_ANCHOR_KEY_ID,
            "spki_fp": _NEW_ANCHOR_FP,
            "statement_digest": "d" * 64,
            "spki": b"public",
        },
    )
    # Only the key id is carried: the fingerprint a row prints is derived from it.
    assert readiness.local_anchor_identity() == {"key_id": _NEW_ANCHOR_KEY_ID}


def test_local_anchor_identity_is_empty_without_an_anchor_and_never_raises(monkeypatch) -> None:
    from local_operator.network import approvals

    monkeypatch.setattr(approvals, "local_anchor_trio", lambda *a, **k: None)
    assert readiness.local_anchor_identity() == {"key_id": ""}

    def _unreadable(*a: Any, **k: Any) -> Any:
        raise OSError("anchor unreadable")

    monkeypatch.setattr(approvals, "local_anchor_trio", _unreadable)
    assert readiness.local_anchor_identity() == {"key_id": ""}


def test_operator_fact_carries_this_devices_anchor_key_id(monkeypatch) -> None:
    from local_operator import operator as operator_mod

    _local_anchor(monkeypatch, _NEW_ANCHOR_KEY_ID, signs=True)
    monkeypatch.setattr(
        operator_mod,
        "operator_authority_report",
        lambda: {
            "level": "operator-presence",
            "reason": "ok",
            "anchor_installed": True,
            "anchor_root_owned": True,
            "presence": True,
        },
    )
    fact = readiness.operator_fact()
    assert fact["anchor_key_id"] == _NEW_ANCHOR_KEY_ID
    # MINOR-2: ONE digest travels — no claimed fingerprint beside the key id.
    assert "anchor_spki_fp" not in fact, fact
    assert fact["level"] == "operator-presence" and fact["verify_only"] is False


def test_operator_fact_without_a_local_anchor_sends_empty_strings(monkeypatch) -> None:
    from local_operator import operator as operator_mod

    _local_anchor(monkeypatch, "", signs=False)
    monkeypatch.setattr(
        operator_mod,
        "operator_authority_report",
        lambda: {"level": "spawn-capability-only", "reason": "no anchor is installed"},
    )
    fact = readiness.operator_fact()
    assert fact["anchor_key_id"] == "" and "anchor_spki_fp" not in fact, fact
    assert fact["verify_only"] is False


def test_anchor_mismatch_reaches_the_report_from_the_peers_own_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NIT-2: the peer's ``collect_peer_facts`` answer flows through ``compose`` to the row."""
    from local_operator import operator as operator_mod
    from local_operator.network import identity, relay, store, types

    viewer_root = tmp_path / "anchor-viewer"
    peer_root = tmp_path / "anchor-peer"
    viewer_root.mkdir()
    peer_root.mkdir()
    ident = identity.mint(viewer_root, name="anchor-viewer")
    server = relay.RelayServer(
        root=viewer_root,
        identity=ident,
        settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1"),
    )
    peer_ident = identity.mint(peer_root, name="lop-remote-node-2")
    record = types.NetworkRecord(
        network_id=store.new_network_id(),
        name="anchor-test",
        created_by=ident.device_id,
        self_device_id=ident.device_id,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    relay.admit(
        record,
        device_id=ident.device_id,
        public_key=ident.public_key,
        name=ident.name,
        role="admin",
        added_by=ident.device_id,
        added_via="self",
        persist=False,
    )
    relay.admit(
        record,
        device_id=peer_ident.device_id,
        public_key=peer_ident.public_key,
        name=peer_ident.name,
        role="drive",
        added_by=ident.device_id,
        persist=False,
    )
    store.save(record, viewer_root)

    monkeypatch.setattr(
        operator_mod,
        "operator_authority_report",
        lambda: {
            "level": "operator-presence",
            "reason": "ok",
            "anchor_installed": True,
            "anchor_root_owned": True,
            "presence": True,
        },
    )
    # The PEER's own facts: a node pinning the OLD anchor, which cannot sign there.
    monkeypatch.setattr(readiness, "local_anchor_identity", lambda: {"key_id": _OLD_ANCHOR_KEY_ID})
    monkeypatch.setattr(readiness, "_can_sign_here", lambda *a, **k: False)
    facts = readiness.collect_peer_facts(peer_root)
    assert facts["operator"]["anchor_key_id"] == _OLD_ANCHOR_KEY_ID, facts["operator"]
    assert facts["operator"]["verify_only"] is True, facts["operator"]

    # The VIEWER holds the rotated key and signs with it.
    monkeypatch.setattr(readiness, "local_anchor_identity", lambda: {"key_id": _NEW_ANCHOR_KEY_ID})
    monkeypatch.setattr(readiness, "_can_sign_here", lambda *a, **k: True)
    link = SimpleNamespace(peer_build={}, capabilities={wire.PEER_READINESS_V1})
    monkeypatch.setattr(readiness, "_reachability_rows", lambda *_a, **_k: ([], link))
    monkeypatch.setattr(readiness, "_ask_readiness", lambda *_a, **_k: (facts, ""))

    payload = readiness.compose(server)
    row = next(
        item
        for item in payload["checks"]
        if item.get("capability") == readiness.CAPABILITY_OPERATOR_AUTHORITY
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_ANCHOR_KEY_MISMATCH, row
    assert row["device_name"] == "lop-remote-node-2"
    assert _OLD_ANCHOR_FP in row["detail"] and _NEW_ANCHOR_FP in row["detail"], row["detail"]


# ---------------------------------------------------------------------------
# (c) git identity — the file read, git's own precedence
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_git_identity_reads_both_global_files_with_git_precedence(tmp_path: Path) -> None:
    """``~/.config/git/config`` is read first and ``~/.gitconfig`` wins."""
    _write(
        tmp_path / ".config" / "git" / "config",
        "[user]\n\tname = XDG Name\n\temail = xdg@example.test\n",
    )
    _write(tmp_path / ".gitconfig", "[user]\n\tname = Home Name\n\temail = home@example.test\n")
    fact = readiness.git_identity_fact(home=tmp_path)
    assert fact == {"user_name": "Home Name", "user_email": "home@example.test"}

    (tmp_path / ".gitconfig").unlink()
    assert readiness.git_identity_fact(home=tmp_path) == {
        "user_name": "XDG Name",
        "user_email": "xdg@example.test",
    }


def test_git_identity_skips_an_unparsable_file_and_reads_the_other(tmp_path: Path) -> None:
    _write(
        tmp_path / ".config" / "git" / "config", "[user]\n\tname = Kept\n\temail = kept@e.test\n"
    )
    _write(tmp_path / ".gitconfig", "[user\n\tthis is not gitconfig at all =\n")
    assert readiness.git_identity_fact(home=tmp_path) == {
        "user_name": "Kept",
        "user_email": "kept@e.test",
    }


def test_git_identity_is_absent_not_wrong_when_no_files_exist(tmp_path: Path) -> None:
    assert readiness.git_identity_fact(home=tmp_path) == {"user_name": "", "user_email": ""}


def test_git_row_says_what_commits_will_do() -> None:
    ok_row = readiness.git_row(
        _member(),
        _facts(git={"user_name": "Damian Tran", "user_email": "damian@gominerva.com"}),
        peer_label="cloud-node-1",
    )
    assert ok_row["ok"] is True
    assert "commits as Damian Tran <damian@gominerva.com>" in ok_row["detail"]
    # THE PUSH CREDENTIAL IS NAMED, NOT ASSUMED (2026-11-06). This peer sends no
    # ``github`` fact, so the row must say it CANNOT tell a copy from a brokered
    # grant — the old sentence read "brokered" in exactly this state.
    assert "GitHub push through the mesh is brokered" not in ok_row["detail"]
    assert "whether a push there would use a GitHub credential copied onto" in ok_row["detail"]
    assert "build does not report its GitHub source" in ok_row["detail"]

    bad_row = readiness.git_row(
        _member(), _facts(git={"user_name": "", "user_email": "someone@e.test"}), peer_label="box"
    )
    assert bad_row["ok"] is False
    assert bad_row["code"] == readiness.CODE_NO_GIT_IDENTITY
    assert "user.name" in bad_row["detail"]
    assert any("set its git author name and email" in remedy for remedy in bad_row["remedies"])


def test_git_row_fills_the_remedy_with_this_devices_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design §3: the one-time setup is surfaced with REAL values — this device's
    own global git config — because the suggestion is the point. It stays a
    suggestion: the operator may want a different identity on that device, and
    ``ready`` still writes nothing on either side."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _write(
        tmp_path / ".gitconfig",
        "[user]\n\tname = Damian Tran\n\temail = damian@gominerva.com\n",
    )
    row = readiness.git_row(
        _member(), _facts(git={"user_name": "", "user_email": ""}), peer_label="cloud-node-1"
    )
    remedy = " ".join(row["remedies"])
    assert "set its git author name and email" in remedy
    assert "Damian Tran <damian@gominerva.com>" in remedy
    assert "…" not in remedy


def test_git_row_keeps_the_placeholder_for_values_this_device_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value this device does not have keeps the shipped ``"…"`` placeholder —
    inventing one for the peer would be a suggestion that cannot run."""
    monkeypatch.setenv("HOME", str(tmp_path))
    _write(tmp_path / ".gitconfig", "[user]\n\tname = Damian Tran\n")
    row = readiness.git_row(
        _member(), _facts(git={"user_name": "", "user_email": "someone@e.test"}), peer_label="box"
    )
    remedy = " ".join(row["remedies"])
    assert "Damian Tran <…>" in remedy


# ---------------------------------------------------------------------------
# repository working copy — real git metadata, never a mocked filesystem seam
# ---------------------------------------------------------------------------


_REPOSITORY_URL = "https://github.com/damianvtran/local-operator"


def _init_checkout(path: Path) -> None:
    """Make a real checkout; an empty `.git` lookalike is not a valid fixture."""
    subprocess.run(
        ["git", "init", "--quiet", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )


def _repository_row(path: Path, *, home: Path) -> dict[str, Any]:
    request = {"path": str(path), "url": _REPOSITORY_URL}
    fact = readiness.repository_fact(home, repository=request)
    return readiness.repository_row(
        _member(),
        _facts(repository=fact),
        peer_label="cloud-node-1",
        repository=request,
    )


def test_repository_fact_reports_no_request_rather_than_the_installed_project(
    tmp_path: Path,
) -> None:
    """No request identity means NO answer, never the package's identity.

    The fallback this replaces reported ``~/local-operator`` for every caller, so a
    readiness answer about another repository described this install's checkout.
    """
    fact = readiness.repository_fact(home=tmp_path)

    assert fact == {"path": "", "url": "", "state": "unrequested"}


def test_repository_checkout_is_ok_and_names_the_path(tmp_path: Path) -> None:
    path = tmp_path / "checkout"
    _init_checkout(path)

    row = _repository_row(path, home=tmp_path)

    assert row["ok"] is True
    assert row.get("code", "") == ""
    assert row["detail"] == (
        f"cloud-node-1 has a git checkout at {path}: offloaded work has a working copy there"
    )
    assert row["observed"] == {"path": str(path), "state": "checkout"}
    assert row["remedies"] == []


def test_repository_missing_is_an_honest_warning_with_the_clone_remedy(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing"
    before = sorted(tmp_path.rglob("*"))

    row = _repository_row(path, home=tmp_path)

    assert row["ok"] is False
    assert row["code"] == readiness.CODE_NO_REPOSITORY
    assert row["detail"] == (
        f"cloud-node-1 has no working copy at {path}: offloaded work for that repository "
        "cannot edit or test it there"
    )
    assert row["remedies"] == [
        f"on cloud-node-1, run `git clone {_REPOSITORY_URL} {path}`, then re-check"
    ]
    assert readiness.row_state(row) == readiness.ROW_STATE_WARN
    assert readiness.onboarding_failures([row]) == []
    assert sorted(tmp_path.rglob("*")) == before


def test_repository_plain_directory_is_distinguishable_from_a_missing_checkout(
    tmp_path: Path,
) -> None:
    path = tmp_path / "not-a-checkout"
    path.mkdir()

    row = _repository_row(path, home=tmp_path)

    assert row["ok"] is False
    assert row["code"] == readiness.CODE_NOT_GIT_CHECKOUT
    assert row["code"] != readiness.CODE_NO_REPOSITORY
    assert row["detail"] == (
        f"{path} on cloud-node-1 exists but is not a git checkout: offloaded work "
        "does not have the repository's working copy there"
    )
    assert row["observed"]["state"] == "not_git_checkout"
    assert f"git clone {_REPOSITORY_URL} {path}" in row["remedies"][0]


def test_repository_row_says_unknown_when_no_repository_was_named() -> None:
    """The negative case: no request renders UNKNOWN, never a default checkout.

    The row used to answer with the peer's own install directory, so a report
    about one repository came back describing another. Nothing is invented and
    nothing is guessed from a cwd — the row says the question was not asked and
    names the flags that ask it.
    """
    fact = readiness.repository_fact(home=Path("/home/peer"))
    row = readiness.repository_row(_member(), _facts(repository=fact), peer_label="cloud-node-1")

    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNKNOWN
    assert row["detail"] == (
        "no repository was named for this report, so which working copy offloaded work "
        "would use on cloud-node-1 is not known"
    )
    assert row["remedies"] == [
        "re-check naming the repository: `lop network ready --repository-path <its path "
        "on that device> --repository-url <clone URL>`"
    ]
    assert row["observed"] == {"path": "", "state": "unrequested"}
    assert row["source"] == readiness.SOURCE_UNKNOWN
    # Non-gating: an unasked question never reddens an otherwise ready report.
    assert readiness.row_state(row) == readiness.ROW_STATE_WARN
    assert readiness.onboarding_failures([row]) == []


def test_repository_row_answers_about_the_requested_repository(tmp_path: Path) -> None:
    """The requested working copy is the one reported — and a second one is not.

    Two checkouts exist on the peer; the caller names one. The row names THAT one,
    which is the pointer's whole point: an answer for repository X cannot be
    repository Y's context.
    """
    wanted = tmp_path / "wanted"
    other = tmp_path / "other"
    _init_checkout(wanted)
    _init_checkout(other)
    request = {"path": str(wanted), "url": _REPOSITORY_URL}
    fact = readiness.repository_fact(tmp_path, repository=request)

    row = readiness.repository_row(
        _member(), _facts(repository=fact), peer_label="cloud-node-1", repository=request
    )

    assert row["ok"] is True
    assert str(wanted) in row["detail"] and str(other) not in row["detail"]
    assert row["observed"] == {"path": str(wanted), "state": "checkout"}


def test_repository_row_refuses_a_peers_answer_about_a_different_path(tmp_path: Path) -> None:
    """A peer that ignored the request is named as inconsistent, not trusted.

    An older build derives its path from its own install, so it answers about a
    directory the caller never asked for. The row must not present that as the
    requested repository's state.
    """
    requested = tmp_path / "requested"
    answered = tmp_path / "answered"
    fact = readiness.repository_fact(tmp_path, repository={"path": str(answered)})

    row = readiness.repository_row(
        _member(),
        _facts(repository=fact),
        peer_label="cloud-node-1",
        repository={"path": str(requested)},
    )

    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNKNOWN
    assert str(answered) in row["detail"] and str(requested) in row["detail"]
    assert "nothing here says whether that working copy exists" in row["detail"]
    assert "update the build on cloud-node-1" in row["remedies"][0]
    assert readiness.onboarding_failures([row]) == []


def test_repository_row_is_unchanged_when_the_answer_matches() -> None:
    """A URL-only request still reads its peer-side destination as before."""
    # The peer derives `~/<name>` from the URL; the row reports what it answered.
    row = readiness.repository_row(
        _member(),
        _facts(repository={"path": "/home/peer/gomni", "url": _REPOSITORY_URL, "state": "missing"}),
        peer_label="cloud-node-1",
        repository={"url": _REPOSITORY_URL},
    )

    assert row["ok"] is False and row["code"] == readiness.CODE_NO_REPOSITORY
    assert f"git clone {_REPOSITORY_URL} /home/peer/gomni" in row["remedies"][0]


def test_repository_row_resolves_a_home_relative_request_against_the_peers_home() -> None:
    """``~`` names the peer's home, so its answer about that home MATCHES (R1-1).

    The previous rule matched a ``~`` request on its tail, which for ``~``/``~/``
    was empty, so the row reported the inverse of the bug it fixes: a request the
    fact resolves happily came back as "answered about /home/peer, not the
    requested ~".
    """
    tooling = _tooling_section(absent=[], local_bin_dir="/home/peer/.local/bin")
    for requested in ("~", "~/"):
        row = readiness.repository_row(
            _member(),
            _facts(
                tooling=tooling,
                repository={"path": "/home/peer", "url": "", "state": "checkout"},
            ),
            peer_label="cloud-node-1",
            repository={"path": requested},
        )
        assert row["ok"] is True, requested
        assert row["observed"] == {"path": "/home/peer", "state": "checkout"}


def test_repository_row_will_not_match_a_home_relative_request_on_its_tail_alone() -> None:
    """A ``~`` request must match the peer's home plus its tail, not just the tail.

    Tail matching accepted ``~/api`` against ``/srv/other/api`` and ``~/work/api``
    against ``/srv/other/work/api`` — an ``ok`` about a working copy nobody named.
    The peer's home is what makes the two distinguishable, so without it the row
    claims nothing, and a one-component tail can never stand in for a home.
    """
    tooling = _tooling_section(absent=[], local_bin_dir="/home/peer/.local/bin")
    for requested in ("~/api", "api", "~/work/api"):
        row = readiness.repository_row(
            _member(),
            _facts(
                tooling=tooling,
                repository={"path": "/srv/other/api", "url": "", "state": "checkout"},
            ),
            peer_label="cloud-node-1",
            repository={"path": requested},
        )
        assert row["ok"] is False, requested
        assert row["code"] == readiness.CODE_UNKNOWN
        assert "/srv/other/api" in row["detail"] and requested in row["detail"]
    # The home the peer does report still matches the same relative request.
    row = readiness.repository_row(
        _member(),
        _facts(
            tooling=tooling,
            repository={"path": "/home/peer/work/api", "url": "", "state": "checkout"},
        ),
        peer_label="cloud-node-1",
        repository={"path": "~/work/api"},
    )
    assert row["ok"] is True


def test_the_path_matcher_is_exact_per_request_form() -> None:
    """The comparison rule in one place, spelled out cell by cell.

    ``peer_home`` is the peer's own home: a home-relative request cannot be
    resolved without it, and the tail alone cannot tell ``~/api`` from a path
    that merely ends in ``api``. An absolute request is compared exactly.
    """
    match = readiness._same_repository_path
    assert match("~", "/home/peer", peer_home="/home/peer") is True
    assert match("~/", "/home/peer/", peer_home="/home/peer") is True
    assert match("~/local-operator", "/home/peer/local-operator", peer_home="/home/peer") is True
    assert match("local-operator", "/home/peer/local-operator", peer_home="/home/peer") is True
    assert match("~/api", "/srv/other/api", peer_home="/home/peer") is False
    assert match("api", "/srv/other/api", peer_home="/home/peer") is False
    assert match("~/work/api", "/srv/other/work/api", peer_home="/home/peer") is False
    assert match("~/work/api", "/home/peer/work/other", peer_home="/home/peer") is False
    assert match("/srv/team/api", "/srv/other/api", peer_home="/home/peer") is False
    assert match("/srv/team/api", "/srv/team/api", peer_home="/home/peer") is True
    # No home to resolve against: nothing is claimed to match.
    assert match("~/local-operator", "/home/peer/local-operator") is False
    assert match("~", "/home/peer") is False


def test_repository_row_is_inserted_after_git_identity_only() -> None:
    assert readiness.PEER_SIDE_CHECKS == (
        readiness.CAPABILITY_OPERATOR_AUTHORITY,
        readiness.CAPABILITY_GIT,
        readiness.CAPABILITY_REPOSITORY,
        readiness.CAPABILITY_MCP_SERVERS,
        readiness.CAPABILITY_MODEL_CREDENTIAL,
        readiness.CAPABILITY_TOOLING,
        readiness.CAPABILITY_RESILIENCE,
        readiness.CAPABILITY_SERVE_DAEMON,
        readiness.CAPABILITY_BROWSER,
    )


# ---------------------------------------------------------------------------
# (d)+(f) the user-scope MCP surface
# ---------------------------------------------------------------------------


def test_mcp_servers_fact_reads_the_user_scope_file_only(tmp_path: Path) -> None:
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "notion": {"type": "http", "url": "https://mcp.notion.com/mcp"},
                    "fs": {"command": "npx", "args": ["-y", "x"]},
                }
            }
        ),
        encoding="utf-8",
    )
    fact = readiness.mcp_servers_fact(tmp_path)
    by_name = {row["name"]: row for row in fact["servers"]}
    assert by_name["notion"]["transport"] == "http"
    assert by_name["notion"]["url"] == "https://mcp.notion.com/mcp"
    assert by_name["fs"]["transport"] == "stdio"
    assert fact["withheld"] == []
    # No store exists here, so a http/sse row is a definite False and the run
    # created nothing (the read-only promise).
    assert by_name["notion"]["has_row"] is False
    assert not (tmp_path / "auth.db").exists()

    assert readiness.mcp_servers_fact(tmp_path / "missing-root")["servers"] == []


def test_mcp_servers_fact_withholds_and_names_a_shaped_row(tmp_path: Path) -> None:
    """A row whose text LOOKS like a credential is withheld and named."""
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "leaky": {"type": "http", "url": "https://user:s3cr3t-token-abcd@e.test/mcp"},
                    "fine": {"type": "http", "url": "https://mcp.linear.app/mcp"},
                }
            }
        ),
        encoding="utf-8",
    )
    fact = readiness.mcp_servers_fact(tmp_path)
    assert [row["name"] for row in fact["servers"]] == ["fine"]
    assert fact["withheld"] == ["leaky"]
    serialised = json.dumps(fact)
    assert "s3cr3t" not in serialised and "user:" not in serialised


def test_mcp_has_row_is_three_valued_and_never_reads_as_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"notion": {"type": "http", "url": "https://mcp.notion.com/mcp"}}}
        ),
        encoding="utf-8",
    )
    rows = [SimpleNamespace(id=1, identity_key="https://mcp.notion.com/mcp", updated_at=0)]

    class _Store:
        def __init__(self, outcome: Any) -> None:
            self.outcome = outcome

        def list_credentials(self, provider: str) -> Any:
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

        def close(self) -> None:
            pass

    monkeypatch.setattr(readiness, "_open_store", lambda root: _Store(rows))
    assert readiness.mcp_servers_fact(tmp_path)["servers"][0]["has_row"] is True

    monkeypatch.setattr(readiness, "_open_store", lambda root: _Store(OSError("unreadable")))
    assert readiness.mcp_servers_fact(tmp_path)["servers"][0]["has_row"] is None


def test_a_missing_store_is_read_without_creating_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_open_store``'s absence answer is a definite False and must not be
    re-resolved into an ambient store: ``McpTokenStorage(url, store=None)`` builds
    ``AuthStore()`` for the process's ambient root — which CREATES the database,
    so a read-only report would write one, and read the wrong root whenever the
    two differ (found by the shareability ledger's creates-nothing cell)."""
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"notion": {"type": "http", "url": "https://mcp.notion.com/mcp"}}}
        ),
        encoding="utf-8",
    )
    ambient = tmp_path / "ambient-config"
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(ambient))
    fact = readiness.mcp_servers_fact(tmp_path)
    assert fact["servers"][0]["has_row"] is False
    assert not (ambient / "auth.db").exists()


def _root_file_snapshot(root: Path) -> dict[str, tuple[int, int, str]]:
    import hashlib

    return {
        path.name: (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in root.iterdir()
        if path.is_file()
    }


def _seed_mcp_row(root: Path, url: str) -> Any:
    import asyncio

    from mcp.shared.auth import OAuthToken

    from local_operator.mcp.auth import McpTokenStorage
    from local_operator.providers.auth_store import AuthStore

    auth = AuthStore(db_path=root / "auth.db", config_dir=root)
    storage = McpTokenStorage(url, auth)
    asyncio.run(
        storage.set_tokens(
            OAuthToken.model_validate(
                {"access_token": "ready-fixture-access", "refresh_token": "ready-fixture-refresh"}
            )
        )
    )
    return auth


def test_ready_reads_a_populated_closed_store_without_side_effects(tmp_path: Path) -> None:
    """A quiescent DB stays accurate without schema/WAL writes (QA round 1, Q-1)."""
    url = "https://mcp.notion.com/mcp"
    (tmp_path / "mcp.json").write_text(
        json.dumps({"mcpServers": {"notion": {"type": "http", "url": url}}}),
        encoding="utf-8",
    )
    auth = _seed_mcp_row(tmp_path, url)
    auth.upsert_credential("openai", {"type": "oauth", "access": "ready-fixture-provider"})
    auth.close()
    before = _root_file_snapshot(tmp_path)
    root_mtime = tmp_path.stat().st_mtime_ns

    fact = viewer = readiness.ViewerFacts(tmp_path)
    try:
        assert viewer.holds_mcp_login(url) is True
    finally:
        viewer.close()
    fact = readiness.collect_peer_facts(tmp_path)["mcp"]

    server = fact["servers"][0]
    assert server["has_row"] is True
    assert server["auth_diagnostics"]["sharing_mode"] == "finite_only"
    assert readiness.has_local_provider_credential(tmp_path, "openai", read_only=True) is True
    assert _root_file_snapshot(tmp_path) == before
    assert tmp_path.stat().st_mtime_ns == root_mtime


def _wal_bytes_snapshot(root: Path) -> dict[str, Any]:
    """Every file NAME, plus the database and ``-wal`` bytes, beside a live writer.

    ``-shm`` content is left out on purpose: a WAL reader records its read-mark
    in the existing ``-shm``, which is ordinary reader coordination, not a
    credential write and not a new file. The same-process writer case is pinned
    in tests/unit/providers/test_auth_store.py.
    """
    snapshot = _root_file_snapshot(root)
    return {
        "names": sorted(snapshot),
        "bytes": {name: value for name, value in snapshot.items() if not name.endswith("-shm")},
    }


def _orphan_the_wal(root: Path, writer: Any) -> None:
    """Leave ``auth.db`` beside a non-empty ``-wal`` and NO ``-shm``: a crashed writer.

    The bytes are captured while ``writer`` is open (the committed rows live in
    the WAL), then put back after it closes, which had checkpointed and removed
    both sidecars. A read-only reader cannot open that WAL without creating a
    ``-shm``, so it must keep the immutable snapshot and say it may be stale.
    """
    database = root / "auth.db"
    wal = root / "auth.db-wal"
    frozen = {database: database.read_bytes(), wal: wal.read_bytes()}
    assert frozen[wal], "the fixture needs committed frames in -wal"
    writer.close()
    for path, data in frozen.items():
        path.write_bytes(data)
    assert not (root / "auth.db-shm").exists()


def test_ready_reads_an_open_wal_as_current_without_creating_files(tmp_path: Path) -> None:
    """A live writer's WAL is the normal state of a running owner: read it, do not say UNKNOWN.

    The reader must still create nothing (#2894): both sidecars already exist,
    and the database and ``-wal`` bytes are unchanged by the read.
    """
    url = "https://mcp.notion.com/mcp"
    (tmp_path / "mcp.json").write_text(
        json.dumps({"mcpServers": {"notion": {"type": "http", "url": url}}}),
        encoding="utf-8",
    )
    auth = _seed_mcp_row(tmp_path, url)
    auth.upsert_credential("openai", {"type": "oauth", "access": "ready-fixture-provider"})
    try:
        assert (tmp_path / "auth.db-wal").stat().st_size > 0, "the fixture needs a live WAL"
        before = _wal_bytes_snapshot(tmp_path)

        viewer = readiness.ViewerFacts(tmp_path)
        try:
            assert viewer.holds_mcp_login(url) is True
        finally:
            viewer.close()
        fact = readiness.collect_peer_facts(tmp_path)["mcp"]

        server = fact["servers"][0]
        assert server["has_row"] is True
        assert server["auth_diagnostics"]["sharing_mode"] == "finite_only"
        assert readiness.has_local_provider_credential(tmp_path, "openai", read_only=True) is True
        assert _wal_bytes_snapshot(tmp_path) == before
    finally:
        auth.close()


def test_ready_reports_an_orphaned_wal_as_unavailable_not_empty_or_stale(tmp_path: Path) -> None:
    """Immutable reads cannot see a WAL they cannot open; say UNKNOWN, never invent empty."""
    url = "https://mcp.notion.com/mcp"
    (tmp_path / "mcp.json").write_text(
        json.dumps({"mcpServers": {"notion": {"type": "http", "url": url}}}),
        encoding="utf-8",
    )
    _orphan_the_wal(tmp_path, _seed_mcp_row(tmp_path, url))
    before = _root_file_snapshot(tmp_path)
    root_mtime = tmp_path.stat().st_mtime_ns

    viewer = readiness.ViewerFacts(tmp_path)
    try:
        assert viewer.holds_mcp_login(url) is None
    finally:
        viewer.close()
    fact = readiness.collect_peer_facts(tmp_path)["mcp"]

    server = fact["servers"][0]
    assert server["has_row"] is None
    assert server["auth_diagnostics"]["access_state"] == "unknown"
    assert server["auth_diagnostics"]["sharing_mode"] == "unavailable"
    assert _root_file_snapshot(tmp_path) == before
    assert tmp_path.stat().st_mtime_ns == root_mtime


# This is the verdict specification, not a set of examples chosen to fit the code.
# ``member`` means placement.owner_device == the checked peer's device id.
_CREDENTIAL_TRUTH_TABLE = {
    ("self", "healthy"): (True, ""),
    ("self", "absent"): (False, readiness.CODE_NO_CREDENTIAL),
    ("self", "corrupt"): (False, readiness.CODE_UNKNOWN),
    ("self", "open_wal"): (True, ""),
    ("self", "orphan_wal"): (False, readiness.CODE_UNKNOWN),
    ("member", "healthy"): (True, ""),
    ("member", "absent"): (False, readiness.CODE_UNKNOWN),
    ("member", "corrupt"): (False, readiness.CODE_UNKNOWN),
    ("member", "open_wal"): (True, ""),
    ("member", "orphan_wal"): (False, readiness.CODE_UNKNOWN),
    ("viewer", "healthy"): (True, ""),
    ("viewer", "absent"): (True, ""),
    ("viewer", "corrupt"): (False, readiness.CODE_UNKNOWN),
    ("viewer", "open_wal"): (True, ""),
    ("viewer", "orphan_wal"): (False, readiness.CODE_UNKNOWN),
    ("third", "healthy"): (True, ""),
    ("third", "absent"): (True, ""),
    ("third", "corrupt"): (False, readiness.CODE_UNKNOWN),
    ("third", "open_wal"): (True, ""),
    ("third", "orphan_wal"): (False, readiness.CODE_UNKNOWN),
}


#: Cells where the MCP row's verdict DIFFERS from the model credential's, and why:
#: an MCP share is served from THIS device's store, so "this device owns the login"
#: with nothing in that store is not a borrow (2026-11-06). The model row keeps its
#: answer: a provider login the peer borrows is resolved by this device's provider
#: path, which the MCP row's ``holds_grant`` question does not model.
_MCP_CREDENTIAL_TRUTH_OVERRIDES: dict[tuple[str, str], tuple[bool, str]] = {
    ("viewer", "absent"): (False, readiness.CODE_NO_CREDENTIAL),
}


def _truth_fixture(
    root: Path, placement_shape: str, store_state: str, *, observation: bool = False
) -> Any:
    """Build one real store/placement cell; return the writer the cell keeps open."""
    from local_operator.network import store
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.network.credentials.state import PlacementState
    from local_operator.network.credentials.types import credential_key_for_mcp
    from tests.unit.mcp.test_credential_status import NETWORK, URL, _record

    root.mkdir()
    store.save(_record(), root)
    (root / "mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": {"type": "http", "url": URL}}}),
        encoding="utf-8",
    )
    (root / "config.yml").write_text(
        'version: "0.0.0"\nvalues:\n  hosting: openai\n  model_name: gpt-5\n',
        encoding="utf-8",
    )
    mcp_key = credential_key_for_mcp(URL)
    if placement_shape != "self":
        owner = {"member": PEER, "viewer": VIEWER, "third": THIRD}[placement_shape]
        owner_name = {"member": "holder", "viewer": "viewer", "third": "third-box"}[placement_shape]
        with placement_mod.mutate(NETWORK, root, self_device=owner) as document:
            for key, provider, kind in (
                ("openai", "openai", "oauth-rotating"),
                (mcp_key, URL, "mcp-rotating"),
            ):
                document.declare(
                    key,
                    owner_device=owner,
                    owner_device_name=owner_name,
                    provider=provider,
                    kind=kind,
                    by=owner,
                )
                # The member-owned cell deliberately includes the owner among
                # holders: that is the shape whose generic borrow branch used
                # to hide the owner's own absent store.
                document.grant(key, PEER, scope="session", by=owner)
        if observation:
            observations = PlacementState(NETWORK, root=root)
            for key in ("openai", mcp_key):
                observations.observe(
                    key,
                    "owner_offline",
                    reason="no answer",
                    owner_device=owner,
                    retry_after_ms=15_000,
                )
            observations.save()

    auth = None
    if store_state in {"healthy", "open_wal", "orphan_wal"}:
        auth = _seed_mcp_row(root, URL)
        auth.upsert_credential("openai", {"type": "oauth", "access": "ready-openai-fixture"})
        if store_state == "healthy":
            auth.close()
            auth = None
        elif store_state == "orphan_wal":
            _orphan_the_wal(root, auth)
            auth = None
        else:
            assert (root / "auth.db-wal").stat().st_size > 0
    elif store_state == "corrupt":
        (root / "auth.db").write_bytes(b"not a database")
    else:
        assert store_state == "absent"
    return auth


def _truth_viewer(placement_shape: str) -> _FakeViewer:
    placement = {}
    if placement_shape != "self":
        owner = {"member": PEER, "viewer": VIEWER, "third": THIRD}[placement_shape]
        placement = {
            "owner_device": owner,
            "owner_device_name": "owner",
            "holders": [{"device": PEER, "scope": "session"}],
        }
    return _FakeViewer(device_id=VIEWER, rows=[], holds_mcp=False, placement=placement)


@pytest.mark.parametrize(
    ("placement_shape", "store_state", "ok", "code"),
    [
        (shape, state, expected_ok, expected_code)
        for (shape, state), (expected_ok, expected_code) in _CREDENTIAL_TRUTH_TABLE.items()
    ],
)
def test_credential_verdict_truth_table(
    tmp_path: Path, placement_shape: str, store_state: str, ok: bool, code: str
) -> None:
    """Every placement/store cell reaches its specified FINAL rendered verdict."""
    root = tmp_path / "cfg"
    auth = _truth_fixture(root, placement_shape, store_state)
    try:
        facts = readiness.collect_peer_facts(root)
        expected_fact = {"healthy": True, "open_wal": True, "absent": False}.get(store_state)
        assert facts["has_local"] is expected_fact
        assert facts["mcp"]["servers"][0]["has_row"] is expected_fact
        viewer = _truth_viewer(placement_shape)
        member = _member()
        rows = (
            readiness.model_credential_row(member, facts, viewer=viewer, peer_label="holder"),
            readiness.mcp_credential_rows(member, facts, viewer=viewer, peer_label="holder")[0],
        )
        for row in rows:
            expected_ok, expected_code = (ok, code)
            if row["capability"] == readiness.CAPABILITY_MCP_CREDENTIAL:
                expected_ok, expected_code = _MCP_CREDENTIAL_TRUTH_OVERRIDES.get(
                    (placement_shape, store_state), (ok, code)
                )
            assert row["ok"] is expected_ok, (placement_shape, store_state, row)
            assert row.get("code", "") == expected_code, (placement_shape, store_state, row)
            rendered = readiness.render_check_lines([row])
            assert row["detail"] in rendered[0]
            assert len(rendered) == 1 + (0 if row["ok"] else len(row["remedies"]))
    finally:
        if auth is not None:
            auth.close()


@pytest.mark.parametrize("placement_shape", ["member", "viewer", "third"])
@pytest.mark.parametrize("store_state", ["healthy", "absent", "corrupt", "open_wal", "orphan_wal"])
def test_observation_failure_precedes_store_uncertainty(
    tmp_path: Path, placement_shape: str, store_state: str
) -> None:
    """A real observation failure outranks uncertainty, never a positive own row."""
    root = tmp_path / "cfg"
    auth = _truth_fixture(root, placement_shape, store_state, observation=True)
    try:
        facts = readiness.collect_peer_facts(root)
        row = readiness.model_credential_row(
            _member(),
            facts,
            viewer=_truth_viewer(placement_shape),
            peer_label="holder",
        )
        if store_state in {"healthy", "open_wal"}:
            assert row["ok"] is True
            assert row["detail"] == "holder serves openai from its own login"
        else:
            assert row["ok"] is False
            assert row["code"] == readiness.CODE_OBSERVED_FAILURE
            assert "not reachable" in row["detail"]
        rendered = readiness.render_check_lines([row])
        assert row["detail"] in rendered[0]
    finally:
        if auth is not None:
            auth.close()


@pytest.mark.parametrize("viewer_state", ["corrupt", "orphan_wal"])
def test_viewer_unknown_is_not_no_credential(tmp_path: Path, viewer_state: str) -> None:
    """A viewer store that cannot be read must not get a sign-in-first remedy."""
    from local_operator.providers.auth_store import AuthStore
    from tests.unit.mcp.test_credential_status import URL

    peer_root = tmp_path / "peer"
    viewer_root = tmp_path / "viewer"
    peer_root.mkdir()
    viewer_root.mkdir()
    (peer_root / "mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": {"type": "http", "url": URL}}}),
        encoding="utf-8",
    )
    if viewer_state == "orphan_wal":
        _orphan_the_wal(viewer_root, _seed_mcp_row(viewer_root, URL))
    else:
        (viewer_root / "auth.db").write_bytes(b"not a database")
    viewer = None
    try:
        facts = readiness.collect_peer_facts(peer_root)
        assert facts["mcp"]["servers"][0]["has_row"] is False
        viewer = readiness.ViewerFacts(viewer_root, device_id=VIEWER)
        row = readiness.mcp_credential_rows(_member(), facts, viewer=viewer, peer_label="holder")[0]
        viewer.close()
        viewer = None

        assert row["ok"] is False
        assert row["code"] == readiness.CODE_UNKNOWN
        assert "this device's credential store could not be read" in row["detail"]
        rendered = readiness.render_check_lines([row])
        assert row["detail"] in rendered[0]
        assert "sign in here first" not in "\n".join(rendered)

        if viewer_state == "orphan_wal":
            # Control: the next writer recovers the orphaned WAL and checkpoints
            # it on close, after which the same store reads definitely.
            AuthStore(db_path=viewer_root / "auth.db", config_dir=viewer_root).close()
            control_viewer = readiness.ViewerFacts(viewer_root, device_id=VIEWER)
            try:
                control = readiness.mcp_credential_rows(
                    _member(), facts, viewer=control_viewer, peer_label="holder"
                )[0]
            finally:
                control_viewer.close()
            assert control["code"] == readiness.CODE_NOT_SHARED
            assert "does not share it" in control["detail"]
    finally:
        if viewer is not None:
            viewer.close()


def test_an_unopenable_store_answers_could_not_be_read(tmp_path: Path) -> None:
    """An ``auth.db`` that exists but cannot be opened is "could not be read",
    never a crash (convergence round 2, MAJOR class): every open keeps
    ``_open_store``'s absence answer (definite False / no rows) for an ABSENT
    store, and answers the tri-state ``None`` for one that fails to open — the
    same answer a store that fails mid-read already gets.
    """
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"notion": {"type": "http", "url": "https://mcp.notion.com/mcp"}}}
        ),
        encoding="utf-8",
    )
    (tmp_path / "auth.db").write_bytes(b"not a database")
    fact = viewer = readiness.ViewerFacts(tmp_path)
    try:
        assert viewer.holds_mcp_login("https://mcp.notion.com/mcp") is None
    finally:
        viewer.close()
    fact = readiness.collect_peer_facts(tmp_path)["mcp"]
    assert fact["servers"][0]["has_row"] is None
    assert readiness.has_local_provider_credential(tmp_path, "openai", read_only=True) is None
    viewer = readiness.ViewerFacts(tmp_path)
    try:
        assert viewer.holds_mcp_login("https://mcp.notion.com/mcp") is None
        assert viewer.provider_rows("openai") is None
    finally:
        viewer.close()


def test_mcp_servers_row_names_the_missing_file(tmp_path: Path) -> None:
    fact = readiness.mcp_servers_fact(tmp_path / "none")
    row = readiness.mcp_servers_row(_member(), _facts(mcp=fact), peer_label="cloud-node-1")
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_NO_MCP_SERVERS
    assert "no user-scope MCP servers" in row["detail"]
    remedy = " ".join(row["remedies"])
    assert "push the MCP server definitions" in remedy
    # D1 (design round 1): the remedy must name the verb that makes these rows
    # travel, and must not keep the clause this slice falsified ("server config
    # is per device and is not copied over the mesh") — a shipped surface may
    # not lie about its own sibling verb. §2.9 (2026-10-04): no command rides
    # the remedy — the verb is the product action, not a spelling to paste.
    assert "cloud-node-1" in remedy
    assert "per device" not in remedy and "not copied" not in remedy
    assert "`" not in remedy


@pytest.mark.parametrize(("count", "phrase"), [(1, "1 row withheld"), (2, "2 rows withheld")])
def test_mcp_servers_row_pluralises_its_withheld_tail(
    tmp_path: Path, count: int, phrase: str
) -> None:
    """Round 2, D5: the withheld tail is a person-facing register — "1 row",
    never "1 row(s)" (the same class as D4, one branch below it)."""
    fact = readiness.mcp_servers_fact(tmp_path / "none")
    fact["withheld"] = [f"shaped-{index}" for index in range(count)]
    row = readiness.mcp_servers_row(_member(), _facts(mcp=fact), peer_label="cloud-node-1")
    assert phrase + " from this report" in row["detail"]
    assert "row(s)" not in row["detail"]


def test_mcp_credential_rows_walk_the_verdict_chain(tmp_path: Path) -> None:
    servers = {
        "servers": [
            {
                "name": "mine",
                "url": "https://a.example/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": True,
            },
            {
                "name": "borrowed",
                "url": "https://b.example/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
                "has_placement": True,
            },
            {
                "name": "shared-to-me",
                "url": "https://c.example/mcp",
                "transport": "sse",
                "auth_declared": True,
                "has_row": False,
                "has_placement": True,
            },
            {
                # SHARED ON THIS DEVICE'S BOOKS, NOT PULLED THERE: the owner's
                # document says the peer is a holder, the peer's own answer says
                # it has no placement entry — the row must report the GAP.
                "name": "not-pulled",
                "url": "https://i.example/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
                "has_placement": False,
            },
            {
                "name": "unshared",
                "url": "https://d.example/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
            },
            {
                "name": "we-hold",
                "url": "https://e.example/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
            },
            {
                "name": "unreadable",
                "url": "https://f.example/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": None,
            },
            {
                "name": "declared",
                "url": "https://g.example/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
            },
            {
                "name": "soft",
                "url": "https://h.example/mcp",
                "transport": "http",
                "auth_declared": False,
                "has_row": False,
            },
            {
                "name": "stdio-one",
                "url": "",
                "transport": "stdio",
                "auth_declared": False,
                "has_row": None,
            },
        ],
        "withheld": [],
        "config_path": "/r/mcp.json",
    }

    class _PlacementViewer(_FakeViewer):
        def __init__(
            self,
            entries: dict[str, dict[str, Any]],
            *,
            holds_urls: set[str],
            root: Path | None = None,
        ) -> None:
            super().__init__(holds_mcp=False, root=root)
            self._entries = entries
            self._holds_urls = holds_urls

        def placement(
            self, *, provider: str = "", mcp_url: str = "", network_id: str = ""
        ) -> dict[str, Any]:
            return dict(self._entries.get(mcp_url, {}))

        def holds_mcp_login(self, url: str) -> bool | None:
            # Per-URL: "this device holds a login for the url" is a fact about
            # ONE server, and a viewer-wide True made every empty case read as
            # "we hold it, not shared".
            return url in self._holds_urls

    viewer = _PlacementViewer(
        {
            "https://b.example/mcp": {
                "owner_device": VIEWER,
                "holders": [{"device": PEER, "scope": "session"}],
            },
            "https://c.example/mcp": {
                "owner_device": THIRD,
                "holders": [{"device": PEER, "scope": "session"}],
            },
            "https://d.example/mcp": {
                "owner_device": VIEWER,
                "holders": [{"device": THIRD, "scope": "session"}],
            },
            "https://i.example/mcp": {
                "owner_device": VIEWER,
                "holders": [{"device": PEER, "scope": "session"}],
            },
        },
        holds_urls={"https://b.example/mcp", "https://e.example/mcp"},
        # The remedy resolves ``/mcp login``'s argument HERE (review R2/Q2).
        root=_mcp_config_root(tmp_path, "declared", "https://g.example/mcp"),
    )
    rows = readiness.mcp_credential_rows(
        _member(),
        _facts(mcp=servers),
        viewer=viewer,
        peer_label="cloud-node-1",
        viewer_label="damian-mac",
    )
    by_server = {(row.get("observed") or {}).get("server", ""): row for row in rows}
    assert "stdio-one" not in by_server, "stdio servers are listed, not credential-checked"
    assert by_server["mine"]["ok"] is True
    assert by_server["borrowed"]["ok"] is True and "borrow" in by_server["borrowed"]["detail"]
    # The promise is now made from the STORE as well as the books: this viewer
    # holds b.example's login, which is what a borrow there would be served from.
    assert "holds a shareable login" in by_server["borrowed"]["detail"]
    assert (
        by_server["shared-to-me"]["ok"] is True
        and "not verified from here" in by_server["shared-to-me"]["detail"]
    )
    assert (
        by_server["unshared"]["ok"] is False
        and by_server["unshared"]["code"] == readiness.CODE_NOT_SHARED
    )
    # WHO RUNS IT, NAMED (2026-11-05): the share command runs on the device that
    # holds the login — here, the caller's own — never on the peer.
    assert by_server["unshared"]["remedies"][0] == (
        "on damian-mac, run `lop network credential share mcp:https://d.example/mcp "
        "--with cloud-node-1` — the login is held here, so the share runs here, not on "
        "cloud-node-1"
    )
    assert by_server["not-pulled"]["ok"] is False
    assert by_server["not-pulled"]["code"] == readiness.CODE_NOT_SHARED
    assert "has not pulled the placement" in by_server["not-pulled"]["detail"]
    assert "pull the placement on cloud-node-1" in by_server["not-pulled"]["remedies"][0]
    assert by_server["we-hold"]["ok"] is False
    assert by_server["we-hold"]["remedies"][0] == (
        "on damian-mac, run `lop network credential share mcp:https://e.example/mcp "
        "--with cloud-node-1` — the login is held here, so the share runs here, not on "
        "cloud-node-1"
    )
    assert (
        by_server["unreadable"]["ok"] is False
        and by_server["unreadable"]["code"] == readiness.CODE_UNKNOWN
    )
    assert "run `/mcp login declared` here first" in by_server["declared"]["detail"]
    assert by_server["soft"]["detail"].startswith("if the `soft` server needs a sign-in")
    for row in by_server.values():
        assert row["capability"] == readiness.CAPABILITY_MCP_CREDENTIAL


def test_mcp_row_never_promises_a_borrow_this_device_cannot_fund(tmp_path: Path) -> None:
    """A share on the books is not a credential in the store (2026-11-06)."""
    url = "https://notion.example/mcp"
    servers = {
        "servers": [
            {
                "name": "notion",
                "url": url,
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
                "has_placement": True,
            }
        ],
        "withheld": [],
        "config_path": "/r/mcp.json",
    }
    placement = {
        url: {
            "owner_device": VIEWER,
            "owner_device_name": "damian-mac",
            "holders": [{"device": PEER, "scope": "session"}],
        }
    }

    class _PlacedViewer(_FakeViewer):
        """This device's store answer, with the placement the peer's share wrote."""

        def __init__(self, holds: bool | None, root: Path | None = None) -> None:
            super().__init__(holds_mcp=holds, root=root)

        def placement(
            self, *, provider: str = "", mcp_url: str = "", network_id: str = ""
        ) -> dict[str, Any]:
            return dict(placement.get(mcp_url, {}))

    def one(holds: bool | None) -> dict[str, Any]:
        rows = readiness.mcp_credential_rows(
            _member(),
            _facts(mcp=servers),
            viewer=_PlacedViewer(holds, _mcp_config_root(tmp_path, "notion", url)),
            peer_label="cloud-node-1",
            viewer_label="damian-mac",
        )
        assert len(rows) == 1
        return rows[0]

    empty = one(False)
    assert empty["ok"] is False, empty
    assert empty["code"] == readiness.CODE_NO_CREDENTIAL
    assert "a borrow there would be refused" in empty["detail"]
    assert "run `/mcp login notion` here first" in empty["remedies"][0]
    assert empty["observed"]["shareable_here"] is False
    assert empty["source"] == readiness.SOURCE_LOCAL

    unreadable = one(None)
    assert unreadable["ok"] is False, unreadable
    assert unreadable["code"] == readiness.CODE_UNKNOWN
    assert unreadable["observed"]["shareable_here"] is None

    served = one(True)
    assert served["ok"] is True, served
    assert "holds a shareable login" in served["detail"]
    assert served["observed"]["shareable_here"] is True


def test_the_login_command_names_this_devices_server_not_the_peers(tmp_path: Path) -> None:
    """R2-1/Q2-1: the command runs HERE, so its argument must resolve HERE.

    The peer's label for a server is the peer's business: a viewer that keys the
    URL as ``notion-work`` was told to run ``/mcp login notion`` (the peer's name),
    which this device answers with "MCP server 'notion' is not configured"; a
    viewer with no ``mcp.json`` at all was told to run the peer's name outright.
    """
    url = "https://notion.example/mcp"
    servers = {
        "servers": [
            {
                "name": "notion",
                "url": url,
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
            }
        ],
        "withheld": [],
        "config_path": "/r/mcp.json",
    }

    def root_at(parent: Path, entries: dict[str, str]) -> Path:
        root = parent / "cfg"
        root.mkdir(parents=True, exist_ok=True)
        (root / "mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        name: {"type": "http", "url": address} for name, address in entries.items()
                    }
                }
            ),
            encoding="utf-8",
        )
        return root

    def row_for(root: Path) -> dict[str, Any]:
        return readiness.mcp_credential_rows(
            _member(),
            _facts(mcp=servers),
            viewer=_FakeViewer(root=root),
            peer_label="cloud-node-1",
        )[0]

    # (a) this device has no entry for the URL: no command at all, and none of the
    # peer's name leaks into one.
    absent = row_for(root_at(tmp_path / "a", {}))
    assert "run `/mcp login notion`" not in absent["detail"]
    assert "/mcp login <name>` signs one in" in absent["detail"]

    # (b) this device keys it differently: THIS device's name wins.
    renamed = row_for(root_at(tmp_path / "b", {"notion-work": url}))
    assert "run `/mcp login notion-work` here first" in renamed["detail"]
    assert "/mcp login notion " not in renamed["detail"]


def test_mcp_owner_expiry_names_the_owner_in_the_row_and_remedy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The peer's last broker refusal is evidence about the OWNER, not itself.

    Drive the normal fact collector against real placement/evidence documents,
    then compose the row exactly as ``ready`` does. No token material is needed
    for this attribution check.
    """
    from local_operator.network import store
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.types import credential_key_for_mcp
    from tests.unit.mcp.test_credential_status import NETWORK
    from tests.unit.mcp.test_credential_status import PEER as OWNER
    from tests.unit.mcp.test_credential_status import SELF, URL, _place, _record

    root = tmp_path / "cfg"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    store.save(_record(), root)
    _place(root)
    mcp_state.record(
        NETWORK,
        credential_key_for_mcp(URL),
        state="expired",
        code="interactive_required",
        owner_device=OWNER,
        owner_name="macbook",
        root=root,
    )
    (root / "mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": {"type": "http", "url": URL}}}),
        encoding="utf-8",
    )

    fact = readiness.mcp_servers_fact(root)
    evidence = fact["servers"][0]["auth_evidence"]
    assert evidence["code"] == "interactive_required"
    viewer = _FakeViewer(
        device_id=OWNER,
        placement={
            "owner_device": OWNER,
            "owner_device_name": "macbook",
            "holders": [{"device": SELF, "scope": "session"}],
        },
    )
    rows = readiness.mcp_credential_rows(
        SimpleNamespace(device_id=SELF, name="holder"),
        _facts(mcp=fact),
        viewer=viewer,
        peer_label="holder",
    )

    assert rows[0]["ok"] is False
    assert rows[0]["code"] == readiness.CODE_OBSERVED_FAILURE
    assert "macbook: sign in again" in rows[0]["detail"]
    assert "holder's stored login" not in rows[0]["detail"]
    assert rows[0]["remedies"] == ["sign in again on macbook"]


def test_mcp_newer_local_expiry_outranks_older_owner_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real local grant supersedes an older owner refusal (review round 1, F-1)."""
    import asyncio

    from mcp.shared.auth import OAuthToken

    from local_operator.mcp.auth import TOKENS_OBTAINED_AT_KEY, McpTokenStorage
    from local_operator.network import store
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.types import credential_key_for_mcp
    from local_operator.providers.auth_store import AuthStore
    from tests.unit.mcp.test_credential_status import NETWORK
    from tests.unit.mcp.test_credential_status import PEER as OWNER
    from tests.unit.mcp.test_credential_status import SELF, URL, _place, _record

    root = tmp_path / "cfg"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    store.save(_record(), root)
    _place(root)
    key = credential_key_for_mcp(URL)
    mcp_state.record(
        NETWORK,
        key,
        state="expired",
        code="interactive_required",
        owner_device=OWNER,
        owner_name="macbook",
        root=root,
    )
    (root / "mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": {"type": "http", "url": URL}}}),
        encoding="utf-8",
    )
    auth = AuthStore(config_dir=root)
    try:
        storage = McpTokenStorage(URL, auth)
        # The interactive writer is the real local-grant seam. An access-only
        # grant with a zero-second lifetime is present but definitely expired;
        # no refresh or broker call is needed to construct this state.
        for lifetime in (3600, 0):
            asyncio.run(
                storage.set_tokens(
                    OAuthToken.model_validate(
                        {"access_token": "local-fixture-access", "expires_in": lifetime}
                    )
                )
            )
        local_row = auth.list_credentials("mcp-oauth")[0]
        assert mcp_state.load(NETWORK, root)[key]["at"] < local_row.data[TOKENS_OBTAINED_AT_KEY]
        fact = readiness.mcp_servers_fact(root)
        diagnostics = fact["servers"][0]["auth_diagnostics"]
        assert diagnostics["access_state"] == "expired"
        assert diagnostics["sharing_mode"] == "unavailable"
        assert diagnostics["refresh_presence"] == "absent"
        viewer = _FakeViewer(
            device_id=OWNER,
            placement={
                "owner_device": OWNER,
                "owner_device_name": "macbook",
                "holders": [{"device": SELF, "scope": "session"}],
            },
        )
        rows = readiness.mcp_credential_rows(
            SimpleNamespace(device_id=SELF, name="holder"),
            _facts(mcp=fact),
            viewer=viewer,
            peer_label="holder",
        )

        assert rows[0]["code"] == "local_grant_unavailable"
        assert "holder's stored login" in rows[0]["detail"]
        assert rows[0]["remedies"] == ["sign in again on holder"]
        assert diagnostics["grant_chain_at"] > mcp_state.load(NETWORK, root)[key]["at"]
    finally:
        auth.close()


def test_mcp_local_expiry_names_the_peer_in_the_row_and_remedy() -> None:
    """With no owner-expiry evidence, a local dead row remains a local repair."""
    server = {
        "name": "local",
        "url": "https://local.example.test/mcp",
        "transport": "http",
        "has_row": True,
        "has_placement": False,
        "auth_diagnostics": {"sharing_mode": "unavailable", "access_state": "expired"},
    }
    rows = readiness.mcp_credential_rows(
        _member(),
        _facts(mcp={"servers": [server]}),
        viewer=_FakeViewer(),
        peer_label="cloud-node-1",
    )

    assert rows[0]["code"] == "local_grant_unavailable"
    assert "cloud-node-1's stored login" in rows[0]["detail"]
    assert rows[0]["remedies"] == ["sign in again on cloud-node-1"]


def test_stdio_reference_rows_answer_from_the_peers_ref_states() -> None:
    """A stdio server is no longer skipped: its spawn environment is checked.

    Three answers, the design's three states: every ref resolves; a missing ref
    that has a placement entry somewhere (a share that has not arrived — copy
    remedy); and a missing ref with no placement at all (no source — set it or
    share it from the owner). A server with no refs produces no row: a vacuous
    pass would verify nothing.
    """
    servers = {
        "servers": [
            {"name": "gh", "transport": "stdio", "refs": [{"id": "GITHUB_TOKEN", "set": True}]},
            {"name": "stale", "transport": "stdio", "refs": [{"id": "SHARED_TOKEN", "set": False}]},
            {
                "name": "absent",
                "transport": "stdio",
                "refs": [{"id": "MISSING_TOKEN", "set": None}],
            },
            {"name": "plain", "transport": "stdio", "refs": []},
        ],
        "withheld": [],
        "config_path": "/r/mcp.json",
    }

    class _SecretViewer(_FakeViewer):
        def secret_placement(self, name: str) -> dict[str, Any]:
            if name == "SHARED_TOKEN":
                return {"owner_device": VIEWER, "holders": [{"device": PEER}]}
            return {}

    rows = readiness.mcp_credential_rows(
        _member(), _facts(mcp=servers), viewer=_SecretViewer(), peer_label="cloud-node-1"
    )
    by_server = {(row.get("observed") or {}).get("server", ""): row for row in rows}

    assert set(by_server) == {"gh", "stale", "absent"}
    assert by_server["gh"]["ok"] is True
    assert by_server["stale"]["ok"] is False
    assert by_server["stale"]["code"] == readiness.CODE_NOT_SHARED
    assert "have not reached cloud-node-1" in by_server["stale"]["detail"]
    assert "mcp credentials --repair" in by_server["stale"]["remedies"][0]
    assert by_server["absent"]["ok"] is False
    assert by_server["absent"]["code"] == readiness.CODE_NO_CREDENTIAL
    assert "MISSING_TOKEN" in by_server["absent"]["detail"]
    assert "set MISSING_TOKEN on cloud-node-1" in by_server["absent"]["remedies"][0]


def test_a_stdio_server_with_only_literal_credentials_gets_an_adopt_row() -> None:
    """The pre-fix state, now NAMED: a literal never travels until it is adopted.

    The row is driven by ``literal_keys`` (names only), carries an empty literal
    as nothing, and sends the operator to the owner-side adopt verb.
    """
    servers = {
        "servers": [
            {
                "name": "gh",
                "transport": "stdio",
                "refs": [],
                "literal_keys": [
                    {"server": "gh", "field": "env", "key": "GITHUB_TOKEN", "has_value": True},
                    {"server": "gh", "field": "env", "key": "EMPTY", "has_value": False},
                ],
            }
        ],
        "withheld": [],
        "config_path": "/r/mcp.json",
    }

    rows = readiness.mcp_credential_rows(
        _member(),
        _facts(mcp=servers),
        viewer=_FakeViewer(),
        peer_label="cloud-node-1",
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_NO_CREDENTIAL
    assert "literal values" in row["detail"]
    assert "env.GITHUB_TOKEN" in row["detail"]
    assert "EMPTY" not in row["detail"]
    assert "run lop network mcp credentials --adopt on cloud-node-1" in row["remedies"][0]
    assert "lop network mcp credentials --repair on cloud-node-1" in row["remedies"][0]
    assert row["observed"]["literal_keys"] == ["env.GITHUB_TOKEN"]


def test_an_http_literal_only_server_gets_the_adopt_row_not_a_sign_in() -> None:
    """`slack`'s static Authorization header: the operator HAS the credential.

    Sending this shape to "sign in here first" is a repair dead end; the row must
    name the literal binding, say which device holds it, and prescribe adoption
    followed by repair so the members actually receive the copy.
    """
    servers = {
        "servers": [
            {
                "name": "slack",
                "url": "https://slack.test/mcp",
                "transport": "http",
                "auth_declared": False,
                "has_row": False,
                "refs": [],
                "literal_keys": [
                    {
                        "server": "slack",
                        "field": "headers",
                        "key": "Authorization",
                        "has_value": True,
                    }
                ],
            }
        ],
        "withheld": [],
        "config_path": "/r/mcp.json",
    }

    rows = readiness.mcp_credential_rows(
        _member(), _facts(mcp=servers), viewer=_FakeViewer(), peer_label="cloud-node-1"
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_NO_CREDENTIAL
    assert "headers.Authorization" in row["detail"]
    assert "cloud-node-1" in row["detail"]
    assert "sign in here first" not in row["detail"]
    assert "sign in here first" not in " ".join(row["remedies"])
    assert "lop network mcp credentials --adopt on cloud-node-1" in row["remedies"][0]
    assert "lop network mcp credentials --repair on cloud-node-1" in row["remedies"][0]
    assert row["observed"]["literal_keys"] == ["headers.Authorization"]


def test_an_http_oauth_server_keeps_the_login_copy_even_with_literals(tmp_path: Path) -> None:
    """Literal handling must not hide a separate OAuth failure."""
    servers = {
        "servers": [
            {
                "name": "dd",
                "url": "https://dd.test/mcp",
                "transport": "http",
                "auth_declared": True,
                "has_row": False,
                "refs": [],
                "literal_keys": [
                    {"server": "dd", "field": "env", "key": "CLIENT_ID", "has_value": True}
                ],
            }
        ],
        "withheld": [],
        "config_path": "/r/mcp.json",
    }

    rows = readiness.mcp_credential_rows(
        _member(),
        _facts(mcp=servers),
        # The remedy resolves the name from THIS device's file (review R2/Q2).
        viewer=_FakeViewer(root=_mcp_config_root(tmp_path, "dd", "https://dd.test/mcp")),
        peer_label="cloud-node-1",
    )

    assert len(rows) == 1
    assert "run `/mcp login dd` here first" in rows[0]["detail"]
    assert "--adopt" not in " ".join(rows[0]["remedies"])


def test_mcp_servers_fact_publishes_refs_and_literal_keys_for_every_transport(
    root: Path,
) -> None:
    (root / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "gh": {
                        "type": "stdio",
                        "command": "x",
                        "env": {"GITHUB_TOKEN": "${GITHUB_TOKEN}", "PLAIN": "literal-value"},
                    },
                    "slack": {
                        "type": "http",
                        "url": "https://slack.test/mcp",
                        "headers": {"Authorization": "${Authorization}"},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    fact = readiness.mcp_servers_fact(root)
    rows = {row["name"]: row for row in fact["servers"]}

    assert {ref["id"]: ref["set"] for ref in rows["gh"]["refs"]} == {"GITHUB_TOKEN": False}
    assert rows["gh"]["literal_keys"] == [
        {"server": "gh", "field": "env", "key": "PLAIN", "has_value": True}
    ]
    assert {ref["id"] for ref in rows["slack"]["refs"]} == {"Authorization"}
    # The literal's VALUE never appears in the fact payload.
    assert "literal-value" not in json.dumps(fact)


def test_shareable_lines_render_every_login_state_once() -> None:
    """One renderer for the CLI and the agent digest (design §2), so the two cannot
    drift the way the readiness rows once did.

    Both row kinds render (Radient org projection): MCP-server rows keep their
    three-valued login state, and a PROVIDER-LOGIN row — which only exists when the
    login is held — renders the held sentence plus the identity it was read from —
    and, for Radient only, its person-scope caution line (design review round 1,
    D1)."""
    rows = [
        {
            "server": "slack",
            "transport": "http",
            "login_here": True,
            "remedy": "lop network credential share mcp:https://h.example/mcp --with <device>",
            "shared_with": [{"device": "d_1", "name": "cloud-node-1", "scope": "session"}],
        },
        {
            "server": "notion",
            "transport": "sse",
            "login_here": False,
            "remedy": "sign in here first",
            "shared_with": [],
        },
        {"server": "odd", "transport": "http", "login_here": None, "remedy": "", "shared_with": []},
        {
            "provider": "radient",
            "kind": "oauth-rotating",
            "identity_label": "owner@example.test",
            "remedy": "lop network credential share radient --with <device>",
            "shared_with": [{"device": "d_2", "name": "cloud-node-1", "scope": "session"}],
        },
    ]
    assert readiness.shareable_lines(rows) == [
        "shareable here:",
        "  slack  http  login held — share: lop network credential share mcp:https://h.example/mcp"
        " --with <device>",
        "      shared with cloud-node-1 (session)",
        "  notion  sse  no login here yet — sign in here first",
        "  odd  http  login state not known — this device's credential store could not be read",
        "  radient  oauth-rotating  login held — share: lop network credential share radient"
        " --with <device>",
        "      organization account — share only to your own devices",
        "      signed in as owner@example.test",
        "      shared with cloud-node-1 (session)",
    ]
    # A provider row without a label renders the single line; the identity line is
    # optional, not a placeholder that prints as empty.
    assert readiness.shareable_lines(
        [
            {
                "provider": "openai",
                "kind": "api-key-static",
                "identity_label": "",
                "remedy": "lop network credential share openai --with <device>",
                "shared_with": [],
            }
        ]
    ) == [
        "shareable here:",
        "  openai  api-key-static  login held — share: lop network credential share openai"
        " --with <device>",
    ]
    # The Radient caution is not an identity line: it renders with the label
    # absent too. The openai cell above pins that no other provider carries it.
    assert readiness.shareable_lines(
        [
            {
                "provider": "radient",
                "kind": "oauth-rotating",
                "identity_label": "",
                "remedy": "lop network credential share radient --with <device>",
                "shared_with": [],
            }
        ]
    ) == [
        "shareable here:",
        "  radient  oauth-rotating  login held — share: lop network credential share radient"
        " --with <device>",
        "      organization account — share only to your own devices",
    ]
    assert readiness.shareable_lines([]) == []


# ---------------------------------------------------------------------------
# (g) tooling — the lane's inventory: absence, off-PATH, and the gh login
# ---------------------------------------------------------------------------


def _fake_tool(path: Path) -> None:
    """An executable file a ``shutil.which`` probe will find."""
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)


def _tooling_home(tmp_path: Path) -> Path:
    home = tmp_path / "peer-home"
    home.mkdir()
    return home


def test_tooling_fact_resolves_on_path_off_path_and_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 2026-10-06 anchor, at the fact level: node present, gh OFF-PATH.

    The two probe states the request separates — "not installed" and "installed
    but not on PATH" — must be distinguishable from the FACTS, and the off-PATH
    one must carry the absolute path the remedy will name.
    """
    tool_bin = tmp_path / "bin"
    tool_bin.mkdir()
    _fake_tool(tool_bin / "node")
    home = _tooling_home(tmp_path)
    (home / ".local" / "bin").mkdir(parents=True)
    _fake_tool(home / ".local" / "bin" / "gh")
    monkeypatch.setenv("PATH", str(tool_bin))

    fact = readiness.tooling_fact(home)

    assert fact["tools"]["node"] == {"state": "on_path", "path": str(tool_bin / "node")}
    assert fact["tools"]["gh"] == {
        "state": "off_path",
        "path": str(home / ".local" / "bin" / "gh"),
    }
    assert fact["tools"]["glab"]["state"] == "absent"
    assert fact["local_bin_dir"] == str(home / ".local" / "bin")


def test_tooling_fact_answers_unknown_when_a_probe_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probe that RAISES is neither a pass nor an absence (the tri-state rule)."""

    def _boom(name: str, *, path: str | None = None) -> str | None:
        raise PermissionError(name)

    monkeypatch.setattr(readiness, "_resolve_program", _boom)
    fact = readiness.tooling_fact(tmp_path)
    assert {cell["state"] for cell in fact["tools"].values()} == {"unknown"}
    assert fact["tools"]["gh"]["reason"] == "PermissionError"


def test_tooling_fact_reads_the_gh_login_structurally_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hosts.yml: existence AND an entry, from structure, never material.

    The shaped token is assembled at runtime (the ``AKIA`` discipline): a
    literal would be rewritten by the session's own scrubber before this file
    could pin that it never travels.
    """
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    home = _tooling_home(tmp_path)
    hosts = home / ".config" / "gh" / "hosts.yml"
    hosts.parent.mkdir(parents=True)
    token = "".join(("gho_", "F" * 16))
    hosts.write_text(
        f"github.com:\n    user: octocat\n    oauth_token: {token}\n    git_protocol: https\n",
        encoding="utf-8",
    )
    fact = readiness.tooling_fact(home)
    assert fact["gh_auth"]["hosts_file"] is True
    assert fact["gh_auth"]["has_entry"] is True
    assert fact["gh_auth"]["config_path"].endswith("hosts.yml")
    assert token not in json.dumps(fact)

    # Logged out: the file remains, the entry is gone — the state the request
    # says existence alone cannot answer.
    hosts.write_text("", encoding="utf-8")
    assert readiness.tooling_fact(home)["gh_auth"]["has_entry"] is False

    # A file that cannot be read answers None with the reason — never False.
    hosts.unlink()
    hosts.mkdir()
    unreadable = readiness.tooling_fact(home)["gh_auth"]
    assert unreadable["hosts_file"] is True and unreadable["has_entry"] is None
    assert unreadable["reason"], unreadable

    # No file at all: a definite "no stored login".
    hosts.rmdir()
    missing = readiness.tooling_fact(home)["gh_auth"]
    assert missing["hosts_file"] is False and missing["has_entry"] is False


def test_tooling_fact_creates_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The read-only discipline, applied to the new fact collector."""
    home = _tooling_home(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    before = sorted(str(path.relative_to(home)) for path in home.rglob("*"))
    readiness.tooling_fact(home)
    after = sorted(str(path.relative_to(home)) for path in home.rglob("*"))
    assert after == before


def _tooling_section(
    *,
    absent: list[str] | None = None,
    off_path: dict[str, str] | None = None,
    unknown: list[str] | None = None,
    has_entry: Any = True,
    hosts_file: bool = True,
    reason: str = "",
    platform: str = "linux",
    package_manager: str = "apt-get",
    local_bin_dir: str = "/home/x/.local/bin",
) -> dict[str, Any]:
    """A ``tooling`` fact section, state by state, the way the collector ships it."""
    absent = absent or []
    off_path = dict(off_path or {})
    unknown = unknown or []
    tools: dict[str, Any] = {}
    for name in readiness.TOOLING_TOOLS:
        if name in absent:
            tools[name] = {"state": "absent", "path": ""}
        elif name in off_path:
            tools[name] = {"state": "off_path", "path": off_path[name]}
        elif name in unknown:
            tools[name] = {"state": "unknown", "path": "", "reason": "PermissionError"}
        else:
            tools[name] = {"state": "on_path", "path": f"/usr/local/bin/{name}"}
    gh_auth: dict[str, Any] = {
        "hosts_file": hosts_file,
        "has_entry": has_entry,
        "config_path": "/home/x/.config/gh/hosts.yml",
    }
    if reason:
        gh_auth["reason"] = reason
    return {
        "tools": tools,
        "gh_auth": gh_auth,
        "local_bin_dir": local_bin_dir,
        "platform": platform,
        "package_manager": (
            {"name": package_manager, "path": f"/usr/bin/{package_manager}"}
            if package_manager
            else {"name": "", "path": ""}
        ),
    }


def test_tooling_row_is_unknown_when_the_answer_lacked_the_section() -> None:
    row = readiness.tooling_row(_member(), _facts(tooling=None), peer_label="cloud-node-1")
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNKNOWN
    assert "did not carry this check" in row["detail"]


def test_tooling_row_ok_names_the_toolchain() -> None:
    row = readiness.tooling_row(
        _member(), _facts(tooling=_tooling_section()), peer_label="cloud-node-1"
    )
    assert row["ok"] is True
    assert row["capability"] == readiness.CAPABILITY_TOOLING
    assert row["class"] == readiness.CLASS_EQUIPMENT
    assert "gh, glab, node, npm, make, docker" in row["detail"]
    assert "stored GitHub CLI login" in row["detail"]
    assert row["remedies"] == []


def test_tooling_row_separates_absent_off_path_and_login_states() -> None:
    """Three remedy-bearing states, three codes — an install, a PATH fix, a sign-in."""
    absent_row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(absent=["node", "npm", "make", "docker"])),
        peer_label="cloud-node-1",
    )
    assert absent_row["ok"] is False and absent_row["code"] == readiness.CODE_NOT_INSTALLED
    # The scope rides the clause (review round 1, MINOR-1): never "not installed".
    assert (
        "has no node, npm, make and docker on its PATH or in ~/.local/bin" in absent_row["detail"]
    )
    install_remedies = " ".join(absent_row["remedies"])
    # COMMAND-EXACT (2026-11-05): the row names the one line a person runs on that
    # device, with that device's own package manager, and the tool names it covers.
    assert "sudo apt-get install -y nodejs npm make docker.io" in install_remedies
    assert "install node, npm, make and docker" in install_remedies

    off_path_row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(off_path={"gh": "/Users/x/.local/bin/gh"})),
        peer_label="cloud-node-1",
    )
    assert off_path_row["ok"] is False and off_path_row["code"] == readiness.CODE_NOT_ON_PATH
    joined = " ".join(off_path_row["remedies"])
    assert "/Users/x/.local/bin/gh" in joined and "/Users/x/.local/bin" in joined
    assert 'export PATH="/Users/x/.local/bin:$PATH"' in joined

    login_row = readiness.tooling_row(
        _member(), _facts(tooling=_tooling_section(has_entry=False)), peer_label="cloud-node-1"
    )
    assert login_row["ok"] is False and login_row["code"] == readiness.CODE_NOT_AUTHENTICATED
    assert "has no GitHub CLI login of its own" in login_row["detail"]
    assert "gh auth login" in " ".join(login_row["remedies"])


def test_tooling_row_names_the_anchor_devices_gaps() -> None:
    """cloud-node-1 as the request describes it: node/npm/make/docker absent, gh
    present but off-PATH and not signed in — ONE row, all three fixes named."""
    row = readiness.tooling_row(
        _member(),
        _facts(
            tooling=_tooling_section(
                absent=["node", "npm", "make", "docker"],
                off_path={"gh": "/Users/x/.local/bin/gh"},
                has_entry=False,
            )
        ),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_NOT_INSTALLED
    detail = row["detail"]
    assert "has no node, npm, make and docker on its PATH or in ~/.local/bin" in detail
    assert "gh installed but not on its PATH" in detail
    assert "has no GitHub CLI login of its own" in detail
    assert row["observed"] == {
        "absent": ["node", "npm", "make", "docker"],
        "off_path": ["gh"],
        "unknown": [],
        "gh_login": "absent",
    }
    # Install, PATH fix, the github share (2026-11-23: push needs a GRANT, so it
    # leads the login remedies), and the now-optional gh login.
    assert len(row["remedies"]) == 4
    # PR #4497 design D1 / QA Q3: the row is red for missing binaries, so their
    # fixes lead (install -> PATH -> share -> optional login), matching the code
    # cell's own ordering.
    remedies = row["remedies"]
    assert remedies[0].startswith("on cloud-node-1, run `"), remedies
    assert "to install node, npm, make and docker there" in remedies[0], remedies
    assert "gh is installed at /Users/x/.local/bin/gh but not on its PATH" in remedies[1]
    assert _GITHUB_SHARE in remedies[2], remedies
    assert remedies[3].startswith("optional: on cloud-node-1, `gh auth login`"), remedies


_GITHUB_SHARE = "lop network credential share github --with cloud-node-1"


@pytest.mark.parametrize(
    ("github", "placement"),
    [
        # No own source, no share.
        ({"source": ""}, {}),
        # A share standing for another device only: not this peer's.
        ({"source": ""}, {"owner_device": VIEWER, "holders": [{"device": "d_other"}]}),
    ],
)
def test_tooling_login_gap_without_a_share_leads_with_the_share_verb(
    github: dict[str, Any], placement: dict[str, Any]
) -> None:
    """2026-11-23: push/PR-write on a peer need a GRANTED github credential, not a
    gh login (network guide). The share verb leads; the peer's own login is named
    as optional, and the row asserts no outcome for offloaded work."""
    row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(has_entry=False), github=github),
        peer_label="cloud-node-1",
        viewer=_FakeViewer(placement=placement),
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_NOT_AUTHENTICATED
    assert "fail" not in row["detail"], row["detail"]
    # Design D3: the real gap leads; the optional login is a parenthetical.
    assert row["detail"].startswith(
        "no GitHub credential is shared with cloud-node-1, so pushes and PR writes there "
        "have none to use (its own GitHub CLI login is optional and not set up)"
    ), row["detail"]
    remedies = row["remedies"]
    assert _GITHUB_SHARE in remedies[0], remedies
    # Design D5: the double has no ladder to read, so the device is named by what
    # it needs, not as "the device that holds a GitHub login".
    assert remedies[0].startswith(
        "on a device with a limited GitHub token or a GitHub App, run `"
    ), remedies
    assert remedies[-1].startswith("optional: on cloud-node-1, `gh auth login`"), remedies
    assert "not what makes pushes or PR writes work" in remedies[-1]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("token", "pushes and PR writes there use the GITHUB_TOKEN it holds"),
        ("app", "pushes and PR writes there use the GitHub App credential it holds"),
    ],
)
def test_tooling_login_gap_with_its_own_credential_is_a_clean_green(
    source: str, expected: str
) -> None:
    """QA Q2 / design D4: the peer's own arm is not "granted", and an ok row does
    not open on the missing login as a caveat."""
    row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(has_entry=False), github={"source": source}),
        peer_label="cloud-node-1",
        viewer=_FakeViewer(placement={}),
    )
    assert row["ok"] is True, row
    assert row["detail"] == (
        "cloud-node-1 has the lane toolchain (gh, glab, node, npm, make, docker); "
        f"{expected} (no GitHub CLI login is needed)"
    )
    assert "granted" not in row["detail"] and "optional" not in row["detail"]
    assert row["remedies"] == []
    assert row["observed"]["gh_login"] == "absent"


_SHARE_FROM_HERE = {
    "owner_device": VIEWER,
    "owner_device_name": "damian-mac",
    "holders": [{"device": PEER, "scope": "device"}],
}


def _tooling_and_git(viewer: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """One report's tooling and git rows for a peer with no gh login and no own arm."""
    facts = _facts(tooling=_tooling_section(has_entry=False), github={"source": ""})
    tooling = readiness.tooling_row(_member(), facts, peer_label="cloud-node-1", viewer=viewer)
    git = _github_row({"source": "", "has_local": False}, viewer=viewer)
    return tooling, git


def test_tooling_green_on_a_share_from_here_needs_this_device_to_lend(tmp_path: Path) -> None:
    """PR #4497 review R1-1 / QA Q1 (MAJOR): a holder entry is not a credential.

    With this device named as the share's source, the tooling row is green ONLY
    when this device's own ladder can fund the borrow — read with a REAL root
    (the earlier green cell passed only because its double had no root)."""
    from local_operator.network.credentials import github as github_mod
    from local_operator.secrets import access

    root = tmp_path / "cfg"
    root.mkdir()
    viewer = _GithubViewer(root, placement=_SHARE_FROM_HERE)

    # Empty ladder: the share stands but would be refused at no_source.
    tooling, git = _tooling_and_git(viewer)
    assert tooling["ok"] is False and tooling["code"] == readiness.CODE_NOT_AUTHENTICATED
    assert "holds no GitHub credential to lend" in tooling["detail"], tooling["detail"]
    assert "use the GitHub credential" not in tooling["detail"]
    # The git row of the same report says the same thing.
    assert "holds no GitHub credential to lend" in git["detail"]
    remedies = tooling["remedies"]
    # The one step that fixes it, the same one the refusal and the listing name.
    assert remedies[0] == github_mod.limited_token_step(""), remedies
    assert not any(_GITHUB_SHARE in remedy for remedy in remedies), remedies
    assert remedies[-1].startswith("optional: on cloud-node-1, `gh auth login`")

    # A real source here: green, worded as this device's share, no caveat first.
    access.open_store(root, create=True).set("GITHUB_APP", b'{"app_id": "1"}')
    tooling, git = _tooling_and_git(viewer)
    assert tooling["ok"] is True, tooling
    assert tooling["detail"] == (
        "cloud-node-1 has the lane toolchain (gh, glab, node, npm, make, docker); "
        "pushes and PR writes there use the GitHub credential this device shares with "
        "it (no GitHub CLI login of its own is needed)"
    )
    assert "borrows a grant from damian-mac" in git["detail"]


def test_tooling_green_on_a_share_from_here_with_an_unreadable_ladder_is_unknown(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cfg-unreadable"
    root.mkdir()
    (root / "secrets").mkdir()
    (root / "secrets" / "store.db").write_bytes(b"not a database")
    tooling, git = _tooling_and_git(_GithubViewer(root, placement=_SHARE_FROM_HERE))
    assert tooling["ok"] is False, tooling
    assert "could not be resolved" in tooling["detail"]
    assert "is not known" in tooling["detail"]
    assert "use the GitHub credential" not in tooling["detail"]
    assert "could not be resolved" in git["detail"] and "not known" in git["detail"]
    assert tooling["remedies"][0].startswith("check that this device's secret store can be read")
    assert not any(_GITHUB_SHARE in remedy for remedy in tooling["remedies"])


def test_tooling_share_from_another_device_states_the_share_not_the_outcome() -> None:
    """Review R1-3 / design D4: this report cannot read the owner's store."""
    placement = {
        "owner_device": "d_" + "c" * 32,
        "owner_device_name": "studio",
        "holders": [{"device": PEER, "scope": "device"}],
    }
    row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(has_entry=False), github={"source": ""}),
        peer_label="cloud-node-1",
        viewer=_FakeViewer(placement=placement),
    )
    assert row["ok"] is True, row
    assert row["detail"] == (
        "cloud-node-1 has the lane toolchain (gh, glab, node, npm, make, docker); "
        "a GitHub credential is shared with it from studio for pushes and PR writes "
        "(no GitHub CLI login of its own is needed); whether studio can serve it is "
        "decided there"
    )


def test_the_share_remedy_names_this_device_when_it_can_lend(tmp_path: Path) -> None:
    """Design D5: "the device that holds a GitHub login" named no device."""
    from local_operator.secrets import access

    root = tmp_path / "cfg"
    root.mkdir()
    access.open_store(root, create=True).set("GITHUB_APP", b'{"app_id": "1"}')
    row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(has_entry=False), github={"source": ""}),
        peer_label="cloud-node-1",
        viewer=_GithubViewer(root, placement={}),
    )
    assert row["ok"] is False
    assert row["remedies"][0].startswith(f"on this device, run `{_GITHUB_SHARE}`"), row


def test_tooling_login_gap_without_a_viewer_names_the_share_without_asserting() -> None:
    row = readiness.tooling_row(
        _member(), _facts(tooling=_tooling_section(has_entry=False)), peer_label="cloud-node-1"
    )
    assert _GITHUB_SHARE in row["remedies"][0]
    assert "no GitHub credential is shared" not in row["detail"]
    assert row["detail"] == (
        "cloud-node-1 has no GitHub CLI login of its own (optional); this device "
        "cannot tell whether a GitHub credential is shared with it"
    )
    assert "fail" not in row["detail"]


def test_the_install_remedy_names_the_devices_own_command() -> None:
    """Command-exact, per device (2026-11-05): the line a person runs THERE.

    Same absent set, two devices: a Homebrew Mac gets ``brew install`` plus the
    developer-tools command macOS really needs for ``make``, a Debian node gets
    one ``apt-get`` line. Neither says "ask Local Operator to install …" — that
    sentence named no command and no way to run one.
    """
    absent = ["node", "npm", "make", "docker"]
    mac = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(absent=absent, platform="darwin", package_manager="brew")),
        peer_label="cloud-node-1",
    )
    assert mac["remedies"][0] == (
        "on cloud-node-1, run `brew install node docker`, then `xcode-select --install` "
        "to install node, npm, make and docker there (npm ships with node), then re-check"
    )
    debian = readiness.tooling_row(
        _member(),
        _facts(
            tooling=_tooling_section(absent=absent, platform="linux", package_manager="apt-get")
        ),
        peer_label="cloud-node-1",
    )
    assert debian["remedies"][0] == (
        "on cloud-node-1, run `sudo apt-get install -y nodejs npm make docker.io` to "
        "install node, npm, make and docker there, then re-check"
    )
    # A manager this build cannot name keeps an honest sentence: the tools, the
    # device, and no command that might not exist there.
    fedora = readiness.tooling_row(
        _member(),
        _facts(
            tooling=_tooling_section(absent=["gh", "glab"], platform="linux", package_manager="dnf")
        ),
        peer_label="cloud-node-1",
    )
    assert fedora["remedies"][0] == (
        "on cloud-node-1, install gh and glab with that device's own package manager "
        "(for example `brew install` on macOS or `sudo apt-get install` on Debian/Ubuntu), "
        "then re-check"
    )
    for row in (mac, debian, fedora):
        assert row["ok"] is False
        assert row["code"] == readiness.CODE_NOT_INSTALLED
        # Still non-gating equipment: naming a command never made this row a gate.
        assert readiness.onboarding_failures([row]) == []


def test_the_probe_prefers_the_distributions_manager_over_a_user_space_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Debian host with Linuxbrew installed still resolves apt-get (R1-4, round 1).

    Both managers are present here, and the fixed ``brew``-first order used to
    report Linuxbrew — for which this build has no recipe, so the row fell to the
    generic "that device's own package manager" sentence even though
    ``sudo apt-get install`` works on that host. The presence of a user-space
    manager says nothing about which manager owns the system. macOS keeps
    resolving ``brew``: it has no distribution manager to find.
    """
    installed = {"brew": "/home/linuxbrew/.linuxbrew/bin/brew", "apt-get": "/usr/bin/apt-get"}
    monkeypatch.setattr(readiness, "_resolve_program", lambda name, path=None: installed.get(name))

    assert readiness._package_manager_fact("linux") == {
        "name": "apt-get",
        "path": "/usr/bin/apt-get",
    }
    assert readiness._package_manager_fact("darwin") == {
        "name": "brew",
        "path": "/home/linuxbrew/.linuxbrew/bin/brew",
    }

    # End to end on the row: the fact the probe now reports is the one that
    # renders a command the operator can paste there.
    absent = ["gh", "glab"]
    row = readiness.tooling_row(
        _member(),
        _facts(
            tooling=_tooling_section(
                absent=absent,
                platform="linux",
                package_manager=readiness._package_manager_fact("linux")["name"],
            )
        ),
        peer_label="cloud-node-1",
    )
    assert row["remedies"][0] == (
        "on cloud-node-1, run `sudo apt-get install -y gh glab` to install gh and glab "
        "there, then re-check"
    )


def test_an_on_path_gap_names_the_export_to_fix_it() -> None:
    row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(off_path={"node": "/Users/x/.nvm/versions/node/bin/node"})),
        peer_label="cloud-node-1",
    )

    assert row["remedies"][0] == (
        "on cloud-node-1, node is installed at /Users/x/.nvm/versions/node/bin/node but "
        "not on its PATH: put that directory on the PATH there (`export "
        'PATH="/Users/x/.nvm/versions/node/bin:$PATH"` in the shell that runs the work, '
        "or the same line in that device's shell profile) (work can use that path "
        "directly meanwhile)"
    )


def test_a_login_fact_that_cannot_be_read_is_unknown_with_its_reason() -> None:
    """Review round 1, NIT-1: only a real ``False`` reads "no stored login".

    A skewed peer's non-boolean value, ``None`` from an unreadable file, and an
    answer that carried no login fact at all all map to ``unknown`` — each with
    the reason it has — never to a claim the fact does not support.
    """
    malformed = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(has_entry="yes")),
        peer_label="cloud-node-1",
    )
    assert malformed["ok"] is False and malformed["code"] == readiness.CODE_UNKNOWN
    assert malformed["observed"]["gh_login"] == "unknown"
    assert (
        "could not read its stored GitHub CLI login (the reported value was not a boolean)"
        in malformed["detail"]
    )

    unreadable = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(has_entry=None, reason="IsADirectoryError")),
        peer_label="cloud-node-1",
    )
    assert unreadable["code"] == readiness.CODE_UNKNOWN
    assert "could not read its stored GitHub CLI login (IsADirectoryError)" in unreadable["detail"]

    # An answer that carried no ``has_entry`` at all: unknown, named as such.
    no_login_fact = {
        "tools": {
            name: {"state": "on_path", "path": f"/usr/local/bin/{name}"}
            for name in readiness.TOOLING_TOOLS
        },
        "gh_auth": {"hosts_file": True, "config_path": "/home/x/.config/gh/hosts.yml"},
        "local_bin_dir": "/home/x/.local/bin",
    }
    uncarried = readiness.tooling_row(
        _member(), _facts(tooling=no_login_fact), peer_label="cloud-node-1"
    )
    assert (
        "could not read its stored GitHub CLI login (the answer did not carry the login fact)"
        in uncarried["detail"]
    )


def test_a_failed_tooling_row_is_warn_named_and_never_holds_onboarding() -> None:
    """Non-gating (2026-10-06): the lane reads the gap; the onboarding fold must not."""
    row = readiness.tooling_row(
        _member(),
        _facts(tooling=_tooling_section(absent=["docker"])),
        peer_label="cloud-node-1",
    )
    assert readiness.CAPABILITY_TOOLING in readiness.NON_GATING_EQUIPMENT
    assert readiness.row_state(row) == readiness.ROW_STATE_WARN
    assert row["ok"] is False  # reported, not rewritten
    assert readiness.onboarding_failures([row]) == []
    line = readiness.render_check_lines([row])[0]
    assert line.startswith("warn readiness tooling cloud-node-1:")
    assert line.endswith(f"— {readiness.NON_GATING_NOTE}")


def test_the_checklist_gains_the_tooling_cell_for_a_peer_that_cannot_answer() -> None:
    member = _member()
    assert readiness.CAPABILITY_TOOLING in readiness.PEER_SIDE_CHECKS
    too_old = readiness._peer_too_old_rows(member)  # noqa: SLF001 — the cell's subject
    tooling = next(row for row in too_old if row["capability"] == readiness.CAPABILITY_TOOLING)
    assert tooling["code"] == readiness.CODE_PEER_TOO_OLD
    assert "ask Local Operator to update it" in " ".join(tooling["remedies"])


# ---------------------------------------------------------------------------
# (b) build parity
# ---------------------------------------------------------------------------


def test_build_row_compares_versions_and_degrades() -> None:
    equal = readiness.build_row(
        _member(),
        peer_build={"version": "0.64.1", "source_ref": "abc"},
        own_build={"version": "0.64.1", "source_ref": "def"},
        peer_label="cloud-node-1",
    )
    assert equal["ok"] is True
    assert "0.64.1" in equal["detail"]

    behind = readiness.build_row(
        _member(),
        peer_build={"version": "0.63.2", "source_ref": "abc"},
        own_build={"version": "0.64.1", "source_ref": "def"},
        peer_label="cloud-node-1",
    )
    assert behind["ok"] is False and behind["code"] == readiness.CODE_BEHIND
    assert "runs 0.63.2" in behind["detail"] and "0.64.1" in behind["detail"]
    assert any(
        "ask Local Operator to update it there" in remedy and "cloud-node-1" in remedy
        for remedy in behind["remedies"]
    )

    ahead = readiness.build_row(
        _member(),
        peer_build={"version": "0.66.0", "source_ref": "abc"},
        own_build={"version": "0.64.1", "source_ref": "def"},
        peer_label="cloud-node-1",
    )
    assert ahead["ok"] is False and ahead["code"] == readiness.CODE_AHEAD
    assert any("this device" in remedy for remedy in ahead["remedies"])

    unknown = readiness.build_row(
        _member(), peer_build={}, own_build={"version": "0.64.1"}, peer_label="cloud-node-1"
    )
    assert unknown["ok"] is False and unknown["code"] == readiness.CODE_UNKNOWN
    assert "did not arrive" in unknown["detail"]

    unparsable = readiness.build_row(
        _member(),
        peer_build={"version": "0.28.0rc1"},
        own_build={"version": "0.64.1"},
        peer_label="cloud-node-1",
    )
    assert unparsable["ok"] is False and unparsable["code"] == readiness.CODE_UNKNOWN


def test_compare_builds_is_the_one_version_ordering() -> None:
    """The ordering ``peers`` and ``ready`` share, so the two cannot disagree about
    which side is behind; unknown covers absent, unparsable, and neither-side-stated."""
    assert readiness.compare_builds({"version": "0.64.1"}, {"version": "0.64.1"}) == (
        readiness.BuildComparison("equal", "0.64.1", "0.64.1")
    )
    behind = readiness.compare_builds({"version": "0.63.2"}, {"version": "0.64.1"})
    assert (behind.state, behind.peer_version, behind.own_version) == (
        "behind",
        "0.63.2",
        "0.64.1",
    )
    assert readiness.compare_builds({"version": "0.66.0"}, {"version": "0.64.1"}).state == "ahead"
    assert readiness.compare_builds({}, {"version": "0.64.1"}).state == "unknown"
    assert (
        readiness.compare_builds({"version": "0.28.0rc1"}, {"version": "0.64.1"}).state == "unknown"
    )
    assert readiness.compare_builds(None, None).state == "unknown"
    assert readiness.compare_builds({"version": "0.64.1"}, "not-a-mapping").state == "unknown"


def test_build_suffix_speaks_only_when_a_version_is_known() -> None:
    assert readiness.build_suffix(readiness.BuildComparison("unknown", "", "")) == ""
    assert (
        readiness.build_suffix(readiness.BuildComparison("equal", "0.64.1", "0.64.1"))
        == "  build 0.64.1"
    )
    assert (
        readiness.build_suffix(readiness.BuildComparison("ahead", "0.66.0", "0.64.1"))
        == "  build 0.66.0"
    )
    assert readiness.build_suffix(readiness.BuildComparison("behind", "0.63.2", "0.64.1")) == (
        "  build 0.63.2 — behind this device (0.64.1); ask Local Operator to update it there"
    )


# ---------------------------------------------------------------------------
# (e) model credential
# ---------------------------------------------------------------------------


def test_model_credential_row_resolves_no_default_first() -> None:
    row = readiness.model_credential_row(
        _member(),
        _facts(
            default_model={
                "hosting": "",
                "model_name": "",
                "resolved": False,
                "reason": "no config.yml",
            }
        ),
        viewer=_FakeViewer(),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_NOT_CONFIGURED
    assert "/model default" in row["remedies"][0]


@pytest.mark.parametrize(
    ("over", "viewer_kwargs", "ok", "needle"),
    [
        ({"has_local": True}, {}, True, "own login"),
        (
            {
                "credential_placement": {
                    "owner_device": VIEWER,
                    "holders": [{"device": PEER, "scope": "session"}],
                }
            },
            {},
            True,
            "grant is issued per request",
        ),
        (
            {
                "credential_placement": {
                    "owner_device": THIRD,
                    "holders": [{"device": PEER, "scope": "session"}],
                }
            },
            {},
            True,
            "not verified from here",
        ),
        ({}, {"rows": ["row"]}, False, "--model <provider>/<model-id>"),
        ({}, {"rows": []}, False, "sign in to openai on cloud-node-1"),
    ],
    ids=["own-login", "borrowed-here", "borrowed-third", "signed-in-here", "neither"],
)
def test_model_credential_verdicts(
    over: dict[str, Any], viewer_kwargs: dict[str, Any], ok: bool, needle: str
) -> None:
    viewer = _FakeViewer(**viewer_kwargs)
    row = readiness.model_credential_row(
        _member(), _facts(**over), viewer=viewer, peer_label="cloud-node-1"
    )
    assert row["ok"] is ok, row
    haystack = row["detail"] + " ".join(row["remedies"])
    assert needle in haystack, row


def _composed_model_credential_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    *,
    peer_holds: bool = False,
    framed: bool = False,
) -> dict[str, Any]:
    """Compose one model row from real network, placement and AuthStore state.

    ``framed`` publishes the current peer's ``credential_required`` fact; without
    it the facts are an older peer's, which must keep the legacy sentences.
    """
    from local_operator.network import identity, relay, store, types
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.providers.auth_store import AuthStore

    viewer_root = tmp_path / "viewer"
    peer_root = tmp_path / "peer"
    viewer_root.mkdir()
    peer_root.mkdir()
    ident = identity.mint(viewer_root, name="viewer")
    server = relay.RelayServer(
        root=viewer_root,
        identity=ident,
        settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1"),
    )
    peer_ident = identity.mint(peer_root, name="cloud-node-1")
    record = types.NetworkRecord(
        network_id=store.new_network_id(),
        name="readiness-test",
        created_by=ident.device_id,
        self_device_id=ident.device_id,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    relay.admit(
        record,
        device_id=ident.device_id,
        public_key=ident.public_key,
        name=ident.name,
        role="admin",
        added_by=ident.device_id,
        added_via="self",
        persist=False,
    )
    relay.admit(
        record,
        device_id=peer_ident.device_id,
        public_key=peer_ident.public_key,
        name=peer_ident.name,
        role="drive",
        added_by=ident.device_id,
        persist=False,
    )
    store.save(record, viewer_root)
    # Placement lookup enumerates the peer's network records before reading the
    # credential document, so replicate the membership record to its real root.
    store.save(record, peer_root)

    # The viewer owns the provider login in every cell. The peer's own store is
    # empty for the failure cells and populated for the healthy control.
    for root, holds in ((viewer_root, True), (peer_root, peer_holds)):
        auth = AuthStore(db_path=root / "auth.db", config_dir=root)
        try:
            if holds:
                auth.upsert_credential(provider, {"type": "api_key", "key": "test-only"})
        finally:
            auth.close()
    with placement_mod.mutate(
        record.network_id, peer_root, self_device=peer_ident.device_id
    ) as document:
        document.declare(
            provider,
            owner_device=ident.device_id,
            owner_device_name=ident.name,
            provider=provider,
            by=ident.device_id,
        )

    monkeypatch.setattr(
        readiness,
        "default_model_fact",
        lambda _root: {
            "hosting": provider,
            "model_name": "synthetic-model",
            "resolved": True,
            "reason": "",
            **({"credential_required": True} if framed else {}),
        },
    )
    facts = readiness.collect_peer_facts(peer_root, home=peer_root)
    link = SimpleNamespace(peer_build={}, capabilities={wire.PEER_READINESS_V1})
    monkeypatch.setattr(readiness, "_reachability_rows", lambda *_args, **_kwargs: ([], link))
    monkeypatch.setattr(readiness, "_ask_readiness", lambda *_args, **_kwargs: (facts, ""))

    payload = readiness.compose(server)
    return next(
        row
        for row in payload["checks"]
        if row.get("capability") == readiness.CAPABILITY_MODEL_CREDENTIAL
    )


@pytest.mark.parametrize("provider", ["radient", "radient-key", "synthetic-provider"])
def test_model_credential_failure_offers_model_choice_never_sharing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    row = _composed_model_credential_row(tmp_path, monkeypatch, provider)

    assert row["ok"] is False and row["code"] == readiness.CODE_NOT_SHARED
    assert row["detail"] == (
        f"{provider} is shared in this network, but cloud-node-1 is not among its "
        "holders: a borrow there would be refused"
    )
    assert row["remedies"] == [
        "create with --model <provider>/<model-id> naming a provider cloud-node-1 " "holds instead"
    ]
    assert row["source"] == readiness.SOURCE_PEER
    rendered = "\n".join(readiness.render_check_lines([row]))
    assert rendered.splitlines() == [
        f"FAIL readiness model_credential cloud-node-1: {provider} is shared in this "
        "network, but cloud-node-1 is not among its holders: a borrow there would be refused",
        "    - create with --model <provider>/<model-id> naming a provider cloud-node-1 "
        "holds instead",
    ]
    assert "credential share" not in rendered
    assert "share it with" not in rendered
    assert "as a holder" not in rendered
    assert "synthetic-provider/" not in rendered


def test_model_credential_healthy_peer_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _composed_model_credential_row(
        tmp_path, monkeypatch, "synthetic-provider", peer_holds=True
    )

    assert row["ok"] is True
    assert row["detail"] == "cloud-node-1 serves synthetic-provider from its own login"
    assert row["remedies"] == []
    assert readiness.render_check_lines([row]) == [
        "ok  readiness model_credential cloud-node-1: "
        "cloud-node-1 serves synthetic-provider from its own login"
    ]


# ---------------------------------------------------------------------------
# The DEFAULT model, framed as the create preflight will meet it
# ---------------------------------------------------------------------------


def test_an_unservable_default_names_the_default_and_the_create_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live node-2 shape: default radient, the peer not among radient's holders.

    The create preflight refuses ``model_credential_missing`` here; the row must
    say THAT (the default, and a create without --model refused), keep the
    holder fact, and remedy with a model choice -- never a share, never
    "declined" (no decline is persisted to read). Composed from real network,
    placement and AuthStore state; only the peer's default pair is pinned.
    """
    for cell in ("legacy", "framed"):
        (tmp_path / cell).mkdir()
    legacy = _composed_model_credential_row(tmp_path / "legacy", monkeypatch, "radient")
    row = _composed_model_credential_row(tmp_path / "framed", monkeypatch, "radient", framed=True)

    assert row["ok"] is False and row["code"] == readiness.CODE_NOT_SHARED
    assert row["detail"] == (
        "cloud-node-1's default model radient/synthetic-model cannot be served "
        f"({legacy['detail']}); a create there without --model is refused"
    )
    assert row["remedies"] == [
        "set cloud-node-1's default to a model it holds (`/model default` in its window), "
        "or create with --model <provider>/<model-id> naming a provider cloud-node-1 holds instead"
    ]
    rendered = "\n".join(readiness.render_check_lines([row]))
    for forbidden in ("credential share", "share it with", "as a holder", "declin"):
        assert forbidden not in rendered
    # An older peer (no ``credential_required``) keeps today's sentence exactly.
    assert legacy["detail"].startswith("radient is shared in this network")
    assert legacy["remedies"] == [
        "create with --model <provider>/<model-id> naming a provider cloud-node-1 holds instead"
    ]


def test_a_servable_default_is_unchanged_when_framed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _composed_model_credential_row(
        tmp_path, monkeypatch, "deepseek", peer_holds=True, framed=True
    )
    assert row["ok"] is True
    assert row["detail"] == "cloud-node-1 serves deepseek from its own login"


def _default_root(root: Path, hosting: str, model_name: str) -> Path:
    root.mkdir(parents=True)
    (root / "config.yml").write_text(
        f'version: "0.0.0"\nvalues:\n  hosting: {hosting}\n  model_name: {model_name}\n',
        encoding="utf-8",
    )
    return root


def test_a_keyless_default_is_ready_because_create_needs_no_credential(tmp_path: Path) -> None:
    """Ready used to FAIL a local-server default the create preflight accepts."""
    from local_operator.network import relay
    from local_operator.providers import registry

    keyless = next(
        d.id for d in registry.PROVIDER_REGISTRY if d.allows_missing_api_key and d.wire != "mock"
    )
    root = _default_root(tmp_path / "peer", keyless, "local-model")
    before = sorted(p.name for p in root.iterdir())
    facts = readiness.collect_peer_facts(root, home=root)
    assert sorted(p.name for p in root.iterdir()) == before  # a report writes nothing
    assert facts["default_model"]["credential_required"] is False
    row = readiness.model_credential_row(
        _member(), facts, viewer=_FakeViewer(rows=[]), peer_label="cloud-node-1"
    )
    assert row["ok"] is True
    assert (
        row["detail"] == f"cloud-node-1's default model {keyless}/local-model needs no credential"
    )
    # The prediction: the create preflight on the same root does not refuse.
    assert relay._model_credential_refusal(root, None, None) == ""


def test_an_unreadable_store_stays_unknown_for_a_framed_default(tmp_path: Path) -> None:
    """Create's fail-open on "cannot tell" is not proof; the row stays UNKNOWN."""
    root = _default_root(tmp_path / "peer", "radient", "auto")
    (root / "auth.db").write_bytes(b"not a database")
    facts = readiness.collect_peer_facts(root, home=root)
    assert facts["default_model"]["credential_required"] is True
    row = readiness.model_credential_row(
        _member(), facts, viewer=_FakeViewer(rows=[]), peer_label="cloud-node-1"
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_UNKNOWN
    assert "default model" not in row["detail"]


def test_a_share_that_has_not_been_pulled_is_not_denied() -> None:
    """The harness's own finding, pinned: a borrower LEARNS a share on a pull.

    ``pull_placement`` is paid on an explicit act (``lop network credentials``),
    never on the provider path, so between the owner's ``share`` and the
    borrower's pull the borrower's OWN answer carries no placement entry. A
    report that stopped at "not shared" would deny a share that is on THIS
    device's books and send the operator to run a command that already ran; the
    row names the missing STEP instead.
    """
    viewer = _FakeViewer(
        rows=["row"],
        placement={
            "owner_device": VIEWER,
            "holders": [{"device": PEER, "scope": "session"}],
        },
    )
    row = readiness.model_credential_row(
        _member(), _facts(), viewer=viewer, peer_label="cloud-node-1"
    )
    assert row["ok"] is False and row["code"] == readiness.CODE_NOT_SHARED
    assert "has not pulled the placement" in row["detail"]
    assert "pull the placement on cloud-node-1" in row["remedies"][0]


def test_model_credential_row_reads_the_observation_memory() -> None:
    placement = {
        "owner_device": THIRD,
        "owner_device_name": "third-box",
        "holders": [{"device": PEER, "scope": "session"}],
        "observation": {
            "status": "owner_offline",
            "reason": "no answer",
            "owner_device": THIRD,
            "observed_at": 1_700_000_000.0,
            "retry_after_ms": 15_000,
        },
    }
    row = readiness.model_credential_row(
        _member(),
        _facts(credential_placement=placement),
        viewer=_FakeViewer(),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_OBSERVED_FAILURE
    assert "is not reachable" in row["detail"]
    assert "last seen" in row["detail"]


def test_observation_failure_is_empty_for_the_positive_and_unknown_states() -> None:
    assert readiness._observation_failure({"status": "active"}) == ""
    assert readiness._observation_failure({}) == ""
    assert readiness._observation_failure({"status": "grant_invalid"}) != ""


# ---------------------------------------------------------------------------
# Reachability readings — the discriminator the operator asked for
# ---------------------------------------------------------------------------


def _row(  # noqa: PLR0913 — one builder for the reading matrix's rows
    outcome: str,
    *,
    detail: str = "ok",
    ok: bool = False,
    source: str | None = "203.0.113.7",
    interface: str | None = "utun4",
    winner: str = "",
    winner_verified: bool = False,
    link_address: str = "",
    link_unpinned: bool = False,
) -> dict[str, Any]:
    observed: dict[str, Any] = {
        "outcome": outcome,
        "source_address": source,
        "interface": interface,
        "elapsed_ms": 3000.2,
        "budget_s": 3.0,
        "attempted": True,
        "last_seen_at": 170,
    }
    # Mirrors the composer: the winner keys exist only when something won, and
    # ``winner_verified`` only ever rides with a winner (design round 1, D1).
    if winner:
        observed["winner"] = winner
        observed["winner_verified"] = winner_verified
    if link_address:
        observed["link_address"] = link_address
    if link_unpinned:
        # Mirrors the composer: a live link this report cannot pin to a declared
        # address (round 2, R2-1/Q-3). The key names the CONDITION, never a
        # direction (round 3, R3-2).
        observed["link_unpinned"] = True
    return {
        "check": "reachability",
        "device_id": PEER,
        "device_name": "cloud-node-1",
        "endpoint": "198.51.100.7:7777",
        "ok": ok,
        "detail": detail,
        "observed": observed,
    }


def test_reachability_reading_distinguishes_refused_from_silence() -> None:
    refused = readiness.reachability_reading(
        _row("refused", detail="connect_failed:ConnectionRefusedError")
    )
    assert "refused the connection" in refused
    assert "the host is up" in refused
    assert "nothing answered" not in refused

    silent = readiness.reachability_reading(_row("no_answer", detail="no_answer"))
    assert silent.startswith("nothing answered this address before the budget ran out")
    assert "(this device routes to it from 203.0.113.7 via utun4)" in silent

    silent_no_route_facts = readiness.reachability_reading(
        _row("no_answer", detail="no_answer", source=None, interface=None)
    )
    assert "this device routes" not in silent_no_route_facts

    verified_elsewhere = readiness.reachability_reading(
        _row(
            "no_answer_elsewhere",
            detail="no_answer",
            winner="10.0.0.9:4097",
            winner_verified=True,
        )
    )
    assert "the peer is up (it answered 10.0.0.9:4097)" in verified_elsewhere
    assert "this address did not answer" in verified_elsewhere

    # AN UNVERIFIED WINNER CLAIMS NOTHING (design round 1, D1): a bare accept
    # is not a peer answer, so the row says only what the row knows.
    unverified_elsewhere = readiness.reachability_reading(
        _row("no_answer_elsewhere", detail="no_answer", winner="192.0.2.9:4097")
    )
    assert unverified_elsewhere == "this address did not answer"

    link_elsewhere = readiness.reachability_reading(
        _row(
            "no_answer_elsewhere",
            detail="no_answer",
            winner="10.0.0.9:4097",
            winner_verified=True,
            link_address="10.0.0.9:4097",
        )
    )
    assert "the peer is up (its link runs at 10.0.0.9:4097)" in link_elsewhere

    no_route = readiness.reachability_reading(_row("no_route", detail="connect_failed:OSError"))
    assert "routing said the address is unreachable" in no_route

    connected = readiness.reachability_reading(_row("connected", ok=True))
    assert "answered" in connected

    bad = readiness.reachability_reading(_row("bad_endpoint", detail="bad_endpoint"))
    assert "cannot be dialled" in bad


def test_a_bare_accept_is_never_reported_as_the_peer() -> None:
    """Design round 1, D1: any listener satisfies a TCP connect.

    The unverified states render the observed fact — "something accepted a TCP
    connection at this address; it was not identified as the peer" — and the
    verified states keep their peer claims, so the counter-direction is pinned
    in the same cell.
    """
    unverified_winner = readiness.reachability_reading(
        _row("connected_unverified", winner="192.0.2.9:4097", link_address="10.0.0.9:4097")
    )
    assert "was not identified as the peer" in unverified_winner
    assert "the peer answered" not in unverified_winner
    assert "(the peer's link runs at 10.0.0.9:4097)" in unverified_winner

    elsewhere = readiness.reachability_reading(
        _row("connected_elsewhere", winner="10.0.0.9:4097", winner_verified=True)
    )
    assert "was not identified as the peer" in elsewhere
    assert "(the peer answered on 10.0.0.9:4097)" in elsewhere

    elsewhere_unverified = readiness.reachability_reading(
        _row("connected_elsewhere", winner="192.0.2.9:4097")
    )
    assert "was not identified as the peer" in elsewhere_unverified
    assert "the peer answered" not in elsewhere_unverified


def test_an_unpinned_link_reads_as_the_link_fact_not_an_address() -> None:
    """Round 2, R2-1/Q-3: a live link whose address cannot be pinned to a
    declared endpoint (an inbound source socket; round 3, R3-2 renamed the
    condition straight).

    The row presents the LINK fact (the peer is up) with no address named,
    and the accept is not turned into a peer-answer claim either — a false red
    on the peer's own reachable address is the defect this pins shut.
    """
    reading = readiness.reachability_reading(
        _row("connected_unpinned", detail="accepted_unpinned_link", ok=True)
    )
    assert reading == (
        "the peer is up (its link is live); something accepted a TCP connection at this address"
    )
    assert "the peer answered" not in reading
    # THE VERB IS ``something``, LIKE ``connected_unverified`` (design round 1,
    # D5): "this address accepted" read as a self-contradiction beside a claim
    # that the address cannot be attributed, and the why now rides the row's
    # ``detail`` (asserted where the real composer builds it), keeping the
    # reading in the family's register.
    assert "something accepted" in reading

    # The same state on an address that did NOT answer names no address either.
    silent = readiness.reachability_reading(
        _row("no_answer_elsewhere", detail="no_answer", link_unpinned=True)
    )
    assert silent == "the peer is up (its link is live); this address did not answer"


def test_a_report_budget_tail_reads_in_this_verbs_clock_not_the_doctors() -> None:
    """Round 2, R2-2: the clock that expired is THIS report's.

    Doctor's gloss for the same state names the doctor's own budget ("the
    doctor ran out of time before the handshake"), which would send the reader
    to the wrong command; the ready register composes its own sentence from
    its own clock, while REFUSAL tails keep reading in doctor's refusal words.
    """
    from local_operator.network import relay as relay_mod

    detail = relay_mod.handshake_not_attempted_reason("203.0.113.7:4097", budget="report")
    reading = readiness.reachability_reading(_row("handshake_failed", detail=detail))
    assert reading == "the address answered, but the report ran out of time before the handshake"
    assert "doctor" not in reading

    refusal = readiness.reachability_reading(
        _row("handshake_failed", detail="handshake_refused:TimeoutError")
    )
    assert "the link was refused" in refusal

    link_row = readiness.reachability_reading(_row("connected_link", ok=True))
    assert link_row == "the peer's link runs at this address"

    verified = readiness.reachability_reading(_row("connected", ok=True))
    assert verified == "the peer answered at this address"

    no_endpoint = readiness.reachability_reading(_row("no_endpoint", detail="no_endpoint"))
    assert no_endpoint == "no address published for it — nothing was dialled"


def test_a_refused_handshake_reads_in_words_not_a_wire_code() -> None:
    """Round 1 reconciliation: doctor's own refusal words, never a bare code.

    ``epoch_stale`` is a ``handshake.REASON_*`` identifier — a refusal from a
    peer that ANSWERED — and a bare wire token on a human line is what doctor's
    renderer exists to avoid.
    """
    row = readiness.reachability_reading(_row("handshake_failed", detail="epoch_stale"))
    assert "no link came up" in row
    assert "epoch_stale" not in row


def test_remedies_do_not_point_at_unverified_addresses() -> None:
    """Design round 1, D1: the "point it at the working address" advice is a
    PEER claim, so it rides only on an identified answer."""
    unverified = readiness._reachability_remedies(
        "refused",
        peer_label="cloud-node-1",
        observed={"winner": "192.0.2.9:4097"},
    )
    assert unverified == ["start cloud-node-1's relay, then re-check"]

    verified = readiness._reachability_remedies(
        "refused",
        peer_label="cloud-node-1",
        observed={"winner": "10.0.0.9:4097", "winner_verified": True},
    )
    assert "point cloud-node-1 at the working address: it answered on 10.0.0.9:4097" in verified[0]

    link_only = readiness._reachability_remedies(
        "no_answer_elsewhere",
        peer_label="cloud-node-1",
        observed={
            "winner": "10.0.0.9:4097",
            "winner_verified": True,
            "link_address": "10.0.0.9:4097",
        },
    )
    assert "point the peer at the working address: it answered on 10.0.0.9:4097" in link_only[0]

    nothing = readiness._reachability_remedies(
        "no_answer_elsewhere",
        peer_label="cloud-node-1",
        observed={"winner": "192.0.2.9:4097"},
    )
    assert "re-check once cloud-node-1 answers at this address" in nothing[0]


def test_an_unpinned_link_pivots_the_address_remedies_off_the_ephemeral() -> None:
    """Round 2, R2-1/Q-3: the peer is up (its link is live) but the link names
    no address this report may cite — so no remedy cites one, and "start the
    relay" is not advice for a peer that is demonstrably running."""
    for outcome in ("refused", "no_answer_elsewhere"):
        remedies = readiness._reachability_remedies(
            outcome, peer_label="cloud-node-1", observed={"link_unpinned": True}
        )
        joined = " ".join(remedies)
        assert "its link is live" in joined, outcome
        assert "start" not in joined, outcome
        assert "127." not in joined and "10." not in joined, outcome


def test_a_report_budget_remedy_says_re_run_not_the_peers_handshake() -> None:
    """Round 3, D6: when the tail says the report's OWN budget ran out, the
    remedy must not send anyone to the peer's relay — the address answered."""
    from local_operator.network import relay as relay_mod

    re_run = readiness._reachability_remedies(
        "handshake_failed",
        peer_label="cloud-node-1",
        observed={"dial_stage": relay_mod.HANDSHAKE_NOT_ATTEMPTED},
    )
    assert "re-run this report" in re_run[0]
    assert "relay answers a handshake" not in re_run[0]

    refusal = readiness._reachability_remedies(
        "handshake_failed", peer_label="cloud-node-1", observed={"dial_stage": "unreachable"}
    )
    assert "re-check once cloud-node-1's relay answers a handshake again" in refusal[0]


def test_reachability_remedies_name_the_discriminating_checks() -> None:
    row = _row("no_answer", detail="no_answer")
    remedies = readiness._reachability_remedies(
        "no_answer", peer_label="cloud-node-1", observed=row["observed"]
    )
    joined = " ".join(remedies)
    assert "on cloud-node-1 check it is up" in joined
    assert "203.0.113.7" in joined


# ---------------------------------------------------------------------------
# The informational flip (drill finding, 2026-10-03)
# ---------------------------------------------------------------------------


def _reach_row(
    endpoint: str,
    outcome: str,
    *,
    ok: bool,
    detail: str = "ok",
    winner: str = "",
    winner_verified: bool = False,
) -> dict[str, Any]:
    """A full reachability row shaped as ``_reachability_rows`` builds it."""
    observed: dict[str, Any] = {"outcome": outcome, "attempted": True}
    if winner:
        observed["winner"] = winner
        observed["winner_verified"] = winner_verified
    return {
        "check": "reachability",
        "device_id": PEER,
        "device_name": "cloud-node-1",
        "endpoint": endpoint,
        "ok": ok,
        "detail": detail,
        "observed": observed,
        "remedies": ["a remedy that must not read as an action item under an ok row"],
    }


def test_a_remote_unusable_address_is_informational_when_the_peer_answers_elsewhere() -> None:
    """The drill's exact shape: the VPC-private address refused, the public one
    connected — and the report must not read unhealthy because of the address
    no remote device can use (``172.31.22.23`` vs ``99.79.190.164``)."""
    rows = [
        _reach_row(
            "172.31.22.23:4097",
            "refused",
            ok=False,
            detail="connect_failed:ConnectionRefusedError",
        ),
        _reach_row(
            "99.79.190.164:4097",
            "connected",
            ok=True,
            winner="99.79.190.164:4097",
            winner_verified=True,
        ),
    ]
    readiness.mark_informational(rows)
    dead, live = rows
    assert dead["ok"] is True
    assert dead["observed"]["informational"] is True
    assert dead["observed"]["usable_elsewhere"] == ["99.79.190.164:4097"]
    # The row keeps its observed facts, and the action bullet is gone.
    assert dead["observed"]["outcome"] == "refused"
    assert dead["remedies"] == []
    assert live["ok"] is True and live["observed"].get("informational") is None
    reading = readiness.reachability_reading(dead)
    # The raw failure clause is REPLACED, never parroted (design round 1, D1):
    # "nothing is listening on that port" would name a wrong action for the one
    # row this flip exists for — and the reading IS the shared clause (D3), so
    # the doctor renderers cannot drift from it.
    assert reading == readiness.informational_clause(dead)
    assert "nothing is listening on that port" not in reading
    assert "not remote-usable from this device" in reading
    assert "the peer is reachable at 99.79.190.164:4097" in reading
    assert "the machine's own private address" in reading
    # The note names the KIND; the clause carries the scope (D8).
    assert "remote devices cannot use it" not in reading


def test_without_a_usable_address_the_report_keeps_its_failures() -> None:
    """THE HONEST NEGATIVE: with no address answering anywhere, nothing flips —
    a member nothing answers for must never read healthy because its addresses
    "look" private."""
    rows = [
        _reach_row("172.31.22.23:4097", "refused", ok=False, detail="connect_failed"),
        _reach_row("99.79.190.164:4097", "no_answer", ok=False, detail="no_answer"),
    ]
    readiness.mark_informational(rows)
    assert [row["ok"] for row in rows] == [False, False]
    assert all(row["observed"].get("informational") is None for row in rows)
    assert all(row["remedies"] for row in rows)


def test_an_unidentified_accept_never_vouches_for_the_member() -> None:
    """``connected_unverified`` (a stranger answered the port) is not a usable
    address: it must neither flip other rows nor ride someone else's accept."""
    rows = [
        _reach_row(
            "203.0.113.9:4097", "connected_unverified", ok=False, detail="accepted_unverified"
        ),
        _reach_row("99.79.190.164:4097", "connected", ok=True, winner="99.79.190.164:4097"),
    ]
    readiness.mark_informational(rows)
    stranger, live = rows
    assert stranger["ok"] is False
    assert stranger["observed"].get("informational") is None
    assert live["ok"] is True

    # And the reverse shape: an unidentified accept ALONE vouches for nothing.
    only_stranger = [_reach_row("203.0.113.9:4097", "connected_unverified", ok=False)]
    readiness.mark_informational(only_stranger)
    assert only_stranger[0]["ok"] is False


def test_a_public_dead_address_reads_informational_without_the_private_note() -> None:
    rows = [
        _reach_row("198.51.100.7:7777", "no_route", ok=False, detail="connect_failed:OSError"),
        _reach_row("99.79.190.164:4097", "connected_link", ok=True, winner="99.79.190.164:4097"),
    ]
    readiness.mark_informational(rows)
    reading = readiness.reachability_reading(rows[0])
    assert "not remote-usable from this device" in reading
    assert "the peer is reachable at 99.79.190.164:4097" in reading
    assert "private address" not in reading


def test_the_renderer_reads_an_informational_row_as_ok_and_keeps_failures_failing() -> None:
    flipped = _reach_row("172.31.22.23:4097", "refused", ok=False, detail="connect_failed")
    connected = _reach_row("99.79.190.164:4097", "connected", ok=True)
    readiness.mark_informational([flipped, connected])
    still_failing = {
        "check": "readiness",
        "capability": "mcp_login",
        "device_name": "cloud-node-1",
        "ok": False,
        "detail": "no login for https://slack.example",
        "remedies": [],
    }
    lines = readiness.render_check_lines([flipped, connected, still_failing])
    assert lines[0].startswith("ok  reachability cloud-node-1 172.31.22.23:4097:")
    assert "not remote-usable from this device" in lines[0]
    assert lines[-1].startswith("FAIL readiness mcp_login cloud-node-1:")


def _doctor_row(
    endpoint: str, *, check: str = "reachability", ok: bool, detail: str = "ok"
) -> dict[str, Any]:
    """A doctor-dialect row as ``RelayServer._probe_member`` builds it."""
    return {"check": check, "device_id": PEER, "endpoint": endpoint, "ok": ok, "detail": detail}


def test_doctor_marks_a_dead_address_informational_when_the_handshake_verified_elsewhere() -> None:
    """Same semantics, doctor's row shape (drill finding, 2026-10-03): the dead
    row is a fact about the address once the handshake row proves the member."""
    rows = [
        _doctor_row("172.31.22.23:4097", ok=False, detail="connect_failed:ConnectionRefusedError"),
        _doctor_row("99.79.190.164:4097", check="handshake", ok=True),
    ]
    readiness.mark_informational(rows)
    dead = rows[0]
    assert dead["ok"] is True
    assert dead["observed"]["informational"] is True
    assert dead["observed"]["usable_elsewhere"] == ["99.79.190.164:4097"]
    assert readiness.informational_clause(dead) == (
        "not remote-usable from this device (the machine's own private address); "
        "the peer is reachable at 99.79.190.164:4097"
    )
    # Every other row gets no clause; the handshake row keeps its own shape.
    assert readiness.informational_clause(rows[1]) == ""


def test_doctor_keeps_failing_when_nothing_verified() -> None:
    """THE HONEST NEGATIVE: no verified address anywhere ⇒ nothing flips, and a
    handshake that did NOT pass verifies nothing."""
    rows = [
        _doctor_row("172.31.22.23:4097", ok=False, detail="connect_failed:ConnectionRefusedError"),
        _doctor_row("99.79.190.164:4097", check="handshake", ok=False, detail="no_answer"),
    ]
    readiness.mark_informational(rows)
    assert [row["ok"] for row in rows] == [False, False]
    assert "observed" not in rows[0]


def test_doctor_keeps_not_attempted_failing_and_repair_rows_untouched() -> None:
    rows = [
        _doctor_row("172.31.22.23:4097", ok=False, detail="not_attempted"),
        _doctor_row("198.51.100.7:7777", ok=False, detail="bad_endpoint"),
        _doctor_row("99.79.190.164:4097", check="handshake", ok=True),
        {
            "check": "credential_repair",
            "device_id": PEER,
            "ok": False,
            "detail": "the owner's minerva-qa login died; the owner must sign in again",
        },
    ]
    readiness.mark_informational(rows)
    assert rows[0]["ok"] is False  # unproven is not a fact about the address
    assert rows[1]["ok"] is True  # bad_endpoint IS one: it cannot be dialled
    assert rows[2]["ok"] is True  # the verification row itself, untouched
    assert rows[3]["ok"] is False  # a different check; the flip never touches it


# ---------------------------------------------------------------------------
# Out-of-scope candidates (drill finding, 2026-10-04): excluded from the
# decision, visible in the reading
# ---------------------------------------------------------------------------


def test_a_private_address_off_this_devices_networks_is_out_of_scope_not_a_failure() -> None:
    """F9: the Mac's ``172.20.x`` LAN addresses, dialled from a node holding no
    address on that network, are questions that cannot be asked from there.

    The row must not read as a failure (nothing failed) and must not read as
    verified either: it is still REPORTED, named out of scope, keeps every
    observed fact, and stops participating in the verdict.
    """
    rows = [
        _reach_row("172.20.0.246:4097", "no_answer", ok=False, detail="no_answer"),
        _reach_row(
            "172.20.13.239:4097",
            "no_answer_elsewhere",
            ok=False,
            detail="no_answer",
            winner="127.0.0.1:4098",
        ),
        # Same /16 as this device: a real failure, not a scope exclusion.
        _reach_row("10.9.1.5:4097", "no_answer", ok=False, detail="no_answer"),
        # Public and unroutable: also a real failure.
        _reach_row("203.0.113.7:4097", "no_answer", ok=False, detail="no_answer"),
    ]
    readiness.mark_out_of_scope(rows, ["10.9.0.5"])
    assert [row["ok"] for row in rows] == [True, True, False, False]
    for row in rows[:2]:
        assert row["observed"]["out_of_scope"] is True
        assert row["remedies"] == []
        reading = readiness.reachability_reading(row)
        assert reading == readiness.out_of_scope_clause(row)
        assert reading.startswith("out of scope: ")
        assert "nothing answered" not in reading
        assert "the peer cannot be asked at it from here" in reading
    # The observed facts the composer wrote stay on the row.
    assert rows[0]["observed"]["outcome"] == "no_answer"


def test_an_answer_refutes_the_scope_exclusion() -> None:
    """Only rows that got NO answer are scope candidates: a refusal or a started
    handshake is an answer, and an answer refutes "cannot route to it"; a
    connected row is a positive and is never touched."""
    rows = [
        _reach_row(
            "172.20.0.246:4097",
            "refused",
            ok=False,
            detail="connect_failed:ConnectionRefusedError",
        ),
        _reach_row("172.20.0.247:4097", "handshake_failed", ok=False, detail="handshake_failed:x"),
        _reach_row("172.20.0.248:4097", "connected_unpinned", ok=True),
    ]
    readiness.mark_out_of_scope(rows, ["10.9.0.5"])
    assert [row["ok"] for row in rows] == [False, False, True]
    assert all(row["observed"].get("out_of_scope") is None for row in rows)


def test_the_scope_rule_is_a_class_and_position_property() -> None:
    """Never a carve-out for the drill's pair (F9): the SAME candidate flips
    with the reading device's own addresses, and no non-RFC1918 class is ever
    scoped."""
    candidate = "172.20.0.246:4097"
    for own, scoped in (
        ([], True),  # no addresses at all: off every network
        (["10.9.0.5"], True),  # a different private network
        (["172.20.0.5"], False),  # same /16: askable; the honest negative stands
        (["172.20.99.99", "10.0.0.1"], False),
    ):
        rows = [_reach_row(candidate, "no_answer", ok=False, detail="no_answer")]
        readiness.mark_out_of_scope(rows, own)
        assert (rows[0]["ok"] is True) is scoped, own
    for endpoint in ("127.0.0.1:4098", "203.0.113.7:4097", "169.254.1.1:4097", "100.64.0.1:4097"):
        rows = [_reach_row(endpoint, "no_answer", ok=False, detail="no_answer")]
        readiness.mark_out_of_scope(rows, [])
        assert rows[0]["ok"] is False, endpoint


def test_the_renderer_reads_an_out_of_scope_row_as_not_a_failure() -> None:
    scoped = _reach_row("172.20.0.246:4097", "no_answer", ok=False, detail="no_answer")
    readiness.mark_out_of_scope([scoped], ["10.9.0.5"])
    failing = _reach_row("10.9.1.5:4097", "no_answer", ok=False, detail="no_answer")
    lines = readiness.render_check_lines([scoped, failing])
    assert lines[0].startswith("n/a  reachability cloud-node-1 172.20.0.246:4097:")
    assert "out of scope" in lines[0]
    assert lines[1].startswith("FAIL reachability cloud-node-1 10.9.1.5:4097:")


def test_a_failed_non_gating_row_reads_warn_named_and_not_fatal() -> None:
    """Design round 1, D1: the fourth state beside ok/FAIL/n-a.

    ``ready`` is the surface the operator is told to read; the same state the
    verify receipt calls "not required for onboarding" must not read as a bare
    FAIL there — it reads ``warn`` with the shared clause, while a still-gating
    equipment failure keeps its honest FAIL.
    """
    mcp: dict[str, Any] = {
        "check": "readiness",
        "capability": "mcp_credential",
        "class": "equipment",
        "device_name": "slack",
        "ok": False,
        "detail": "this device has no MCP login for https://mcp.slack.com/mcp; sign in here first",
    }
    gating: dict[str, Any] = {
        "check": "readiness",
        "capability": "operator_authority",
        "class": "equipment",
        "device_name": "cloud-node-1",
        "ok": False,
        "detail": "no operator authority is installed on cloud-node-1",
    }
    lines = readiness.render_check_lines([mcp, gating])
    assert lines[0].startswith("warn readiness mcp_credential slack: this device has no MCP login")
    assert lines[0].endswith("— not required for onboarding")
    assert lines[1].startswith("FAIL readiness operator_authority cloud-node-1:")
    # ONE spelling: the clause the renderer appends is the note's own.
    assert readiness.non_gating_clause(mcp) == readiness.NON_GATING_NOTE
    assert readiness.non_gating_clause(gating) == ""
    assert readiness.non_gating_clause({**mcp, "ok": True}) == ""


def test_the_row_state_register_is_one_cell_for_scanners_and_readers() -> None:
    """F8 residual: the row carries its own state, on every surface.

    ``ready --json`` is the drill's acceptance surface and a reader there scans
    ROWS, not the aggregate — so the non-gating classification must be visible
    ON the row: one cell, the same register the human column prints, so a
    row-scanner can tell ``warn`` from ``FAIL`` without re-reading the fold.
    The counter-probe: the classification forced away reddens the same cell.
    """
    ok_row = {
        "check": "readiness",
        "capability": "git_identity",
        "class": "equipment",
        "ok": True,
    }
    scoped = _reach_row("172.20.0.246:4097", "no_answer", ok=False, detail="no_answer")
    readiness.mark_out_of_scope([scoped], ["10.9.0.5"])
    mcp = {
        "check": "readiness",
        "capability": "mcp_credential",
        "class": "equipment",
        "device_name": "slack",
        "ok": False,
        "detail": "this device has no MCP login for https://mcp.slack.com/mcp; sign in here first",
    }
    gating = {
        "check": "readiness",
        "capability": "operator_authority",
        "class": "equipment",
        "device_name": "cloud-node-1",
        "ok": False,
        "detail": "no operator authority is installed on cloud-node-1",
    }
    admission = {
        "check": "reachability",
        "class": "admission",
        "ok": False,
        "detail": "no_answer",
    }
    for row, state in (
        (ok_row, readiness.ROW_STATE_OK),
        (scoped, readiness.ROW_STATE_NOT_APPLICABLE),
        (mcp, readiness.ROW_STATE_WARN),
        (gating, readiness.ROW_STATE_FAIL),
        (admission, readiness.ROW_STATE_FAIL),
    ):
        assert readiness.row_state(row) == state
        # ONE register: the human column and the machine cell are the same
        # token (the renderer pads ``ok``/``n/a`` for its column, nothing more).
        column = readiness.render_check_lines([row])[0].split(" ", 1)[0]
        assert column == state

    # COUNTER-PROBE: force the row back to failure-shaped — with the non-gating
    # classification gone, the SAME facts must redden.
    forced = {**mcp, "class": ""}
    assert readiness.row_state(forced) == readiness.ROW_STATE_FAIL
    assert readiness.render_check_lines([forced])[0].startswith("FAIL readiness mcp_credential")
    # The reading never rewrites the facts it reads.
    assert mcp["ok"] is False and "state" not in mcp


def test_the_scope_rule_reads_the_doctors_dialect_too() -> None:
    """Design round 1, D3: ONE semantics, TWO producers.

    ``doctor``'s endpoint rows carry the probe's own ``detail`` codes instead of
    ``observed.outcome``; the scope flip reads them through the producer's
    constants so the same address cannot read ``n/a`` on ``ready`` and a raw
    FAIL on ``doctor``. An answer still refutes: a refused connect is not
    scoped, and neither is a handshake row.
    """
    scoped = [
        {"check": "reachability", "endpoint": "172.20.0.246:4097", "ok": False, "detail": code}
        for code in ("no_answer", "bad_endpoint", "not_attempted", "connect_failed:TimeoutError:x")
    ]
    answers = [
        {
            "check": "reachability",
            "endpoint": "172.20.0.246:4097",
            "ok": False,
            "detail": "connect_failed:ConnectionRefusedError",
        },
        {
            "check": "handshake",
            "endpoint": "172.20.0.246:4097",
            "ok": False,
            "detail": "handshake_failed:x",
        },
    ]
    readiness.mark_out_of_scope(scoped + answers, ["10.9.0.5"])
    assert all(row["ok"] is True and row["observed"]["out_of_scope"] is True for row in scoped)
    for row in answers:
        assert row["ok"] is False, row
        assert "observed" not in row  # the default arrives on the flip, never before (N1)


def test_onboarding_failures_holds_admission_plus_still_gating_equipment() -> None:
    """F8: the onboarding fold is admission plus equipment still marked gating;
    the MCP pair is reported but non-fatal."""
    checks = [
        {"check": "reachability", "class": "admission", "ok": False},
        {
            "check": "readiness",
            "capability": "operator_authority",
            "class": "equipment",
            "ok": False,
        },
        {
            "check": "readiness",
            "capability": "mcp_credential",
            "class": "equipment",
            "ok": False,
            "observed": {"server": "slack"},
        },
        {"check": "readiness", "capability": "mcp_servers", "class": "equipment", "ok": False},
        {"check": "readiness", "capability": "git_identity", "class": "equipment", "ok": True},
        {"check": "identity", "class": "admission", "ok": True},
    ]
    failing = readiness.onboarding_failures(checks)
    assert [row.get("capability") or row["check"] for row in failing] == [
        "reachability",
        "operator_authority",
    ]


def test_equipment_note_names_failed_mcp_rows_and_nothing_else() -> None:
    checks = [
        {
            "check": "readiness",
            "capability": "mcp_credential",
            "class": "equipment",
            "ok": False,
            "observed": {"server": "slack"},
        },
        {
            "check": "readiness",
            "capability": "mcp_credential",
            "class": "equipment",
            "ok": False,
            "observed": {"server": "notion"},
        },
        {
            "check": "readiness",
            "capability": "operator_authority",
            "class": "equipment",
            "ok": False,
        },
        {
            "check": "readiness",
            "capability": "mcp_credential",
            "class": "equipment",
            "ok": True,
            "observed": {"server": "linear"},
        },
    ]
    assert readiness.equipment_note(checks) == (
        "mcp logins: slack, notion — not required for onboarding"
    )
    assert (
        readiness.equipment_note(
            [
                {
                    "check": "readiness",
                    "capability": "mcp_servers",
                    "class": "equipment",
                    "ok": False,
                    "code": readiness.CODE_NO_MCP_SERVERS,
                }
            ]
        )
        == "mcp servers: none declared — not required for onboarding"
    )
    # AN UNREAD PARTNER IS NOT A CLAIM ABOUT IT (design round 1, D4): only the
    # row that actually read the peer's own declaration may say "none declared";
    # a check the peer's answer did not carry is "unknown".
    assert (
        readiness.equipment_note(
            [{"check": "readiness", "capability": "mcp_servers", "class": "equipment", "ok": False}]
        )
        == "mcp servers: unknown — not required for onboarding"
    )
    assert (
        readiness.equipment_note(
            [
                {
                    "check": "readiness",
                    "capability": "mcp_credential",
                    "class": "equipment",
                    "ok": True,
                }
            ]
        )
        == ""
    )


# ---------------------------------------------------------------------------
# Degradation rows and sanitisation
# ---------------------------------------------------------------------------


def test_peer_restart_row_is_unknown_offline_and_uses_only_receiver_evidence() -> None:
    """Viewer-local grants cannot create either a false pass or a false denial."""
    own = SimpleNamespace(device_id=VIEWER, active=True, capabilities=["list"])
    record = SimpleNamespace(
        network_id="n_restart_grant",
        self_device_id=VIEWER,
        self_member=lambda: own,
    )
    row = readiness.peer_restart_row(_member(), {}, record=record, peer_label="cloud-node-1")
    assert row["ok"] is False, row
    assert row["code"] == readiness.CODE_UNKNOWN, row
    assert "cannot confirm" in row["detail"], row
    assert row["source"] == readiness.SOURCE_UNKNOWN, row
    assert row["remedies"] == [
        f"if restart is refused, on cloud-node-1, run "
        f"`lop network member grant n_restart_grant {VIEWER} update`"
    ]
    assert readiness.row_state(row) == "warn", row
    rendered = "\n".join(readiness.render_check_lines([row]))
    assert "peer_restart" in rendered, rendered
    assert row["remedies"][0] in rendered, rendered

    no_record = readiness.peer_restart_row(_member(), {}, record=None, peer_label="cloud-node-1")
    assert no_record["code"] == readiness.CODE_UNKNOWN, no_record
    assert no_record["source"] == readiness.SOURCE_UNKNOWN, no_record
    assert "<network> <this-device-id> update" in no_record["remedies"][0]

    def receiver_fact(granted: bool) -> dict[str, Any]:
        return {
            "restart_authority": {
                "network_id": record.network_id,
                "device_id": VIEWER,
                "update_granted": granted,
            }
        }

    # Counterexample 1: the viewer's local self row says update, but the
    # receiver explicitly denies it. The receiver must win.
    own.capabilities.append("update")
    denied = readiness.peer_restart_row(
        _member(), receiver_fact(False), record=record, peer_label="cloud-node-1"
    )
    assert denied["ok"] is False and denied["code"] == "update_grant_missing", denied
    assert denied["source"] == readiness.SOURCE_PEER, denied
    assert denied["remedies"] == [
        f"on cloud-node-1, run `lop network member grant n_restart_grant {VIEWER} update`"
    ]

    # Counterexample 2: the viewer lacks its own update row, while the receiver
    # explicitly grants it. Again only the receiver's evidence matters.
    own.capabilities.clear()
    allowed = readiness.peer_restart_row(
        _member(), receiver_fact(True), record=record, peer_label="cloud-node-1"
    )
    assert allowed["ok"] is True, allowed
    assert allowed["source"] == readiness.SOURCE_PEER, allowed
    assert allowed["remedies"] == [], allowed


def test_net_readiness_tracks_the_same_receiver_grant_as_the_authorizer(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real receiver-side grant mutation flips readiness and net_restart together."""
    from local_operator.network import authorizer as authorizer_mod
    from local_operator.network import identity, relay, store, types

    receiver_root = root / "receiver"
    viewer_root = root / "viewer"
    receiver_root.mkdir()
    viewer_root.mkdir()
    receiver = identity.mint(receiver_root, name="receiver")
    viewer = identity.mint(viewer_root, name="viewer")
    server = relay.RelayServer(
        root=receiver_root,
        identity=receiver,
        settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1"),
    )
    record = types.NetworkRecord(
        network_id="n_receiver_grant",
        name="receiver-grants",
        created_by=receiver.device_id,
        self_device_id=receiver.device_id,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
    )
    relay.admit(
        record,
        device_id=receiver.device_id,
        public_key=receiver.public_key,
        name=receiver.name,
        role="admin",
        added_by=receiver.device_id,
        added_via="self",
        persist=False,
    )
    relay.admit(
        record,
        device_id=viewer.device_id,
        public_key=viewer.public_key,
        name=viewer.name,
        role="read",
        added_by=receiver.device_id,
        added_via="invite",
        persist=False,
    )
    store.save(record, receiver_root)
    monkeypatch.setattr(readiness, "collect_peer_facts", lambda *a, **k: {})
    handler = readiness.make_handler(server)
    link = SimpleNamespace(network_id=record.network_id, device_id=viewer.device_id)
    viewer_record = SimpleNamespace(
        network_id=record.network_id,
        self_device_id=viewer.device_id,
    )

    def current_row() -> dict[str, Any]:
        facts = handler(link, {})
        return readiness.peer_restart_row(
            _member(receiver.device_id, receiver.name),
            facts,
            record=viewer_record,
            peer_label=receiver.name,
        )

    def authorizer_allows() -> bool:
        current = store.load(record.network_id, receiver_root)
        member = current.member(viewer.device_id)
        assert member is not None
        context = types.LinkContext(
            link_id="receiver-grant-test",
            device_id=viewer.device_id,
            instance_id="i_receiver_grant_test",
            network_id=current.network_id,
            epoch=current.epoch,
            capabilities=frozenset(member.capabilities),
            phase="member",
        )
        try:
            server.authorizer.check(context, {"op": "net_restart"})
        except authorizer_mod.Refusal:
            return False
        return True

    assert current_row()["code"] == "update_grant_missing"
    assert authorizer_allows() is False

    with store.mutate(record.network_id, receiver_root) as current:
        relay.set_member_capabilities(current, device_id=viewer.device_id, grant=("update",))
        store.save(current, receiver_root)

    granted_row = current_row()
    assert granted_row["ok"] is True, granted_row
    assert authorizer_allows() is True


def test_not_asked_and_too_old_rows_cover_the_checklist() -> None:
    member = _member()
    not_asked = readiness.not_asked_rows(member, detail="not asked: the peer did not answer")
    assert [row["capability"] for row in not_asked] == list(readiness.PEER_SIDE_CHECKS)
    assert all(row["ok"] is False and row["code"] == readiness.CODE_NOT_ASKED for row in not_asked)

    too_old = readiness._peer_too_old_rows(member)
    assert [row["capability"] for row in too_old] == list(readiness.PEER_SIDE_CHECKS)
    assert all(row["code"] == readiness.CODE_PEER_TOO_OLD for row in too_old)
    assert all(
        any("ask Local Operator to update it" in remedy for remedy in row["remedies"])
        for row in too_old
    )


def test_safe_text_drops_credential_shaped_text() -> None:
    assert readiness._safe_text("mcp.linear.app") == "mcp.linear.app"
    # The canonical AWS documentation example, assembled at RUNTIME: a single
    # literal of this shape is exactly what the session's own output scrubber
    # rewrites to a marker, so spelling it whole here would pin nothing. It is
    # a published value (AWS docs), and the table's `aws-access-key-id` shape.
    example = "".join(("AKIA", "IOSFODNN7EXAMPLE"))
    assert readiness._safe_text(example) == ""


def test_peer_facts_never_carry_a_scrubber_marker_or_a_shaped_value(tmp_path: Path) -> None:
    (tmp_path / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "ok": {"type": "http", "url": "https://mcp.example.test/mcp"},
                    "shaped": {"type": "http", "url": "https://user:t-1234567890abcd@e.test/mcp"},
                }
            }
        ),
        encoding="utf-8",
    )
    facts = readiness.collect_peer_facts(tmp_path)
    serialised = json.dumps(facts)
    assert "t-1234567890abcd" not in serialised
    # The agent tool scrubs by NAME substrings; the payload's field names avoid
    # them so nothing legitimate is dropped on the way to a model.
    for marker in ("token", "secret", "password"):
        assert marker not in serialised.lower(), marker
    assert facts["mcp"]["withheld"] == ["shaped"]


def test_peer_facts_carry_the_tooling_inventory_names_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tooling section rides ``collect_peer_facts`` — names and booleans only."""
    tool_bin = tmp_path / "bin"
    tool_bin.mkdir()
    _fake_tool(tool_bin / "node")
    home = _tooling_home(tmp_path)
    hosts = home / ".config" / "gh" / "hosts.yml"
    hosts.parent.mkdir(parents=True)
    hosts.write_text("github.com:\n    user: octocat\n", encoding="utf-8")
    monkeypatch.setenv("PATH", str(tool_bin))
    root = tmp_path / "root"
    root.mkdir()

    facts = readiness.collect_peer_facts(root, home=home)

    assert set(facts["tooling"]["tools"]) == set(readiness.TOOLING_TOOLS)
    assert facts["tooling"]["tools"]["node"]["state"] == "on_path"
    assert facts["tooling"]["gh_auth"]["has_entry"] is True
    # The username the hosts file holds is NOT carried — one boolean is the fact.
    assert "octocat" not in json.dumps(facts)


# ---------------------------------------------------------------------------
# The read-only discipline, applied to the verb
# ---------------------------------------------------------------------------


def test_compose_on_a_fresh_root_creates_nothing(tmp_path: Path) -> None:
    """``ready`` must never be the reason anything exists (test_reads_create_nothing).

    Driven against a REAL RelayServer (no control socket, no start): the
    composer reads and probes nothing here, but it must not even create the
    directories a ConfigManager or an AuthStore would.
    """
    from local_operator.network import identity, relay

    root = tmp_path / "root"
    root.mkdir(parents=True)
    ident = identity.mint(root, name="fresh-device")
    server = relay.RelayServer(
        identity=ident, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))

    payload = readiness.compose(server)

    after = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
    assert after == before, f"compose created files: {sorted(set(after) - set(before))}"
    assert payload["checks"] == []
    assert payload["identity_present"] is True
    assert payload["relay"].startswith("running, pid ")


def test_compose_names_the_running_build_where_one_can_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D5 (design round 1, F6): the answering path names its own build.

    The drill's own shape is a relay that ANSWERS while a build behind — and this
    row's plain ``running, pid N`` gave it a clean bill in ``doctor`` and
    ``ready``. The reading is the shipped one (``relay.generation_reading``) with
    the update probes, the version reader and the unit a restart would execute as
    the seams, so the clause cannot keep passing against a row that stopped
    carrying it.
    """
    import os

    from local_operator import update as update_mod
    from local_operator.network import identity, relay

    root = tmp_path / "root-build"
    root.mkdir(parents=True)
    ident = identity.mint(root, name="fresh-device")
    server = relay.RelayServer(
        identity=ident, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    old = "20260921T125352Z-0.61.12"
    new = "20260924T103058Z-509c7450dbf6"
    generations = tmp_path / "generations"
    monkeypatch.setattr(update_mod, "current_generation", lambda: generations / new)
    monkeypatch.setattr(update_mod, "generation_of_process", lambda _pid: generations / old)
    monkeypatch.setattr(relay, "_unit_image", lambda: update_mod.daemon_image_path())
    monkeypatch.setattr(
        update_mod,
        "generation_version",
        lambda gen: {old: "0.61.12", new: "0.67.4"}.get(gen.name, ""),
    )

    payload = readiness.compose(server)

    assert payload["relay"] == (
        f"running, pid {os.getpid()}, build 0.61.12 — behind install 0.67.4; " "restart the relay"
    ), payload["relay"]


def test_wire_capability_is_the_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    assert wire.PEER_READINESS_V1 in wire.LINK_CAPABILITIES


# ---------------------------------------------------------------------------
# (i) The serve daemon: is the process hosting remote sessions current and
# supervised? (2026-10-28, lop-remote-node-2: `lop serve` served 0.90.1 while
# the install was 0.90.18, inside an SSH login's session scope, and `ready`
# reported only the relay's build.)
# ---------------------------------------------------------------------------

_LOGIN_SCOPE = "/user.slice/user-1000.slice/session-2122.scope"
_SERVE_UNIT = "/user.slice/user-1000.slice/user@1000.service/app.slice/lop-serve.service"


def _serve_fact(
    *,
    version: str = "0.90.18",
    source_ref: str = "",
    cgroup: str | None = _SERVE_UNIT,
    platform: str = "linux",
    install: dict[str, str] | None = None,
    reloadable: bool = True,
) -> dict[str, Any]:
    return {
        "platform": platform,
        "install": install if install is not None else {"version": "0.90.18", "source_ref": ""},
        "daemons": [
            {
                "pid": 537864,
                "state": "live",
                "identity": "proven",
                "version": version,
                "source_ref": source_ref,
                "reloadable": reloadable,
                "cgroup": cgroup,
            }
        ],
    }


def test_serve_daemon_row_flags_a_stale_daemon_with_the_in_place_reload() -> None:
    row = readiness.serve_daemon_row(
        _member(), _facts(serve_daemons=_serve_fact(version="0.90.1")), peer_label="node-2"
    )
    assert row["ok"] is False
    assert row["capability"] == readiness.CAPABILITY_SERVE_DAEMON
    assert row["code"] == readiness.CODE_SERVE_STALE
    assert "runs 0.90.1" in row["detail"] and "0.90.18" in row["detail"]
    assert any("`lop services restart`" in remedy for remedy in row["remedies"])
    # Equipment that warns, never the reason onboarding fails.
    assert readiness.row_state(row) == readiness.ROW_STATE_WARN
    assert readiness.onboarding_failures([row]) == []


def test_serve_daemon_row_counts_a_same_version_rebuild_as_stale() -> None:
    """Both halves, like ``services._serves_current_build``: lop-update rebuilds
    keep the version and move only the ref."""
    row = readiness.serve_daemon_row(
        _member(),
        _facts(
            serve_daemons=_serve_fact(
                source_ref="aaaaaaa", install={"version": "0.90.18", "source_ref": "bbbbbbb"}
            )
        ),
        peer_label="node-2",
    )
    assert row["code"] == readiness.CODE_SERVE_STALE


def test_serve_daemon_row_flags_a_login_scope_as_unsupervised() -> None:
    row = readiness.serve_daemon_row(
        _member(), _facts(serve_daemons=_serve_fact(cgroup=_LOGIN_SCOPE)), peer_label="node-2"
    )
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNSUPERVISED
    assert "session-2122.scope" in row["detail"]
    assert "reboot" in row["detail"] and "every remote session it hosts" in row["detail"]
    assert any("service unit" in remedy for remedy in row["remedies"])
    assert readiness.row_state(row) == readiness.ROW_STATE_WARN


def test_serve_daemon_row_names_both_when_stale_and_unsupervised() -> None:
    """The node's actual state: the code leads with the fix that runs now."""
    row = readiness.serve_daemon_row(
        _member(),
        _facts(serve_daemons=_serve_fact(version="0.90.1", cgroup=_LOGIN_SCOPE)),
        peer_label="node-2",
    )
    assert row["code"] == readiness.CODE_SERVE_STALE
    assert "0.90.1" in row["detail"] and "session-2122.scope" in row["detail"]
    assert len(row["remedies"]) == 2


def test_serve_daemon_row_is_ok_under_a_unit_on_the_installed_build() -> None:
    row = readiness.serve_daemon_row(
        _member(), _facts(serve_daemons=_serve_fact()), peer_label="node-2"
    )
    assert row["ok"] is True, row
    assert "lop-serve.service" in row["detail"]
    assert "code" not in row


def test_serve_daemon_row_does_not_read_cgroups_off_linux() -> None:
    row = readiness.serve_daemon_row(
        _member(),
        _facts(serve_daemons=_serve_fact(cgroup=None, platform="darwin")),
        peer_label="mac",
    )
    assert row["ok"] is True, row


def test_serve_daemon_row_from_an_old_peer_is_unknown_never_ok() -> None:
    row = readiness.serve_daemon_row(_member(), _facts(), peer_label="node-2")
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNKNOWN
    assert row["source"] == readiness.SOURCE_UNKNOWN


def test_serve_daemon_row_without_an_install_to_compare_is_unknown() -> None:
    fact = _serve_fact()
    fact["install"] = None
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNKNOWN


def test_serve_supervision_reads_the_innermost_unit_or_scope() -> None:
    assert readiness.serve_supervision(_LOGIN_SCOPE) == ("login_session", "session-2122.scope")
    assert readiness.serve_supervision(_SERVE_UNIT) == ("unit", "lop-serve.service")
    # R1-m5: only a lop serve unit supervises; any other .service is named, never ok.
    assert readiness.serve_supervision("/system.slice/sshd.service") == (
        "other_unit",
        "sshd.service",
    )
    assert readiness.serve_supervision("/user.slice/run-r1.scope")[0] == "unknown"
    assert readiness.serve_supervision(None)[0] == "unknown"


def test_serve_daemons_fact_reads_records_and_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from local_operator.server import registry as serve_registry

    root = tmp_path / "root"
    root.mkdir()
    # A fresh root: the read must not bring run/serve into being.
    empty = readiness.serve_daemons_fact(root)
    assert empty["daemons"] == []
    assert list(root.iterdir()) == []

    record = serve_registry.ServeRecord(
        pid=os.getpid(),
        host="127.0.0.1",
        port=8977,
        instance_id="i",
        version="0.90.1",
        source_ref="",
        prefix="/p",
        install_kind="uv-tool",
        desktop=False,
        reloadable=True,
        birth_scheme=procstate.birth_scheme() or "",
        birth_token=procstate.self_birth_token() or "",
    )
    serve_registry.publish(record, root)
    monkeypatch.setattr(readiness, "_cgroup_of", lambda pid: _LOGIN_SCOPE)
    before = sorted(str(path) for path in root.rglob("*"))
    fact = readiness.serve_daemons_fact(root)
    assert sorted(str(path) for path in root.rglob("*")) == before
    [daemon] = fact["daemons"]
    assert daemon["pid"] == os.getpid()
    assert daemon["version"] == "0.90.1"
    assert daemon["cgroup"] == _LOGIN_SCOPE
    assert daemon["reloadable"] is True
    assert daemon["identity"] == "proven"
    # R1-m3: the viewer reads neither, and the prefix names the account.
    assert "prefix" not in daemon and "install_kind" not in daemon


def test_collect_peer_facts_carries_serve_daemons(tmp_path: Path) -> None:
    facts = readiness.collect_peer_facts(tmp_path, home=tmp_path)
    assert isinstance(facts["serve_daemons"], dict)
    assert facts["serve_daemons"]["daemons"] == []


def test_local_serve_daemon_rows_only_when_a_daemon_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert readiness.local_serve_daemon_rows(tmp_path, device_id=VIEWER) == []
    monkeypatch.setattr(readiness, "serve_daemons_fact", lambda root: _serve_fact(version="0.90.1"))
    [row] = readiness.local_serve_daemon_rows(tmp_path, device_id=VIEWER)
    assert row["device_name"] == "this device"
    assert row["source"] == readiness.SOURCE_LOCAL
    assert row["code"] == readiness.CODE_SERVE_STALE


def test_git_row_says_an_ssh_shell_has_no_github_access_by_design() -> None:
    row = readiness.git_row(
        _member(),
        _facts(
            git={"user_name": "D", "user_email": "d@e.test"},
            tooling={"gh_auth": {"hosts_file": False, "has_entry": False}},
        ),
        peer_label="cloud-node-1",
    )
    assert "An SSH shell on cloud-node-1 has no GitHub access by design" in row["detail"]
    assert "only sessions Local Operator launches there" in row["detail"]


@pytest.mark.parametrize(
    "tooling",
    [
        {"gh_auth": {"hosts_file": True, "has_entry": True}},
        {"gh_auth": {"hosts_file": True, "has_entry": None}},
        None,
    ],
)
def test_git_row_github_sentence_is_neutral_unless_the_peer_has_no_gh_login(
    tooling: Any,
) -> None:
    """R1-m4: a peer with its OWN gh login gives an SSH shell GitHub access, so
    "by design" must not be claimed there (nor when the fact is unknown)."""
    over: dict[str, Any] = {"git": {"user_name": "D", "user_email": "d@e.test"}}
    if tooling is not None:
        over["tooling"] = tooling
    row = readiness.git_row(_member(), _facts(**over), peer_label="cloud-node-1")
    assert "no GitHub access by design" not in row["detail"]
    assert (
        "An SSH shell on cloud-node-1 is not handed the brokered GitHub credential" in row["detail"]
    )


def test_git_row_strips_terminal_controls_from_the_peers_identity() -> None:
    """R1-m1/Q2 (pre-existing in git_row): peer text reaches a terminal."""
    hostile = "D\x1b[2J\x1b]0;pwned\x07an\r\x1b[1A"
    row = readiness.git_row(
        _member(),
        _facts(git={"user_name": hostile, "user_email": "d@e.test\x9b31m"}),
        peer_label="cloud-node-1",
    )
    assert row["ok"] is True
    assert "commits as Dan <d@e.test>" in row["detail"]
    assert not any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in row["detail"])


# ---------------------------------------------------------------------------
# The GitHub push credential: copy vs brokered grant (review R1-2, R1-3, R1-4)
# ---------------------------------------------------------------------------

_GIT = {"user_name": "Pat Doe", "user_email": "pat@example.test"}


class _GithubViewer(_FakeViewer):
    """A viewer with a config root, so the owner branch can read THIS ladder."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        device_id: str = VIEWER,
        placement: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(device_id=device_id, placement=placement)
        self.root = root

    def placement(
        self, *, provider: str = "", mcp_url: str = "", network_id: str = ""
    ) -> dict[str, Any]:
        return dict(self._placement)


def _github_row(facts_github: Any, *, viewer: Any, member: Any = None) -> dict[str, Any]:
    facts: dict[str, Any] = {"git": _GIT}
    if facts_github is not None:
        facts["github"] = facts_github
    return readiness.git_row(member or _member(), facts, peer_label="cloud-node-1", viewer=viewer)


def test_git_row_attributes_a_copy_from_the_peers_own_marker() -> None:
    """Provenance comes from the RECEIVING store's origin marker (review NIT)."""
    copier = _github_row(
        {"source": "token", "origin": {"owner_device": "d_owner", "key": "secret:GITHUB_TOKEN"}},
        viewer=_GithubViewer(),
    )
    assert (
        "a push there uses a copy of d_owner's GITHUB_TOKEN token, not a brokered grant"
        in copier["detail"]
    )

    own = _github_row({"source": "token", "origin": None}, viewer=_GithubViewer())
    assert "a push there uses cloud-node-1's own GITHUB_TOKEN token" in own["detail"]


def test_git_row_says_provenance_is_unknown_when_the_peer_omits_the_marker() -> None:
    """No marker field is not "its own": an older peer simply did not say."""
    row = _github_row({"source": "token"}, viewer=_GithubViewer())
    assert "whose provenance this report cannot tell" in row["detail"]
    assert "its own" not in row["detail"]


def test_git_row_claims_a_broker_only_when_this_device_can_fund_it(
    tmp_path: Path,
) -> None:
    """R1-2: the share is a promise the OWNER has to be able to keep."""
    root = tmp_path / "cfg"
    root.mkdir()
    placement = {
        "owner_device": VIEWER,
        "owner_device_name": "damian-mac",
        "holders": [{"device": PEER, "scope": "device"}],
    }
    viewer = _GithubViewer(root, placement=placement)

    unfunded = _github_row({"source": "", "has_local": False}, viewer=viewer)
    assert "borrows a grant" not in unfunded["detail"]
    assert "holds no GitHub credential to lend" in unfunded["detail"]
    assert "would be refused until one is set up here" in unfunded["detail"]
    # The ladder's own enumeration, not a second copy of it.
    from local_operator.network.credentials import github as github_mod

    assert github_mod.no_source_arms() in unfunded["detail"]

    from local_operator.secrets import access

    access.open_store(root, create=True).set("GITHUB_APP", b'{"app_id": "1"}')
    funded = _github_row({"source": "", "has_local": False}, viewer=viewer)
    assert "borrows a grant from damian-mac" in funded["detail"]
    assert "it mints contents: write, pull_requests: write" in funded["detail"]


def test_git_row_owner_with_an_unreadable_ladder_is_not_a_promise(tmp_path: Path) -> None:
    """An unreadable store on the owner is "cannot tell", never "will borrow"."""
    root = tmp_path / "cfg-unreadable"
    root.mkdir()
    (root / "secrets").mkdir()
    (root / "secrets" / "store.db").write_bytes(b"not a database")
    placement = {
        "owner_device": VIEWER,
        "owner_device_name": "damian-mac",
        "holders": [{"device": PEER, "scope": "device"}],
    }
    row = _github_row(
        {"source": "", "has_local": False}, viewer=_GithubViewer(root, placement=placement)
    )
    assert "borrows a grant" not in row["detail"]
    assert "could not be resolved" in row["detail"]
    assert "not known" in row["detail"]


@pytest.mark.parametrize(
    ("repositories", "expected", "forbidden"),
    [
        (None, "could not be read", "no repository is designated"),
        ([], "no repository is designated", "could not be read"),
        (["damianvtran/local-operator"], "narrowed to damianvtran/local-operator", "refuse"),
    ],
)
def test_the_scope_clause_tells_unreadable_from_empty(
    repositories: Any, expected: str, forbidden: str
) -> None:
    """R1-3: unreadable is "cannot tell"; empty is "a mint would refuse"."""
    fact = {"source": "app", "repositories": repositories}
    clause = readiness._github_scope_clause(fact, "cloud-node-1")  # noqa: SLF001
    assert expected in clause
    assert forbidden not in clause


def test_the_scope_clause_uses_the_permissions_constant() -> None:
    """Review NIT: one owner for the mint's permissions, not a second literal."""
    from local_operator.network.credentials import github as github_mod

    fact = {"source": "app", "repositories": []}
    clause = readiness._github_scope_clause(fact, "peer")  # noqa: SLF001
    for name, level in github_mod.GITHUB_PERMISSIONS.items():
        assert f"{name}: {level}" in clause


def test_git_row_brokers_from_another_owner_without_reading_their_config() -> None:
    """The brokered branch, reached: another device owns it (QA follow-up)."""
    placement = {
        "owner_device": THIRD,
        "owner_device_name": "macbook",
        "holders": [{"device": PEER, "scope": "device"}],
    }
    row = _github_row({"source": "", "has_local": False}, viewer=_GithubViewer(placement=placement))
    assert "a push there borrows a grant from macbook" in row["detail"]
    assert "decided on macbook" in row["detail"]
    assert "repositories" not in json.dumps(row.get("observed") or {})


def test_git_row_with_no_github_fact_says_it_cannot_tell() -> None:
    """An older peer: the row refuses to guess a copy or a grant."""
    row = _github_row(None, viewer=_GithubViewer())
    assert "not knowable from here" in row["detail"]
    assert "does not report its GitHub source" in row["detail"]
    assert row["observed"] == {"source": None}


def test_compose_reports_this_devices_serve_daemon_unless_a_peer_was_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.network import identity, relay

    root = tmp_path / "root-serve"
    root.mkdir(parents=True)
    ident = identity.mint(root, name="node-2")
    server = relay.RelayServer(
        identity=ident, settings=relay.NetworkSettings(port=0, listen_address="127.0.0.1")
    )
    monkeypatch.setattr(
        readiness, "serve_daemons_fact", lambda root: _serve_fact(cgroup=_LOGIN_SCOPE)
    )
    [row] = readiness.compose(server)["checks"]
    assert row["capability"] == readiness.CAPABILITY_SERVE_DAEMON
    assert row["code"] == readiness.CODE_UNSUPERVISED
    assert row["device_id"] == ident.device_id
    rendered = readiness.render_check_lines([row])
    assert rendered[0].startswith("warn readiness serve_daemon this device: ")
    assert rendered[0].endswith(f"— {readiness.NON_GATING_NOTE}")


def test_serve_daemon_row_names_every_login_held_daemon_in_one_sentence() -> None:
    fact = _serve_fact(cgroup=_LOGIN_SCOPE)
    fact["daemons"].append(dict(fact["daemons"][0], pid=600001))
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert row["code"] == readiness.CODE_UNSUPERVISED
    assert row["detail"].count("held only by a login session") == 1
    assert "pid 537864 in session-2122.scope, pid 600001 in session-2122.scope" in row["detail"]
    assert "a reboot ends them and every remote session they host" in row["detail"]


# ---------------------------------------------------------------------------
# #3075 round 1: identity, hostile shapes, bounds (R1-M1/Q4, Q1, Q2, Q3, R1-m2,
# R1-m3, R1-m5)
# ---------------------------------------------------------------------------


def _record_for(pid: int, **over: Any) -> Any:
    from local_operator.server import registry as serve_registry

    fields: dict[str, Any] = {
        "pid": pid,
        "host": "127.0.0.1",
        "port": 8977,
        "instance_id": "i",
        "version": "0.90.18",
        "source_ref": "",
        "prefix": "/p",
        "install_kind": "uv-tool",
        "desktop": False,
        "reloadable": True,
    }
    fields.update(over)
    return serve_registry.ServeRecord(**fields)


def test_a_recycled_pid_is_never_judged_as_the_recorded_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-M1 / Q4: a FRESH record whose pid now belongs to an unrelated process.

    The birth token was recorded for the daemon that died; the process now at
    that pid (a ``sleep``) was born later, so ``same_birth`` says False. The row
    must be ``unknown`` and must name nothing about the stranger — never ok,
    never its cgroup.
    """
    from local_operator import services
    from local_operator.server import registry as serve_registry

    stranger = subprocess.Popen(["sleep", "60"])
    try:
        root = tmp_path / "root"
        root.mkdir()
        record = _record_for(
            stranger.pid,
            birth_scheme=procstate.birth_scheme() or "",
            birth_token="1",  # the dead daemon's birth: not the stranger's
        )
        serve_registry.publish(record, root)
        monkeypatch.setattr(
            services,
            "_current_stamp",
            lambda: SimpleNamespace(version="0.90.18", source_ref=""),
        )
        monkeypatch.setattr(readiness, "_cgroup_of", lambda pid: _SERVE_UNIT)
        fact = readiness.serve_daemons_fact(root)
        [daemon] = fact["daemons"]
        assert daemon["identity"] == "not_this_daemon"
        assert daemon["cgroup"] is None, "a stranger's cgroup is not ours to report"
        row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
        assert row["ok"] is False and row["code"] == readiness.CODE_UNKNOWN, row
        assert "PID reuse was detected" in row["detail"]
        assert "lop-serve.service" not in row["detail"]
    finally:
        stranger.kill()
        stranger.wait()


def test_a_record_with_no_birth_is_unproven_and_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parent binding: never the pid alone. A record from before birth stamps
    (no ``birth_token``) is ``unknown``, whatever holds the pid."""
    from local_operator.server import registry as serve_registry

    root = tmp_path / "root"
    root.mkdir()
    serve_registry.publish(_record_for(os.getpid()), root)
    monkeypatch.setattr(readiness, "_cgroup_of", lambda pid: _SERVE_UNIT)
    [daemon] = readiness.serve_daemons_fact(root)["daemons"]
    assert daemon["identity"] == "unproven"
    row = readiness.serve_daemon_row(
        _member(),
        _facts(serve_daemons={**_serve_fact(), "daemons": [{**daemon, "cgroup": None}]}),
        peer_label="node-2",
    )
    assert row["code"] == readiness.CODE_UNKNOWN and row["ok"] is False


def test_a_wedged_record_is_unknown_never_a_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1-M1: a heartbeat that stopped is not the daemon reporting."""
    from local_operator.server import registry as serve_registry

    root = tmp_path / "root"
    root.mkdir()
    record = _record_for(
        os.getpid(),
        birth_scheme=procstate.birth_scheme() or "",
        birth_token=procstate.self_birth_token() or "",
    )
    record.heartbeat_at = time.time() - 7200
    serve_registry.record_path(record.pid, root).parent.mkdir(parents=True)
    serve_registry.record_path(record.pid, root).write_text(json.dumps(record.to_json()))
    [daemon] = readiness.serve_daemons_fact(root)["daemons"]
    assert daemon["state"] == "wedged" and daemon["identity"] == "not_reporting"
    row = readiness.serve_daemon_row(
        _member(), _facts(serve_daemons=readiness.serve_daemons_fact(root)), peer_label="n"
    )
    assert row["code"] == readiness.CODE_UNKNOWN
    assert "not responding" in row["detail"]


def test_a_daemon_from_a_peer_without_identity_proofs_is_unproven() -> None:
    """A peer on 1a16c238 sends entries with no ``identity``: unproven, unknown."""
    fact = _serve_fact()
    del fact["daemons"][0]["identity"]
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="n")
    assert row["code"] == readiness.CODE_UNKNOWN and row["ok"] is False


def test_another_service_holding_the_daemon_is_never_ok() -> None:
    """R1-m5: sshd.service / a transient unit is a holder, not a supervisor."""
    row = readiness.serve_daemon_row(
        _member(),
        _facts(serve_daemons=_serve_fact(cgroup="/system.slice/sshd.service")),
        peer_label="node-2",
    )
    assert row["ok"] is False
    assert row["code"] == readiness.CODE_UNSUPERVISED
    assert "held by another service (pid 537864 under sshd.service)" in row["detail"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda f: f.update(daemons="not-a-list"),
        lambda f: f.update(daemons={"a": 1}),
        lambda f: f.update(daemons=[1, 2]),
        lambda f: f.update(daemons=[None]),
        lambda f: f.update(platform=["linux"]),
        lambda f: f.update(install=["0.90.19"]),
        lambda f: f["daemons"][0].update(cgroup=12345),
        lambda f: f["daemons"][0].update(cgroup=["a"]),
        lambda f: f["daemons"][0].update(pid={"a": [1]}),
        lambda f: f["daemons"][0].update(pid=True),
        lambda f: f["daemons"][0].update(version=["v"]),
        lambda f: f["daemons"][0].update(source_ref={"r": 1}),
        lambda f: f["daemons"][0].update(identity=7),
    ],
)
def test_a_malformed_serve_fact_is_unknown_never_ok_and_never_raises(mutate: Any) -> None:
    """Q1 / R1-m2: every wrong type, at the fact or entry level, is unknown."""
    fact = _serve_fact()
    mutate(fact)
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert row["ok"] is False and row["code"] == readiness.CODE_UNKNOWN, row


def test_a_malformed_serve_fact_leaves_every_other_row_intact() -> None:
    """Q1: one bad field costs THIS row only — build/git/model still compose."""
    fact = _serve_fact()
    fact["daemons"][0]["cgroup"] = 12345
    facts = _facts(serve_daemons=fact, git={"user_name": "D", "user_email": "d@e.test"})
    member = _member()
    git = readiness.git_row(member, facts, peer_label="node-2")
    model = readiness.model_credential_row(member, facts, viewer=_FakeViewer(), peer_label="node-2")
    build = readiness.build_row(
        member,
        peer_build={"version": "0.90.19"},
        own_build={"version": "0.90.19"},
        peer_label="node-2",
    )
    serve = readiness.serve_daemon_row(member, facts, peer_label="node-2")
    assert git["ok"] is True and build["ok"] is True
    assert model["capability"] == readiness.CAPABILITY_MODEL_CREDENTIAL
    assert serve["code"] == readiness.CODE_UNKNOWN


def test_the_producer_never_raises_on_a_hostile_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q1, producer side: a record whose fields are the wrong type costs itself."""
    root = tmp_path / "root"
    run = root / "run" / "serve"
    run.mkdir(parents=True)
    (run / f"{os.getpid()}.json").write_text(
        json.dumps(
            {
                **_record_for(os.getpid()).to_json(),
                "version": ["v"],
                "birth_token": {"x": 1},
            }
        )
    )
    fact = readiness.serve_daemons_fact(root)
    assert isinstance(fact["daemons"], list)


def test_peer_strings_are_terminal_safe_and_the_row_is_bounded() -> None:
    """Q2 + Q3: escapes stripped; 1,500 daemons with 1,000-char fields render
    in well under 1 KB."""
    evil = "\x1b[2J\x1b[31mPWNED\x1b]0;hijacked-title\x07\r\x1b[1A"
    fact = _serve_fact()
    fact["install"] = {"version": "0.90.19" + evil, "source_ref": evil}
    fact["daemons"] = [
        {
            "pid": 1000 + index,
            "state": "live",
            "identity": "proven",
            "version": ("0.90.1" + evil) * 60,
            "source_ref": "r" * 1000,
            "reloadable": True,
            "cgroup": "/user.slice/" + "x" * 1000 + "/session-1.scope",
        }
        for index in range(1500)
    ]
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    rendered = "\n".join(readiness.render_check_lines([row]))
    assert len(rendered.encode()) < 1024, len(rendered)
    assert not any(ord(ch) < 0x20 and ch != "\n" for ch in rendered)
    assert not any(0x7F <= ord(ch) <= 0x9F for ch in rendered)
    assert "more" in rendered
    assert len(json.dumps(row["observed"])) < 2048


# --- (j) model switching on a borrow-only peer -------------------------------

#: A peer whose openai catalogue is answered by the borrow (the gate's own rungs).
_BORROWS = {
    "default_model": {"hosting": "anthropic", "resolved": True},
    "openai_catalogue": "borrows",
}


def _switch_rows(viewer: Any, facts: dict[str, Any] | None = None) -> dict[str, Any] | None:
    return readiness.model_switch_row(
        _member(),
        _BORROWS if facts is None else facts,
        viewer=viewer,
        peer_label="cloud-node-1",
        network_id="n_fixture",
    )


def test_model_switch_row_names_the_owner_decision_for_a_session_scoped_share() -> None:
    """A session-scoped openai share runs turns but refuses ``/model`` switches.

    The row predicts ``shared_catalogue._share``'s strict refusal BEFORE the
    operator meets it, spells the exact owner-side command the way the other
    rows do (``run on this device: `<command>```), reads ``warn`` (it never
    gates onboarding: turns work) and writes nothing.
    """
    viewer = _FakeViewer(
        placement={"owner_device": VIEWER, "holders": [{"device": PEER, "scope": "session"}]}
    )
    row = _switch_rows(viewer)
    assert row is not None
    assert row["capability"] == readiness.CAPABILITY_MODEL_SWITCH
    assert row["detail"].startswith(
        "model switching on cloud-node-1 needs a device-scoped share of openai"
    )
    assert row["remedies"][0].endswith(
        "run on this device: "
        f"`lop network credential share openai --with {PEER} --network n_fixture --scope device`"
    )
    assert readiness.row_state(row) == readiness.ROW_STATE_WARN
    assert readiness.onboarding_failures([row]) == []
    print("\n".join(readiness.render_check_lines([row])))


_SESSION_HELD = {"owner_device": VIEWER, "holders": [{"device": PEER, "scope": "session"}]}


@pytest.mark.parametrize(
    ("placement", "facts"),
    [
        # Already device-scoped: the switch is allowed.
        ({"owner_device": VIEWER, "holders": [{"device": PEER, "scope": "device"}]}, None),
        # Not a holder: readiness never offers a share the operator has not made.
        ({"owner_device": VIEWER, "holders": []}, None),
        # Another device owns it: only its owner can widen it, so not from here.
        ({"owner_device": THIRD, "holders": [{"device": PEER, "scope": "session"}]}, None),
        # QA Q1: the peer has its OWN openai login while its default is another
        # provider. The gate skips the share entirely, so nothing is refused.
        (
            _SESSION_HELD,
            {
                "default_model": {"hosting": "anthropic", "resolved": True},
                "has_local": True,
                "openai_catalogue": "local",
            },
        ),
        # The peer does not borrow openai at all (not pulled / not a holder there).
        (_SESSION_HELD, {**_BORROWS, "openai_catalogue": "none"}),
        # Its store could not be read: no accusation.
        (_SESSION_HELD, {**_BORROWS, "openai_catalogue": None}),
        # An older peer that does not report the fact: no row, nothing inferred.
        (_SESSION_HELD, {"default_model": {"hosting": "anthropic", "resolved": True}}),
    ],
)
def test_model_switch_row_is_silent_where_no_switch_is_refused(
    placement: dict[str, Any], facts: dict[str, Any] | None
) -> None:
    assert _switch_rows(_FakeViewer(placement=placement), facts) is None


def test_model_switch_row_reads_the_peers_network_not_the_first_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MINOR-3: an owner in two networks must read the PEER's network's entry.

    Network ``n_first`` (listed first) holds the peer device-scoped; the peer's
    own network ``n_second`` holds it per session. The row must come from
    ``n_second`` and its command must name ``n_second``; asked about
    ``n_first`` there is nothing to report. Real documents, real ``ViewerFacts``.
    """
    from local_operator.network import store
    from local_operator.network.credentials import placement
    from local_operator.network.types import MemberRecord, NetworkRecord

    root = tmp_path / "owner"
    root.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(root))
    for network_id, scope in (("n_first", "device"), ("n_second", "session")):
        record = NetworkRecord(network_id=network_id, name=network_id, self_device_id=VIEWER)
        record.members.append(MemberRecord(device_id=PEER, name="cloud-node-1"))
        store.save(record, root)
        with placement.mutate(network_id, root, self_device=VIEWER) as doc:
            doc.declare("openai", owner_device=VIEWER, provider="openai", by=VIEWER)
            doc.grant("openai", PEER, scope=scope, by=VIEWER)
    assert [r.network_id for r in store.list_networks(root)][0] == "n_first"
    viewer = readiness.ViewerFacts(root, device_id=VIEWER)
    try:
        row = readiness.model_switch_row(
            _member(), _BORROWS, viewer=viewer, peer_label="cloud-node-1", network_id="n_second"
        )
        assert row is not None
        assert row["remedies"][0].endswith(
            f"`lop network credential share openai --with {PEER} --network n_second "
            "--scope device`"
        )
        assert (
            readiness.model_switch_row(
                _member(), _BORROWS, viewer=viewer, peer_label="cloud-node-1", network_id="n_first"
            )
            is None
        )
    finally:
        viewer.close()


# Resilience: the relay unit's OOMPolicy (2026-11-11, the Linux node) ---------


def _resilience(relay_unit: Any = None, *, total: int = 15704, swap: int = 0) -> dict[str, Any]:
    facts: dict[str, Any] = {"memory": {"total_mb": total, "swap_total_mb": swap}}
    if relay_unit is not None:
        facts["relay_unit"] = relay_unit
    member = SimpleNamespace(device_id="d_node", name="node")
    return readiness.resilience_row(member, facts, peer_label="node")


_GAP = {"supervisor": "systemd", "installed": True, "readable": True, "oom_policy": None}


def test_a_relay_unit_that_stops_on_a_child_oom_is_a_warning_with_the_fix() -> None:
    """The node's 15.7 GB of RAM read ``ok`` while its unit ran on OOMPolicy=stop."""
    row = _resilience(_GAP)
    assert row["ok"] is False and row["code"] == readiness.CODE_RELAY_OOM_POLICY, row
    assert "OOMPolicy=continue" in row["detail"]
    assert any("lop network install" in remedy for remedy in row["remedies"]), row
    assert row["observed"]["oom_policy"] is None
    # A warning, never an onboarding failure: the row stays non-gating equipment.
    assert readiness.CAPABILITY_RESILIENCE in readiness.NON_GATING_EQUIPMENT
    explicit_stop = _resilience({**_GAP, "oom_policy": "stop"})
    assert explicit_stop["code"] == readiness.CODE_RELAY_OOM_POLICY


@pytest.mark.parametrize(
    "relay_unit",
    [
        {**_GAP, "oom_policy": "continue"},
        None,  # an older peer: no fact, no claim
        {"supervisor": None},  # macOS / no systemctl
        {"supervisor": "systemd", "installed": False},
        {"supervisor": "systemd", "installed": True, "readable": False},
    ],
)
def test_no_oom_policy_claim_without_proof_of_the_gap(relay_unit: Any) -> None:
    row = _resilience(relay_unit)
    assert row["ok"] is True and "code" not in row, row


def test_a_small_node_with_the_gap_keeps_low_memory_and_gains_the_unit_fix() -> None:
    row = _resilience(_GAP, total=2048, swap=0)
    assert row["code"] == readiness.CODE_LOW_MEMORY, row
    assert any("OOMPolicy=continue" in remedy for remedy in row["remedies"]), row


def test_the_peer_answer_carries_the_relay_unit_fact(monkeypatch: pytest.MonkeyPatch) -> None:
    from local_operator.network import relay as relay_mod

    monkeypatch.setattr(relay_mod, "installed_unit_oom_policy", lambda: dict(_GAP))
    assert readiness.relay_unit_fact() == _GAP

    def _boom() -> Any:
        raise RuntimeError("probe failed")

    monkeypatch.setattr(relay_mod, "installed_unit_oom_policy", _boom)
    assert readiness.relay_unit_fact() == {"supervisor": None}


# -- the offline hold for GitHub and MCP (2026-11-14, "Yes, GitHub and MCP") --------


def _held_mcp_row(until: float) -> dict[str, Any]:
    placement = {
        "owner_device": THIRD,
        "owner_device_name": "Damian's MacBook",
        "holders": [{"device": PEER, "scope": "device"}],
    }
    server = {
        "name": "linear",
        "url": "https://mcp.linear.test/mcp",
        "has_row": False,
        "has_placement": True,
        "auth_evidence": {
            "state": "held",
            "code": "owner_offline",
            "owner_device": THIRD,
            "owner_name": "Damian's MacBook",
            "at": time.time(),
            "until": until,
        },
    }
    return readiness._mcp_credential_row(  # noqa: SLF001
        _member(name="node2"),
        url=server["url"],
        name="linear",
        server=server,
        viewer=_FakeViewer(device_id=VIEWER, rows=[], holds_mcp=False, placement=placement),
        peer_label="node2",
    )


def test_a_held_mcp_login_reads_held_until_its_end() -> None:
    """The MCP row says it is a hold, until when (UTC), and that nothing is renewed."""
    until = time.time() + 3600
    row = _held_mcp_row(until)
    assert row["ok"] is True and row["code"] == readiness.CODE_HELD_OFFLINE == "held_offline", row
    hhmm = time.strftime("%H:%M UTC", time.gmtime(until))
    assert row["detail"] == (
        f"node2 is using the linear sign-in Damian's MacBook lent before it went offline "
        f"until {hhmm}; nothing is renewed until Damian's MacBook is back"
    )
    assert "reconnect Damian's MacBook before then" in row["remedies"][0]


def test_a_lapsed_mcp_hold_never_reads_as_usable() -> None:
    row = _held_mcp_row(time.time() - 1)
    assert row.get("code") != "held_offline"
    assert "lent before it went offline" not in row["detail"]


def test_git_row_says_a_held_github_grant_and_until_when() -> None:
    placement = {
        "owner_device": THIRD,
        "owner_device_name": "macbook",
        "holders": [{"device": PEER, "scope": "device"}],
    }
    until = time.time() + 1800
    held = {"until": until, "owner_device": THIRD, "owner_name": "macbook"}
    row = _github_row(
        {"source": "", "has_local": False, "held": held},
        viewer=_GithubViewer(placement=placement),
    )
    hhmm = time.strftime("%H:%M UTC", time.gmtime(until))
    assert (
        f"a push there uses the GitHub grant macbook lent before it went offline until {hhmm}; "
        "nothing is renewed until macbook is back" in row["detail"]
    )
    # Lapsed: the ordinary brokered sentence, which no longer claims a window-end revoke.
    lapsed = _github_row(
        {"source": "", "has_local": False, "held": {**held, "until": time.time() - 1}},
        viewer=_GithubViewer(placement=placement),
    )
    assert "lent before it went offline" not in lapsed["detail"]
    assert "revoked when the grant ends" not in lapsed["detail"]
    assert "dropped at once on a panic or a share revoke" in lapsed["detail"]


# ---------------------------------------------------------------------------
# (l) subagent tier pins — can the peer launch every tier-pinned role?
# ---------------------------------------------------------------------------


def _pin_role(root: Path, name: str, tier: str) -> None:
    """A delegation role whose own row pins ``effort:<tier>``, as the definitions
    sync installs the operator's designer/ux-reviewer/architect on a node."""
    from local_operator.agents import AgentEditFields, AgentRegistry

    fields: dict[str, Any] = {field: None for field in AgentEditFields.model_fields}
    fields.update(name=name, description=f"{name} role", tags=["role", f"effort:{tier}"])
    AgentRegistry(root).create_agent(AgentEditFields(**fields))


def _write_subagents(root: Path, subagents: dict[str, Any]) -> None:
    import yaml

    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yml").write_text(yaml.safe_dump({"values": {"subagents": subagents}}))


def test_tier_pins_row_names_roles_pinned_to_a_tier_the_peer_cannot_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The incident: a node with ``subagents: {}`` holds roles pinning ``hi``, so
    every designer/ux-reviewer launch there refused. The fact is computed for
    the ROOT it is given (the ambient config dir is a DIFFERENT, fully
    configured root, so reading it instead would wrongly report healthy)."""
    ambient = tmp_path / "ambient"
    _write_subagents(ambient, {"models": {"hi": "anthropic/claude-opus-5-5"}})
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(ambient))
    node = tmp_path / "node"
    _write_subagents(node, {})
    for name in ("designer", "ux-reviewer"):
        _pin_role(node, name, "hi")
    _pin_role(node, "scout", "lo")
    _pin_role(node, "architect", "default")  # the inherit sentinel names no tier

    fact = readiness.subagent_tier_pins_fact(node)
    assert fact == {
        "unresolved": [
            {"tier": "hi", "roles": ["designer", "ux-reviewer"], "missing": True},
            {"tier": "lo", "roles": ["scout"], "missing": True},
        ]
    }
    # The fact travels as names only: wire-safe JSON, no selector values.
    assert json.loads(json.dumps(fact)) == fact

    row = readiness.subagent_tier_pins_row(
        _member(), {"subagent_tier_pins": fact}, peer_label="cloud-node-1"
    )
    assert row is not None
    assert row["capability"] == readiness.CAPABILITY_SUBAGENT_TIER_PINS == "subagent_tier_pins"
    assert row["ok"] is False and row["code"] == readiness.CODE_TIER_UNAVAILABLE
    assert row["class"] == readiness.CLASS_EQUIPMENT
    assert readiness.CAPABILITY_SUBAGENT_TIER_PINS in readiness.NON_GATING_EQUIPMENT
    assert "tier 'hi' is not configured (pinned by designer, ux-reviewer)" in row["detail"]
    assert "tier 'lo' is not configured (pinned by scout)" in row["detail"]
    # The command runs as printed and names the node (review round 1, m1).
    assert row["remedies"][0] == (
        "To fix: run `lop network definitions push --peer cloud-node-1` on the operator's "
        "device (the one that signs for the operator; only it sends the subagent tier "
        "models to mesh nodes), or set subagents.models.hi on cloud-node-1"
    )
    assert "subagents.models.lo on cloud-node-1" in row["remedies"][1]
    assert row["observed"]["unresolved"][0] == {
        "tier": "hi",
        "roles": ["designer", "ux-reviewer"],
        "missing": True,
    }


def test_role_suggestion_makes_an_unresolved_tier_conditional(tmp_path: Path) -> None:
    from local_operator.agents import AgentEditFields, AgentRegistry

    root = tmp_path / "node"
    _write_subagents(root, {})
    _pin_role(root, "designer", "hi")
    registry = AgentRegistry(root)
    role = registry.get_agent_by_name("designer")
    assert role is not None
    registry.update_agent(
        role.id, AgentEditFields.model_validate({"suggested_model": "test/local-private-selector"})
    )
    fact = readiness.subagent_tier_pins_fact(root)
    assert fact == {
        "unresolved": [{"tier": "hi", "roles": [], "missing": True, "fallback_roles": ["designer"]}]
    }
    row = readiness.subagent_tier_pins_row(
        _member(), {"subagent_tier_pins": fact}, peer_label="node"
    )
    assert row is not None
    assert "fallback tier 'hi'" in row["detail"] and "cannot launch" not in row["detail"]
    assert "local-private-selector" not in str(row)
    assert not (root / "auth.db").exists()  # readiness did not open a write-capable store


def test_tier_pins_row_is_absent_when_every_pinned_tier_resolves(tmp_path: Path) -> None:
    """Healthy node (its own or a mirrored tier map): no row, no new prose."""
    node = tmp_path / "node"
    _write_subagents(node, {"models": {"hi": "anthropic/claude-opus-5-5"}})
    _pin_role(node, "designer", "hi")

    fact = readiness.subagent_tier_pins_fact(node)
    assert fact == {"unresolved": []}
    assert (
        readiness.subagent_tier_pins_row(
            _member(), {"subagent_tier_pins": fact}, peer_label="cloud-node-1"
        )
        is None
    )
    # An older peer omits the fact: no row, never a claim either way.
    assert readiness.subagent_tier_pins_row(_member(), {}, peer_label="cloud-node-1") is None


def test_tier_pins_row_says_a_present_but_unusable_tier_needs_correcting(
    tmp_path: Path,
) -> None:
    """A malformed value is not fixed by a push; the remedy says to correct it,
    and the configured value itself never rides the fact."""
    node = tmp_path / "node"
    _write_subagents(node, {"models": {"hi": "no-provider-marker7731"}})
    _pin_role(node, "designer", "hi")

    fact = readiness.subagent_tier_pins_fact(node)
    assert fact == {"unresolved": [{"tier": "hi", "roles": ["designer"], "missing": False}]}
    assert "marker7731" not in json.dumps(fact)
    row = readiness.subagent_tier_pins_row(
        _member(), {"subagent_tier_pins": fact}, peer_label="cloud-node-1"
    )
    assert row is not None
    assert "tier 'hi' is configured but unusable (pinned by designer)" in row["detail"]
    assert row["remedies"] == ["Correct subagents.models.hi on cloud-node-1 to a provider/model id"]
    assert "marker7731" not in json.dumps(row)


@pytest.mark.parametrize("status", ["authored", "edited"])
def test_tier_pins_row_does_not_offer_the_push_to_a_node_keeping_its_own_tiers(
    status: str,
) -> None:
    """Both tier rows can be drawn for one node: (l) says it kept its own map, (n)
    which roles cannot launch. #3869 never installs over a node's own map, so the
    pin row must not send the operator to a push that changes nothing there."""
    facts = {
        "subagent_tiers": {
            "status": status,
            "origin": "",
            "conflict": {"origin": "d_operator", "code": "own", "reason": "kept"},
        },
        "subagent_tier_pins": {
            "unresolved": [{"tier": "hi", "roles": ["designer"], "missing": True}]
        },
    }
    pins = readiness.subagent_tier_pins_row(_member(), facts, peer_label="cloud-node-1")
    tiers = readiness.subagent_tiers_row(_member(), facts, peer_label="cloud-node-1")
    assert pins is not None and tiers is not None
    assert tiers["capability"] == readiness.CAPABILITY_SUBAGENT_TIERS
    # Both keys: a node may keep its own map through ``model_choice`` alone, and
    # clearing ``subagents.models`` there changes nothing (review round 1, m2).
    assert pins["remedies"] == [
        "To fix: set subagents.models.hi on cloud-node-1, or clear its subagents.models "
        "and subagents.model_choice (whichever are set) to receive the operator's tiers; "
        "it keeps its own tier map, so `lop network definitions push` does not replace it"
    ]
    # Mirror state (or a peer too old to say) keeps the push remedy. A name that
    # is not one shell token is printed as the device id, so the command runs.
    for tiers_fact in ({"status": "mirror", "origin": "d_operator", "conflict": None}, None):
        mirrored = {**facts, "subagent_tiers": tiers_fact}
        row = readiness.subagent_tier_pins_row(_member(), mirrored, peer_label="cloud-node-1")
        assert row is not None
        assert row["remedies"][0].startswith(
            "To fix: run `lop network definitions push --peer cloud-node-1`"
        )
        spaced = _member(name="Damian's node")
        row = readiness.subagent_tier_pins_row(spaced, mirrored, peer_label="Damian's node")
        assert row is not None
        assert row["remedies"][0].startswith(
            f"To fix: run `lop network definitions push --peer {PEER}`"
        )


def test_a_model_choice_only_node_is_one_keeping_its_own_tiers(tmp_path: Path) -> None:
    """Review round 1, m2: ``subagents: {model_choice: model}`` is ``authored``,
    and #3869 refuses to install over it, so the row says to clear both keys."""
    from local_operator.network import definitions

    node = tmp_path / "node"
    _write_subagents(node, {"model_choice": "model"})
    _pin_role(node, "designer", "hi")
    assert definitions.subagent_tiers_state(node)["status"] == "authored"
    facts = readiness.collect_peer_facts(node, home=tmp_path)
    row = readiness.subagent_tier_pins_row(_member(), facts, peer_label="cloud-node-1")
    assert row is not None
    assert "clear its subagents.models and subagents.model_choice" in row["remedies"][0]
    assert "definitions push --" not in row["remedies"][0]


@pytest.mark.parametrize("roles", [2, 12])
def test_tier_pins_fact_scans_the_registry_once_whatever_the_role_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, roles: int
) -> None:
    """Review round 1, M1: resolving each role through the launch resolver
    re-read every agent.yml per role (quadratic; 7.6-8.8 s at 72 agents, past
    ``READINESS_OP_TIMEOUT_S``, blanking every row for the peer). The probe
    must scan a constant number of times, including on an incomplete tree,
    where ``require_complete_metadata`` rescans on every call."""
    from local_operator.agents import AgentRegistry

    node = tmp_path / "node"
    _write_subagents(node, {})
    for index in range(roles):
        _pin_role(node, f"role-{index:02d}", "hi")
    # An unreadable definition: the incomplete-tree rescan path.
    broken = node / "agents" / "broken"
    broken.mkdir(parents=True)
    (broken / "agent.yml").write_text("name: [unclosed\n")

    scans = 0
    real_scan = AgentRegistry._scan_agents_metadata

    def counting_scan(self: AgentRegistry) -> Any:
        nonlocal scans
        scans += 1
        return real_scan(self)

    monkeypatch.setattr(AgentRegistry, "_scan_agents_metadata", counting_scan)
    fact = readiness.subagent_tier_pins_fact(node)
    assert fact is not None
    assert scans <= 2, scans


def test_tier_pins_fact_is_collected_with_the_peer_facts(tmp_path: Path) -> None:
    node = tmp_path / "node"
    _write_subagents(node, {})
    _pin_role(node, "designer", "hi")
    facts = readiness.collect_peer_facts(node, home=tmp_path)
    assert facts["subagent_tier_pins"] == {
        "unresolved": [{"tier": "hi", "roles": ["designer"], "missing": True}]
    }


# #3075 deferred copy/evidence: unknown identity is not proof that the recorded
# build is running, even when it differs from the install. Offer the registry's
# guarded restart command without relabelling the live PID stale.
@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_unproven_daemon_names_the_identity_limit_and_guarded_restart(platform: str) -> None:
    fact = _serve_fact(version="0.90.1", platform=platform)
    fact["daemons"][0].update(identity="unproven", cgroup=None)
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert row["code"] == readiness.CODE_UNKNOWN and row["ok"] is False
    assert "no start-time stamp could be compared" in row["detail"]
    assert "predates" not in row["detail"]
    assert "the record says build 0.90.1; 0.90.18 is installed" in row["detail"]
    assert any("lop services restart" in remedy for remedy in row["remedies"])
    assert row["observed"]["daemons"][0]["identity"] == "unproven"
    assert "serving" not in row["observed"]["daemons"][0]


def test_unproven_current_record_does_not_invent_a_build_gap() -> None:
    fact = _serve_fact()
    fact["daemons"][0].update(identity="unproven", cgroup=None)
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert row["code"] == readiness.CODE_UNKNOWN and row["ok"] is False
    assert "the record says build" not in row["detail"]
    assert "identity cannot be proven" in row["detail"]
    assert not any("lop services restart" in remedy for remedy in row["remedies"])
    assert any("no action is needed" in remedy for remedy in row["remedies"])


def test_a_strangers_pid_does_not_gain_a_build_claim_or_restart_remedy() -> None:
    fact = _serve_fact(version="0.90.1")
    fact["daemons"][0].update(identity="not_this_daemon", cgroup=None)
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert row["code"] == readiness.CODE_UNKNOWN and row["ok"] is False
    assert "the record says build" not in row["detail"]
    assert "serving" not in row["observed"]["daemons"][0]
    assert not any("lop services restart" in remedy for remedy in row["remedies"])


def test_unknown_daemons_bind_each_reason_to_its_pid_and_agree_in_number() -> None:
    fact = _serve_fact()
    fact["daemons"] = [
        {**fact["daemons"][0], "pid": 10001, "identity": "not_this_daemon"},
        {**fact["daemons"][0], "pid": 10002, "identity": "unproven"},
    ]
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert "daemons on node-2" in row["detail"]
    assert "PID 10001 — recorded, but PID reuse was detected" in row["detail"]
    assert "PID 10002 — recorded, but process identity cannot be proven" in row["detail"]
    assert "whether they are current" in row["detail"]


def test_multiple_stale_daemons_name_the_sessions_they_host() -> None:
    fact = _serve_fact(version="0.90.1")
    fact["daemons"].append({**fact["daemons"][0], "pid": 10002})
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert "daemons on node-2" in row["detail"] and "sessions they host" in row["detail"]
    assert "sessions it hosts" not in row["detail"]


def test_legacy_state_is_diagnostic_not_identity_evidence() -> None:
    fact = _serve_fact()
    fact["daemons"][0].update(identity="unproven", state="active")
    active = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    fact["daemons"][0]["state"] = "stale"
    stale = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert active == stale
    assert active["code"] == readiness.CODE_UNKNOWN


def test_identical_unknown_reasons_are_grouped_with_bounded_keyed_pid_labels() -> None:
    fact = _serve_fact()
    fact["daemons"] = [
        {**fact["daemons"][0], "pid": 10000 + i, "identity": "unproven"}
        for i in range(readiness.SERVE_DAEMONS_RENDERED + 2)
    ]
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert row["detail"].count("no start-time stamp could be compared") == 1
    assert "PIDs 10000, 10001" in row["detail"]
    assert "10007" in row["detail"] and "10008" not in row["detail"]
    assert "and 2 more" in row["detail"]
    assert "whether they are current" in row["detail"]


def test_a_recorded_gap_does_not_repeat_identity_uncertainty_or_commands() -> None:
    fact = _serve_fact(version="0.90.1")
    fact["daemons"][0]["identity"] = "unproven"
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert "the record says build 0.90.1; 0.90.18 is installed" in row["detail"]
    assert "(identity unproven)" not in row["detail"]
    assert "node-2: PID" not in row["detail"]
    assert sum(remedy.count("lop services restart") for remedy in row["remedies"]) == 1


def test_stale_and_unproven_gap_share_one_restart_step() -> None:
    # Independent of copy assertions: leaving the old remedy selection in place
    # must still fail even after the translated sentences have been corrected.
    fact = _serve_fact(version="0.90.1")
    fact["daemons"][0]["identity"] = "unproven"
    fact["daemons"].append({**fact["daemons"][0], "pid": 10002, "identity": "proven"})
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert sum(remedy.count("lop services restart") for remedy in row["remedies"]) == 1


def test_grouped_reused_pids_have_a_number_neutral_diagnosis() -> None:
    fact = _serve_fact()
    fact["daemons"] = [
        {**fact["daemons"][0], "pid": pid, "identity": "not_this_daemon"} for pid in (10001, 10002)
    ]
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert "PIDs 10001, 10002 — recorded, but PID reuse was detected" in row["detail"]
    assert row["detail"].count("PID reuse was detected") == 1
    assert "that PID" not in row["detail"]
    assert not any("lop services restart" in remedy for remedy in row["remedies"])


def test_an_unreloadable_unproven_gap_never_promises_the_reload_command() -> None:
    fact = _serve_fact(version="0.90.1", reloadable=False)
    fact["daemons"][0]["identity"] = "unproven"
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert not any("lop services restart" in remedy for remedy in row["remedies"])
    assert any("by hand" in remedy for remedy in row["remedies"])


def test_other_unit_daemons_agree_in_number() -> None:
    fact = _serve_fact(cgroup="/system.slice/sshd.service")
    fact["daemons"].append({**fact["daemons"][0], "pid": 10002})
    row = readiness.serve_daemon_row(_member(), _facts(serve_daemons=fact), peer_label="node-2")
    assert "daemons on node-2 are held by other services" in row["detail"]
