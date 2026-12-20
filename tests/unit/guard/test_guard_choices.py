"""Prospective choices against real loopback RadientClient + desktop approval routers."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from local_operator.guard import consent as c
from local_operator.guard import consent_op
from local_operator.guard import optional_consent as opt
from local_operator.network import approvals
from local_operator.network.types import MeshRefusal
from tests.unit.guard import test_guard_consent as base
from tests.unit.guard import test_guard_consent_desktop as desktop
from tests.unit.guard import test_guard_work_only_launch as work
from tests.unit.guard.test_prompt_account import _login, _refresh

root = desktop.root
fixture_server = desktop.fixture_server
_staged_key = desktop._staged_key
TENANT = base.TENANT
SCOPES = ["decisions", "trace_detail"]
EPOCH = 11


class Server:
    """Match guard/optional_consent.go: each mutation rolls the base, not the sibling grant."""

    def __init__(self, fx: Any) -> None:
        self.client = base._client(fx)
        self.fx = fx
        self.held: dict[str, str] = {}
        self.gen = 1
        self.grants: list[dict[str, Any]] = []
        self.key: Ed25519PublicKey | None = None
        self.install = ""
        self.status_override: dict[str, Any] | None = None
        self.traces: list[dict[str, Any]] = []

    def status(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "status": "sharing",
            "namespace_epoch": EPOCH,
            "offers": {},
            "withdrawals": {},
            "active_grants": {},
        }
        for item, slug in [(opt.SAFETY, "work-safety"), (opt.AI, "advisory-processor")]:
            key = opt.KEYS[item]
            stop = item in self.held
            fields: dict[str, Any] = {
                "tenant": TENANT,
                "collection_rev": 1,
                "era": ("a" if item == opt.AI else "b") * 64,
            }
            scopes = sorted(set(SCOPES) | (set(self.held) ^ {item}))
            card = dict(fields, scopes=scopes, item=item, revocation_gen=0)
            if stop:
                fields.update(v=f"withdraw-{slug}-v1", removes=[item])
                result["active_grants"][key] = {"grant_gen": self.held[item]}
            else:
                fields.update(v=f"radient-guard-terms-{slug}-v1", scopes=scopes, base_gen=self.gen)
                card.update(base_gen=self.gen)
                if item == opt.AI:
                    terms = dict(
                        processor_id="openrouter_inferencenet_deepseek_v41_flash_1214_fp8",
                        route_region="global_gateway_us_inference",
                        processor_terms_version="guard-openrouter-1214-v1",
                        processing_consent_gen=7,
                    )
                    fields.update(terms)
                    card.update(terms)
                else:
                    fields["added"] = item
            digest = hashlib.sha256(
                json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            card.update(rendered_terms_digest="sha256:" + digest)
            result["withdrawals" if stop else "offers"][key] = card
        return result

    def guard_ingest_traces(self, envelope: dict[str, Any]) -> dict[str, Any]:
        assert self.key is not None
        work._verify_envelope(self.key, work.ingest.TRACE_SIGNING_DOMAIN, envelope)
        self.traces.append(envelope["payload"])
        return {"batch_id": envelope["payload"]["batch_id"]}

    def guard_status(
        self, tenant_id: str, *, install_id: str | None = None, offers: Sequence[str] | None = None
    ) -> dict[str, Any]:
        assert tenant_id == TENANT and install_id == self.install
        self.fx.status = self.status_override if self.status_override is not None else self.status()
        return self.client.guard_status(tenant_id, install_id=install_id, offers=offers)

    def guard_grant(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
        p = envelope["payload"]
        if not self.key:
            self.install = p["install_id"]
            self.key = Ed25519PublicKey.from_public_bytes(
                work._b64_decode(p["enroll"]["public_key"])
            )
            assert "namespace_epoch" not in p
            kind = "started"
        else:
            assert "enroll" not in p and p["namespace_epoch"] == EPOCH
            assert p["install_id"] == self.install
            (changed,) = set(p["scopes"]) ^ (set(SCOPES) | set(self.held))
            stop = changed in self.held
            card = self.status()["withdrawals" if stop else "offers"][opt.KEYS[changed]]
            assert p["terms_digest"] == card["rendered_terms_digest"]
            if stop:
                del self.held[changed]
            else:
                self.held[changed] = f"{self.gen:032x}"
            self.gen += 1
            kind = "narrowed" if stop else "widened"
        work._verify_envelope(self.key, c.SIGNING_DOMAIN, dict(envelope))
        self.grants.append(p)
        self.fx.grant_reply = 200, {
            "result": {"kind": kind, "tenant": TENANT, "collection_rev": 1, "scopes": p["scopes"]}
        }
        return self.client.guard_grant(envelope)

    def guard_revoke(self, tenant_id: str, *, namespace_epoch: int | None = None) -> dict[str, Any]:
        return self.client.guard_revoke(tenant_id, namespace_epoch=namespace_epoch)


def _enroll(root: Path, fixture_server: Any, monkeypatch: pytest.MonkeyPatch, *, offers=True):
    monkeypatch.setenv("RADIENT_ORG_ALLOW_NONCANONICAL_BASE", "1")
    monkeypatch.setenv("RADIENT_API_BASE_URL", fixture_server.base)
    _login(root, work.ACCOUNT)
    srv = Server(fixture_server)
    if not offers:
        srv.status_override = {"status": "sharing", "namespace_epoch": EPOCH}
    monkeypatch.setattr(c, "default_transport", lambda _path: srv)
    host = c.GuardConsentHost(root, transport=srv)
    admission = host._observe_namespace(c._AuthenticatedNamespaceStatus(EPOCH))
    offer = c.ConsentOffer.from_wire(
        base._offer(scopes=SCOPES, org_display_name="Acme\n\u202e Team")
    )
    row = host._offer_for_namespace(admission, offer).row
    assert row and row.approval_id
    assert (
        host.accept(
            TENANT, 1, capability=True, signature=None, source="tui", expected_digest=row.digest
        ).status
        == "granted"
    )
    srv.status_override = None
    return opt.OptionalConsent(host), srv


@pytest.fixture
def rig(root: Path, fixture_server: Any, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    choices, srv = _enroll(root, fixture_server, monkeypatch)
    assert choices.settings(TENANT).prompt is not None
    return choices, srv


@pytest.mark.parametrize("change", ["signout", "switch", "relogin", "rejoin", "origin"])
def test_optional_cards_require_the_same_active_login(rig, change, monkeypatch):
    choices, srv = rig
    shown = choices.settings(TENANT).prompt
    record = approvals.load_record(shown.approval_id, root=choices.root)
    assert consent_op.require_current(record, choices.root) == shown
    version = choices.pin_refresh(TENANT)
    if change == "rejoin":
        _refresh(choices.root, work.ACCOUNT, active=False)
        _refresh(choices.root, work.ACCOUNT)
    elif change == "origin":
        monkeypatch.setenv("RADIENT_API_BASE_URL", "http://127.0.0.1:1/v1")
    else:
        _login(choices.root, {"signout": None, "switch": "other", "relogin": work.ACCOUNT}[change])
    choices.observe(TENANT, "Acme", srv.status(), version=version)
    assert not choices.settings(TENANT).prompt
    assert not approvals.list_records(root=choices.root)
    with pytest.raises(MeshRefusal):
        consent_op.require_deny_safe(record, choices.root)
    for yes in (False, True):
        assert choices.answer(shown, yes=yes, capability=True).status == "refused"
    assert len(srv.grants) == 1 and not srv.held
    if change in ("rejoin", "relogin"):
        c.check_point(choices.root, boundary="tick", typed_choices=True)
        current = choices.settings(TENANT).prompt
        assert current.item == shown.item and current.digest != shown.digest
        assert current.approval_id and current.approval_id != shown.approval_id
        assert len(srv.grants) == 1


@pytest.mark.parametrize("during", ["review", "sign"])
def test_relogin_during_optional_answer_never_sends_or_adopts_a_reply(rig, monkeypatch, during):
    choices, srv = rig
    shown = choices.settings(TENANT).prompt
    read = srv.guard_status
    calls = []

    def review(*args, **kwargs):
        calls.append("review")
        status = read(*args, **kwargs)
        if during == "review":
            _login(choices.root, work.ACCOUNT)
        return status

    def sign(*args, **kwargs):
        calls.append("sign")
        _login(choices.root, work.ACCOUNT)
        return {}

    monkeypatch.setattr(srv, "guard_status", review)
    monkeypatch.setattr(c, "signed_grant", sign)
    monkeypatch.setattr(srv, "guard_grant", lambda *_: pytest.fail("sent after login changed"))
    assert choices.answer(shown, yes=True, capability=True).status == "refused"
    assert calls == (["review"] if during == "review" else ["review", "sign"])
    assert choices.settings(TENANT).prompt is None and not srv.held


@pytest.mark.parametrize("change", ["relogin", "rejoin"])
def test_skip_is_durable_before_the_followup_read(rig, monkeypatch, change):
    choices, srv = rig
    read = srv.guard_status
    observed = []

    def interrupted(*args, **kwargs):
        status = read(*args, **kwargs)
        observed.append(json.loads(choices._read(TENANT)["skipped"]))
        if change == "rejoin":
            _refresh(choices.root, work.ACCOUNT, active=False)
            _refresh(choices.root, work.ACCOUNT)
        else:
            _login(choices.root, work.ACCOUNT)
        return status

    for item in (opt.SAFETY, opt.AI):
        shown = choices.settings(TENANT).prompt
        assert shown.item == item
        with monkeypatch.context() as patch:
            patch.setattr(srv, "guard_status", interrupted)
            assert choices.answer(shown, yes=False, capability=True).status == "skipped"
        assert choices.settings(TENANT).prompt is None  # stale response was discarded
        assert choices._read(TENANT)["state"] == c.PROMPT_SUPERSEDED
        c.check_point(choices.root, boundary="tick", typed_choices=True)
    assert observed == [[opt.SAFETY], sorted([opt.SAFETY, opt.AI])]
    assert not choices.settings(TENANT).prompt and not choices.host.sticky(TENANT)
    assert len(srv.grants) == 1 and not srv.held


@pytest.mark.parametrize(
    "winner,account",
    [
        ("refusal", work.ACCOUNT),
        ("retirement", work.ACCOUNT),
        ("unreadable", work.ACCOUNT),
        ("unrelated", work.ACCOUNT),
        ("refusal", "other-member"),
    ],
)
def test_optional_relogin_retires_exact_mirror_before_unlink(rig, monkeypatch, winner, account):
    choices, srv = rig
    shown = choices.settings(TENANT).prompt
    requested = approvals.load_record(shown.approval_id, root=choices.root)
    assert requested["state"] == approvals.STATE_REQUESTED
    locked = []
    record_lock = approvals._record_lock

    @contextmanager
    def observe(approval_id, root):
        with record_lock(approval_id, root):
            locked.append((approval_id, choices._read(TENANT)))
            yield

    def snapshot(*args, **kwargs):
        # Inert snapshots on either side of the record lock, not desktop actions.
        if locked:
            if winner == "unreadable":
                raise OSError("unreadable mirror")
            if winner == "unrelated":
                return dict(requested, request_id="another-request")
            if winner == "refusal":
                return dict(requested, state=approvals.STATE_DENIED)
        return copy.deepcopy(requested)

    written = Mock()
    monkeypatch.setattr(approvals, "_record_lock", observe)
    monkeypatch.setattr(approvals, "_load_raw", snapshot)
    monkeypatch.setattr(approvals, "_write_record", written)
    monkeypatch.setattr(approvals, "_audit", Mock())
    monkeypatch.setattr(consent_op, "file_mirror", lambda *a, **kw: "ap_next-card")
    choices.refresh(TENANT, shown.org_display_name)
    assert not locked and choices.settings(TENANT).prompt == shown
    old = choices._read(TENANT)
    _login(choices.root, account)
    choices.refresh(TENANT, shown.org_display_name)
    assert locked == [(shown.approval_id, old)]
    if winner in ("unreadable", "unrelated"):
        assert choices._read(TENANT) == old and not choices.settings(TENANT).prompt
        written.assert_not_called()
        return
    current = choices.settings(TENANT).prompt
    assert current.approval_id == "ap_next-card" and current.digest != shown.digest
    if winner == "refusal":
        written.assert_not_called()
        same_owner = account == work.ACCOUNT
        assert current.item == (opt.AI if same_owner else opt.SAFETY)
        expected = [opt.SAFETY] if same_owner else []
        assert json.loads(choices._read(TENANT)["skipped"]) == expected
    else:
        written.assert_called_once()
        assert written.call_args.args[0]["state"] == approvals.STATE_WITHDRAWN
        assert current.item == opt.SAFETY
    assert len(srv.grants) == 1 and not srv.held and not choices.host.sticky(TENANT)


def test_optional_declines_are_independent_and_missing_offer_is_not_a_grant(rig):
    choices, srv = rig
    safety = choices.settings(TENANT).prompt
    assert safety.item == opt.SAFETY
    assert choices.answer(safety, yes=False, capability=True).status == "skipped"
    ai = choices.settings(TENANT).prompt
    assert ai.item == opt.AI and ai.asked_scopes == (opt.AI,)
    srv.status_override = srv.status()
    del srv.status_override["offers"][opt.AI]
    assert choices.answer(ai, yes=True, capability=True).status == "refused"
    assert choices.settings(TENANT).prompt is None
    srv.status_override = None
    c.check_point(choices.root, boundary="tick", typed_choices=True)
    again = choices.settings(TENANT).prompt
    assert again.item == opt.AI and again.approval_id != ai.approval_id
    assert choices.answer(again, yes=False, capability=True).status == "skipped"
    _login(choices.root, work.ACCOUNT)
    c.check_point(choices.root, boundary="tick", typed_choices=True)
    assert not choices.settings(TENANT).prompt and not choices.host.sticky(TENANT)
    assert not choices.host.optional_offer(TENANT)
    assert len(srv.grants) == 1 and not srv.held


@pytest.mark.parametrize("safety,ai", [(False, False), (False, True), (True, False), (True, True)])
def test_independent_choices_and_stops(rig, safety: bool, ai: bool):
    choices, srv = rig
    for expected, answer in ((opt.SAFETY, safety), (opt.AI, ai)):
        row = choices.settings(TENANT).prompt
        assert row.item == expected and row.org_display_name == "Acme Team"
        assert row.asked_scopes == (expected,)
        assert choices.answer(row, yes=answer, capability=True).status == (
            "granted" if answer else "skipped"
        )
        assert choices.answer(row, yes=True, capability=True).status == "refused"
    settings = choices.settings(TENANT)
    assert settings.prompt is None
    assert len(srv.grants) == 1 + safety + ai
    assert choices.host.consent(TENANT)["scopes"] == SCOPES
    assert bool(settings.authority) == safety
    if safety:
        assert bool(settings.authority.processor) == ai
    for stop in reversed(settings.stops):
        current = next(x for x in choices.settings(TENANT).stops if x.item == stop.item)
        before = dict(srv.held)
        del before[stop.item]
        assert choices.answer(current, yes=True, capability=True).status == "revoked"
        assert srv.held == before and choices.host.consent(TENANT)["scopes"] == SCOPES
    requests = srv.fx.guard_requests()
    for req in requests:
        if req["method"] == "GET":
            assert req["query"] == {
                "tenant": [TENANT],
                "install_id": [srv.install],
                "offers": ["guard_work_safety_v1,advisory_processor,guard_ai_review_v1"],
            }
    assert len([r for r in requests if r["method"] == "POST"]) == 1 + 2 * (safety + ai)


@pytest.mark.parametrize(
    "field,value",
    [
        ("route_region", "us"),
        ("processor_id", "wrong"),
        ("processor_terms_version", "new"),
        ("processing_consent_gen", True),
        ("processing_consent_gen", 0),
        ("tenant", "elsewhere"),
        ("scopes", SCOPES + [opt.AI, "team_attribution"]),
        ("other", 42),
        ("era", "3" * 64),
    ],
)
def test_changed_or_unrecognized_descriptors_cannot_be_signed(rig, field, value):
    choices, srv = rig
    first = choices.settings(TENANT).prompt
    assert choices.answer(first, yes=True, capability=False).status == "refused"
    assert choices.answer(first, yes=False, capability=True).status == "skipped"
    ai = choices.settings(TENANT).prompt
    srv.status_override = srv.status()
    srv.status_override["offers"][opt.AI][field] = value
    assert choices.answer(ai, yes=True, capability=True).status == "refused"
    assert choices.settings(TENANT).prompt is None and len(srv.grants) == 1


@pytest.mark.parametrize("reason", ["device", "console", "namespace"])
def test_stops_remove_optional_mirror_and_authority(rig, reason):
    choices, server = rig
    first = choices.settings(TENANT).prompt
    assert choices.answer(first, yes=True, capability=True).status == "granted"
    pending = choices.settings(TENANT).prompt
    assert choices.settings(TENANT).authority and pending.approval_id
    if reason == "device":
        choices.host.observe_device_revoked(namespace_epoch=EPOCH)
    elif reason == "console":
        choices.host.observe_console_revoke(TENANT, namespace_epoch=EPOCH)
    else:
        choices.host._observe_namespace(c._AuthenticatedNamespaceStatus(EPOCH + 1))
    assert choices._read(TENANT) is None
    assert not choices.settings(TENANT).authority
    assert consent_op.mirror_state(choices.root, pending.approval_id) == "withdrawn"
    assert choices.answer(pending, yes=True, capability=True).status == "refused"
    assert len(server.grants) == 2


def test_missing_install_key_never_enrolls_for_optional(rig):
    choices, server = rig
    choices.host._key_store = base.CountingKeyStore()
    row = choices.settings(TENANT).prompt
    assert choices.answer(row, yes=True, capability=True).status == "failed"
    assert len(server.grants) == 1 and choices.host._key_store.writes == 0


def test_stale_descriptor_and_unknown_epoch_never_authorize(rig):
    choices, server = rig
    old = choices.settings(TENANT).prompt
    server.gen += 1
    assert choices.answer(old, yes=True, capability=True).status == "refused"
    new = choices.settings(TENANT).prompt
    assert new.digest != old.digest
    server.status_override = {**server.status(), "namespace_epoch": True}
    assert choices.answer(new, yes=True, capability=True).status == "refused"
    assert choices.settings(TENANT).prompt is None and len(server.grants) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", [True, False])
async def test_real_typed_desktop_sequence(rig, monkeypatch, skip):
    choices, srv = rig
    async with desktop._http(choices.root, monkeypatch) as client:
        for item in (opt.SAFETY, opt.AI):
            row = choices.settings(TENANT).prompt
            assert row and row.item == item
            typed = (await desktop._row(client, row.approval_id))["typed_approval"]
            d = typed["disclosure"]
            assert d["version"] == 2 and d["reason"] == "optional"
            assert d["item"] == item and d["asked_scopes"] == [item]
            assert d["grant_scopes"] == list(row.grant_scopes)
            assert d["org_display_name"] == "Acme Team"
            for field in (*opt.PROCESSOR, "processing_consent_gen"):
                assert (field in d) == (item == opt.AI)
            assert (
                not {"grant_gen", "processor_grant_gen", "era", "base_gen", "private_key"}
                & d.keys()
            )
            record = copy.deepcopy(approvals.load_record(row.approval_id, root=choices.root))
            record["what"]["guard_consent"]["asked_scopes"] = [opt.SAFETY, opt.AI]
            with pytest.raises(MeshRefusal):
                consent_op.disclosure(record)
            path = f"/v1/desktop/approvals/{row.approval_id}"
            if skip and item == opt.SAFETY:
                res = await client.post(path + "/deny")
                assert res.status_code == 200
                continue
            ack = {
                "operation": "guard_consent",
                "request_digest": typed["request_digest"],
                "disclosure_digest": typed["disclosure_digest"],
            }
            assert (
                await client.post(
                    path + "/approve-operation", json={**ack, "disclosure_digest": desktop.ZERO}
                )
            ).status_code != 200
            res = await client.post(path + "/approve-operation", json=ack)
            assert res.status_code == 200 and res.json()["result"]["applied"]["ok"], res.text
        assert len(srv.grants) == 3 - skip
        assert choices.settings(TENANT).prompt is None
