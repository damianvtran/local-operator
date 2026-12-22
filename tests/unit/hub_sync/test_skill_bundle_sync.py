"""The bundle carrier through the SYNC paths: install, check, apply, publish.

The core carrier (format, validation, storage) is exercised by
``test_skill_bundle``; ``test_skill_bundle_integration`` pins storage/adapters.
This file pins the SERVICE integration the desktop route and the CLI drive:
a bundle install verifies the archive before parsing, a public install refuses
without the publisher/hash confirmation, the check classifies tree hashes, an
apply is fast-forward-only, and a publication uploads before it publishes with
a durable upload record.

Everything runs against an isolated config root and a fake credentialed client,
so every assertion reads a PERSISTED effect or the exact wire answer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from local_operator.config import ConfigManager
from local_operator.hub_sync import check as chk
from local_operator.hub_sync import provenance as prov
from local_operator.hub_sync import service as svc
from local_operator.hub_sync.identity import LinkError
from local_operator.hub_sync.skill_bundle import build_bundle, tree_hash_of
from local_operator.providers.radient_credentials import configured_radient_base_url

HUB_ID = "00000000-0000-4000-8000-000000000001"
NAME = "pdf-forms"
PUBLISHER = {"account_id": "acct-9", "name": "Ada"}


def _authored(root: Path, *, body: str = "# Body\n") -> Path:
    source = root / "skills" / NAME
    source.mkdir(parents=True, exist_ok=True)
    (source / "SKILL.md").write_text(
        "---\n" f"name: {NAME}\n" "description: Fill and validate PDF forms.\n" "---\n\n" + body,
        encoding="utf-8",
    )
    references = source / "references"
    references.mkdir(exist_ok=True)
    (references / "guide.md").write_text("alpha\n" * 20, encoding="utf-8")
    return source


def _manifest_document(
    built: Any,
    *,
    with_publisher: bool = True,
    visibility: str = "public",
    tenant_id: str | None = None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "document_version": 1,
        "id": HUB_ID,
        "name": built.name,
        "description": built.description,
        "bundle": built.bundle.to_json(),
        "visibility": visibility,
        "tenant_id": tenant_id,
        "revision": '"hub-rev-1"',
        "content_revision": 1,
        "sync_contract": {"revision_cas": 1, "skills": 1, "skill_bundles": 1},
    }
    if with_publisher:
        document["published_by"] = dict(PUBLISHER)
    return document


class RemoteBundle:
    """The fetch + download seam for ONE bundle row (and a publish seam)."""

    def __init__(
        self,
        base: str,
        document: dict[str, Any],
        data: bytes,
        *,
        contract: dict[str, Any] | None = None,
        probe_error: BaseException | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base
        self.api_key = api_key
        self.document = document
        self.data = data
        self.downloads: list[str] = []
        self.bearers: list[bool] = []
        self.uploads: list[bytes] = []
        self.published: list[dict[str, Any]] = []
        self.upload_error: BaseException | None = None
        self.contract = (
            contract
            if contract is not None
            else {"revision_cas": 1, "skills": 1, "skill_bundles": 1}
        )
        self.probe_error = probe_error
        self.probe_calls = 0

    # -- reads -----------------------------------------------------------------
    def get_skill(self, skill_id: str, **_kw: Any) -> dict[str, Any]:
        return dict(self.document)

    def download_skill_bundle(
        self, skill_id: str, *, dest: Any = None, bearer: bool = True, **_kw: Any
    ) -> Any:
        # A REAL client raises on ``require_api_key`` when it holds no key; the
        # fake mirrors that so a caller that forgot to thread the scope fails
        # exactly where the anonymous public pull failed on a real E2E.
        self.bearers.append(bearer)
        if bearer and self.api_key is None:
            raise RuntimeError("Radient API key is required for this operation")
        self.downloads.append(skill_id)
        if dest is not None:
            dest.write(self.data)
        return SimpleNamespace(data=None, not_modified=False, etag=None, server_hash=None)

    def probe_skill_capabilities(self, **_kw: Any) -> dict[str, Any]:
        self.probe_calls += 1
        if self.probe_error is not None:
            raise self.probe_error
        return dict(self.contract)

    # -- publication -----------------------------------------------------------
    def upload_skill_bundle(self, data: bytes, **_kw: Any) -> dict[str, Any]:
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append(bytes(data))
        # A real server re-hashes the streamed bytes; the fake must answer for
        # the bytes it was GIVEN, never for whatever document it happens to hold.
        digest = hashlib.sha256(bytes(data)).hexdigest()
        return {"hash": digest, "size": len(data)}

    def publish_skill_document(self, document: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        self.published.append(dict(document))
        return {
            "accepted_document": {**document, "id": HUB_ID},
            "revision": '"hub-rev-2"',
            "content_revision": 2,
            "operation_id": "op-bundle-publish",
            "sync_contract": {"revision_cas": 1, "skills": 1, "skill_bundles": 1},
        }


def _ctx(root: Path, client: Any) -> svc.HubSyncContext:
    manager = ConfigManager(root)
    return svc.HubSyncContext(
        config_dir=root,
        config_manager=manager,
        client_for_tenant=lambda _tenant: client,
    )


def _rig(
    tmp_path: Path,
    *,
    publisher: bool = True,
    visibility: str = "public",
    tenant_id: str | None = None,
) -> tuple[Path, str, Any, RemoteBundle]:
    root = tmp_path / ".local-operator"
    source = _authored(tmp_path)
    built = build_bundle(source)
    base = configured_radient_base_url(ConfigManager(root))
    remote = RemoteBundle(
        base,
        _manifest_document(
            built, with_publisher=publisher, visibility=visibility, tenant_id=tenant_id
        ),
        built.data,
        # An ORG client is signed in; the anonymous arm is the public one.
        api_key="test-key" if visibility == "org" else None,
    )
    return root, base, built, remote


def _install(ctx: svc.HubSyncContext, base: str, **fields: Any) -> dict[str, Any]:
    return svc.install_skill(
        ctx,
        hub_source=base,
        hub_id=HUB_ID,
        visibility="public",
        tenant_id=None,
        alias=NAME,
        **fields,
    )


# -- install -------------------------------------------------------------------------


def test_install_downloads_verifies_extracts_and_writes_the_baseline(tmp_path: Path) -> None:
    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)

    result = _install(ctx, base, confirm=True)

    destination = root / "skills" / NAME
    assert (destination / "SKILL.md").is_file()
    assert (destination / "references" / "guide.md").is_file()
    # The installed tree's identity is the MANIFEST's tree hash, recomputed from
    # the bytes on disk -- not the archive hash.
    assert tree_hash_of(destination) == built.tree_hash
    assert remote.downloads == [HUB_ID]
    # A PUBLIC row is readable anonymously: the download must not demand a key
    # from the anonymous client (the real E2E failure this pins).
    assert remote.bearers == [False]
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None
    assert "bundle" in record.fields
    assert record.fingerprint == built.tree_hash
    assert record.content_state == "present"
    # The download staging directory is private and removed on success.
    downloads = root / "hub" / "downloads"
    assert not downloads.exists() or list(downloads.iterdir()) == []
    # The confirmation's named fact travels in the answer.
    assert result["reports"][0]["publisher"] == {"id": PUBLISHER["account_id"], "name": "Ada"}


def test_install_refuses_a_tampered_archive_and_writes_nothing(tmp_path: Path) -> None:
    root, base, built, remote = _rig(tmp_path)
    tampered = bytearray(built.data)
    tampered[len(tampered) // 2] ^= 0xFF
    remote.data = bytes(tampered)
    ctx = _ctx(root, remote)

    with pytest.raises(LinkError) as caught:
        _install(ctx, base, confirm=True)

    assert caught.value.code == "bundle-hash-mismatch"
    assert not (root / "skills" / NAME).exists()
    assert [r for r in prov.iter_baselines(root) if r.kind == "skill"] == []


def test_install_requires_a_named_publisher(tmp_path: Path) -> None:
    root, base, _built, remote = _rig(tmp_path, publisher=False)
    ctx = _ctx(root, remote)

    with pytest.raises(LinkError) as caught:
        _install(ctx, base, confirm=True)

    # D5: refused BEFORE any prompt, with a next action on the publisher's side.
    assert caught.value.code == "bundle-publisher-unnamed"
    assert "republish" in str(caught.value)
    assert not (root / "skills" / NAME).exists()
    assert remote.downloads == []


def test_install_refuses_without_confirmation_when_the_row_names_a_publisher(
    tmp_path: Path,
) -> None:
    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)

    with pytest.raises(LinkError) as caught:
        _install(ctx, base)

    assert caught.value.code == "bundle-confirmation-required"
    assert remote.downloads == []


def test_install_confirmation_must_match_the_hash(tmp_path: Path) -> None:
    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)

    with pytest.raises(LinkError) as caught:
        _install(
            ctx,
            base,
            confirm_publisher_id=PUBLISHER["account_id"],
            confirm_bundle_hash="0" * 64,
        )

    assert caught.value.code == "bundle-confirmation-mismatch"
    assert not (root / "skills" / NAME).exists()
    assert built.bundle.hash == remote.document["bundle"]["hash"]


def test_install_dry_run_reports_the_summary_and_writes_nothing(tmp_path: Path) -> None:
    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)

    result = _install(ctx, base, dry_run=True)

    assert result["dry_run"] is True
    assert result["bundle"]["bundle"]["hash"] == built.bundle.hash
    assert result["publisher"] == {"id": PUBLISHER["account_id"], "name": "Ada"}
    assert not (root / "skills" / NAME).exists()
    assert remote.downloads == []


# -- check + apply -------------------------------------------------------------------


def _check(root: Path, remote: RemoteBundle) -> list[chk.ItemCheck]:
    return chk.check_hub_skills(config_dir=root, client_for_tenant=lambda _t: remote)


def _install_then_republish(tmp_path: Path) -> tuple[Path, str, Any, RemoteBundle, Any]:
    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    _install(ctx, base, confirm=True)
    record = [r for r in prov.iter_baselines(root) if r.kind == "skill"][0]
    return root, base, built, remote, record


def test_check_classifies_a_newer_remote_as_available_and_apply_fast_forwards(
    tmp_path: Path,
) -> None:
    root, base, built, remote, _record = _install_then_republish(tmp_path)
    # Republish: a new tree (same SKILL.md, different reference body).
    newer = build_bundle(_authored(tmp_path, body="# Second version\n"))
    remote.document = _manifest_document(newer)
    remote.data = newer.data
    ctx = _ctx(root, remote)

    checks = _check(root, remote)
    assert len(checks) == 1
    assert checks[0].classification is not None
    assert checks[0].classification.state == "remote-only"
    assert checks[0].remote_fp == newer.tree_hash

    report = svc.apply_one(ctx, checks[0], auto=False)
    assert report.outcome == "merged"
    assert report.applied is True
    assert tree_hash_of(root / "skills" / NAME) == newer.tree_hash
    record = prov.read_baseline(root, "skill", report.local_id)
    assert record is not None
    assert record.fingerprint == newer.tree_hash


def test_a_local_edit_is_kept_and_never_overwritten(tmp_path: Path) -> None:
    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    edited = root / "skills" / NAME / "references" / "guide.md"
    edited.write_text("locally edited\n", encoding="utf-8")
    newer = build_bundle(_authored(tmp_path, body="# Second version\n"))
    remote.document = _manifest_document(newer)
    remote.data = newer.data
    ctx = _ctx(root, remote)

    checks = _check(root, remote)
    assert checks[0].classification is not None
    assert checks[0].classification.state == "both-changed"

    report = svc.apply_one(ctx, checks[0], auto=False)
    assert report.outcome != "merged"
    assert report.error_class == "bundle-conflict"
    assert edited.read_text(encoding="utf-8") == "locally edited\n"


def test_a_local_only_edit_is_up_to_date_on_the_pull_side(tmp_path: Path) -> None:
    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    edited = root / "skills" / NAME / "references" / "guide.md"
    edited.write_text("locally edited\n", encoding="utf-8")
    ctx = _ctx(root, remote)

    checks = _check(root, remote)
    assert checks[0].classification is not None
    assert checks[0].classification.state == "local-only"
    assert checks[0].verdict == "up-to-date"

    report = svc.apply_one(ctx, checks[0], auto=False)
    assert report.outcome in ("unchanged", "up-to-date")
    assert edited.read_text(encoding="utf-8") == "locally edited\n"


# -- publication ---------------------------------------------------------------------


def _published_rig(tmp_path: Path) -> tuple[Path, str, Any, RemoteBundle]:
    """A rig whose AUTHORED source is the discovery root's own skill directory.

    ``default_skill_roots`` includes ``<config>/skills``, which is also the
    managed root: publishing an already-installed skill is the ADOPT path, and
    that is exactly what this rig exercises.
    """

    root = tmp_path / ".local-operator"
    source = _authored(root)
    built = build_bundle(source)
    base = configured_radient_base_url(ConfigManager(root))
    return root, base, built, RemoteBundle(base, _manifest_document(built), built.data)


def _preview(ctx: svc.HubSyncContext, *, form: str = "bundle") -> dict[str, Any]:
    return svc.preview_skill_publication(
        ctx,
        source_skill=NAME,
        local_alias=NAME,
        visibility="public",
        tenant_id=None,
        subscribe=True,
        auto_push=False,
        confirm_public_egress=False,
        form=form,
    )


def test_publish_uploads_then_publishes_and_materializes_the_link(tmp_path: Path) -> None:
    root, base, built, client = _published_rig(tmp_path)
    ctx = _ctx(root, client)
    svc.record_server_capabilities(
        ctx, {"revision_cas": 1, "skills": 1, "skill_bundles": 1}, source=base
    )

    preview = _preview(ctx)
    assert preview["form"] == "bundle"
    assert preview["bundle"]["file_count"] == built.file_count
    assert preview.get("reason") is None

    result = svc.publish_skill(
        ctx,
        source_skill=NAME,
        local_alias=NAME,
        visibility="public",
        tenant_id=None,
        subscribe=True,
        auto_push=False,
        confirm_public_egress=False,
        preview_receipt=preview["preview_receipt"],
        form="bundle",
    )

    assert len(client.uploads) == 1
    assert len(client.published) == 1
    assert "bundle" in client.published[0]
    link = result["link"]
    record = prov.read_baseline(root, "skill", link["local_id"])
    assert record is not None
    assert "bundle" in record.fields
    assert record.fingerprint == built.tree_hash
    assert tree_hash_of(root / "skills" / NAME) == built.tree_hash


def test_a_failed_upload_publishes_nothing(tmp_path: Path) -> None:
    from local_operator.clients._http import APIError

    root, base, built, client = _published_rig(tmp_path)
    client.upload_error = APIError("storage down", status_code=503)
    ctx = _ctx(root, client)
    svc.record_server_capabilities(
        ctx, {"revision_cas": 1, "skills": 1, "skill_bundles": 1}, source=base
    )
    preview = _preview(ctx)

    with pytest.raises(LinkError):
        svc.publish_skill(
            ctx,
            source_skill=NAME,
            local_alias=NAME,
            visibility="public",
            tenant_id=None,
            subscribe=True,
            auto_push=False,
            confirm_public_egress=False,
            preview_receipt=preview["preview_receipt"],
            form="bundle",
        )

    assert client.published == []
    assert [r for r in prov.iter_baselines(root) if r.kind == "skill"] == []


def test_a_retry_after_the_accepted_publish_does_not_upload_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, base, built, client = _published_rig(tmp_path)
    ctx = _ctx(root, client)
    svc.record_server_capabilities(
        ctx, {"revision_cas": 1, "skills": 1, "skill_bundles": 1}, source=base
    )
    preview = _preview(ctx)
    receipt = preview["preview_receipt"]

    # Crash AFTER the hub accepted the row (the local link never materialized):
    # the receipt keeps the accepted answer and is NOT completed, which is the
    # exact state a retry reconciles.
    real = svc._materialize_published_skill

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise LinkError("local-concurrent-edit", "simulated crash after acceptance")

    monkeypatch.setattr(svc, "_materialize_published_skill", boom)
    first = svc.publish_skill(
        ctx,
        source_skill=NAME,
        local_alias=NAME,
        visibility="public",
        tenant_id=None,
        subscribe=True,
        auto_push=False,
        confirm_public_egress=False,
        preview_receipt=receipt,
        form="bundle",
    )
    assert first["local_link_receipt"]["state"] == "pending-reconciliation"
    assert len(client.uploads) == 1
    assert len(client.published) == 1

    monkeypatch.setattr(svc, "_materialize_published_skill", real)
    second = svc.publish_skill(
        ctx,
        source_skill=NAME,
        local_alias=NAME,
        visibility="public",
        tenant_id=None,
        subscribe=True,
        auto_push=False,
        confirm_public_egress=False,
        preview_receipt=receipt,
        form="bundle",
    )

    # Reconcile, never re-publish: the blob is not re-sent and the manifest is
    # not published twice.
    assert len(client.uploads) == 1
    assert len(client.published) == 1
    assert second["link"]["local_id"]


def test_a_server_without_the_bundle_capability_is_refused_before_any_upload(
    tmp_path: Path,
) -> None:
    root, base, built, client = _published_rig(tmp_path)
    # The DEPLOYED server itself advertises no bundle carrier, so the one-shot
    # observation agrees with the recorded contract and the refusal stands.
    client.contract = {"revision_cas": 1, "skills": 1}
    ctx = _ctx(root, client)
    svc.record_server_capabilities(ctx, {"revision_cas": 1, "skills": 1}, source=base)

    preview = _preview(ctx)

    assert preview["reason"] == "bundle-unsupported-server"
    assert client.uploads == []


# -- the pre-commit upload a republish needs -------------------------------------------


def test_the_push_upload_hook_sends_the_rebuilt_archive_bytes(tmp_path: Path) -> None:
    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None and record.identity is not None

    hook = svc.bundle_upload_hook(ctx, record.identity, record)
    hook(dict(record.fields))

    assert len(remote.uploads) == 1
    # The bytes are the deterministic archive for the INSTALLED tree, and their
    # hash is exactly the manifest hash the commit will send.
    assert hashlib.sha256(remote.uploads[0]).hexdigest() == built.bundle.hash
    assert remote.uploads[0] == built.data


def test_the_push_upload_hook_refuses_a_locally_edited_tree(tmp_path: Path) -> None:
    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None and record.identity is not None
    # The check's projected document still describes the OLD tree; the managed
    # directory has moved on. Nothing may be uploaded for a tree that was not
    # the one reviewed.
    stale = dict(record.fields)
    (root / "skills" / NAME / "references" / "guide.md").write_text("edited\n", encoding="utf-8")

    hook = svc.bundle_upload_hook(ctx, record.identity, record)
    with pytest.raises(LinkError) as caught:
        hook(stale)

    assert caught.value.code == "bundle-local-changes"
    assert remote.uploads == []


# -- ``lop skills push``: the manual republish -----------------------------------------


def test_the_cli_push_uploads_the_new_archive_then_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The operator's evidence: modify a file, push, and the hub gets the new tree."""

    from local_operator import cli
    from local_operator.hub_sync.skill_bundle import bundle_manifest_from_directory
    from tests.unit.hub_sync.test_push import FakeTransport

    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None and record.identity is not None
    svc.record_server_capabilities(
        ctx, {"revision_cas": 1, "skills": 1, "skill_bundles": 1}, source=base
    )
    # Local edit -> the check's manifest for this tree is NEW.
    (root / "skills" / NAME / "references" / "guide.md").write_text("v2\n", encoding="utf-8")
    newer = bundle_manifest_from_directory(root / "skills" / NAME)
    assert newer.bundle.hash != _built.bundle.hash

    class LandingTransport(FakeTransport):
        """The hub then SERVES what it accepted: the CLI re-reads the head after a
        push to verify it holds the document that was sent."""

        async def commit(self, **kw: Any) -> Any:
            result = await super().commit(**kw)
            remote.document = {**remote.document, **dict(kw["document"])}
            return result

    transport = LandingTransport(accepted=newer.to_json())

    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync", lambda _cm: (lambda _t: remote, "ok")
    )
    monkeypatch.setattr(
        "local_operator.hub_sync.service.push_transport", lambda _ctx, _rec: (transport, None)
    )

    code = cli.skills_command(
        __import__("argparse").Namespace(skills_command="push", name=NAME, yes=True, json=True),
        root,
    )

    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err
    assert len(remote.uploads) == 1
    assert hashlib.sha256(remote.uploads[0]).hexdigest() == newer.bundle.hash
    assert transport.commit_calls[0]["document"]["bundle"]["hash"] == newer.bundle.hash
    assert transport.preview_calls == []
    assert json.loads(captured.out)["verified"] is True


class _ConditionalSkillRemote(RemoteBundle):
    """A skill client whose conditional read answers 304 (no body, so no contract).

    That is the state the live ENG-4410 bug leaves behind: the link already holds
    the row's revision, so the next skill check sends If-None-Match and receives
    no ``sync_contract`` -- a zeroed skill attestation could never heal by checking.
    """

    def get_skill(self, skill_id: str, **kw: Any) -> dict[str, Any]:
        if kw.get("if_none_match"):
            from local_operator.clients._http import NotModified

            raise NotModified(etag=str(kw["if_none_match"]))
        return super().get_skill(skill_id, **kw)


def test_the_cli_push_heals_a_clobbered_bundle_attestation_with_one_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """ENG-4410: a store clobbered to ``{revision_cas:1, skills:0, skill_bundles:0}`` pushes.

    The 304 skill check carries no contract, so the push itself must observe the
    deployed server's contract once and then proceed with the upload and commit.
    """

    from local_operator import cli
    from local_operator.hub_sync.skill_bundle import bundle_manifest_from_directory
    from tests.unit.hub_sync.test_push import FakeTransport

    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None and record.identity is not None
    # The store as the old fold left it: revision_cas attested, skill family zeroed.
    svc.record_server_capabilities(ctx, {"revision_cas": 1}, source=base)
    assert _server_sources(ctx)[base]["skill_bundles"] == 0
    conditional = _ConditionalSkillRemote(base, remote.document, remote.data)
    assert conditional.contract == {"revision_cas": 1, "skills": 1, "skill_bundles": 1}

    (root / "skills" / NAME / "references" / "guide.md").write_text("v2\n", encoding="utf-8")
    newer = bundle_manifest_from_directory(root / "skills" / NAME)

    class LandingTransport(FakeTransport):
        async def commit(self, **kw: Any) -> Any:
            result = await super().commit(**kw)
            conditional.document = {**conditional.document, **dict(kw["document"])}
            return result

    transport = LandingTransport(accepted=newer.to_json())
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync",
        lambda _cm: (lambda _t: conditional, "ok"),
    )
    monkeypatch.setattr(
        "local_operator.hub_sync.service.push_transport", lambda _ctx, _rec: (transport, None)
    )

    code = cli.skills_command(
        __import__("argparse").Namespace(skills_command="push", name=NAME, yes=True, json=True),
        root,
    )

    captured = capsys.readouterr()
    assert code == 0, captured.out + captured.err
    assert conditional.probe_calls == 1
    assert len(conditional.uploads) == 1
    assert hashlib.sha256(conditional.uploads[0]).hexdigest() == newer.bundle.hash
    assert transport.commit_calls[0]["document"]["bundle"]["hash"] == newer.bundle.hash
    assert json.loads(captured.out)["verified"] is True
    assert _server_sources(ctx)[base]["skill_bundles"] == 1


def test_the_cli_push_still_refuses_when_the_probe_has_no_bundle_carrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The single observation does not invent a carrier the deployed server lacks."""

    from local_operator import cli
    from tests.unit.hub_sync.test_push import FakeTransport

    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None and record.identity is not None
    svc.record_server_capabilities(ctx, {"revision_cas": 1}, source=base)
    conditional = _ConditionalSkillRemote(
        base, remote.document, remote.data, contract={"revision_cas": 1, "skills": 1}
    )
    (root / "skills" / NAME / "references" / "guide.md").write_text("v2\n", encoding="utf-8")
    transport = FakeTransport()
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync",
        lambda _cm: (lambda _t: conditional, "ok"),
    )
    monkeypatch.setattr(
        "local_operator.hub_sync.service.push_transport", lambda _ctx, _rec: (transport, None)
    )

    code = cli.skills_command(
        __import__("argparse").Namespace(skills_command="push", name=NAME, yes=True, json=True),
        root,
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["code"] == "bundle-unsupported-server"
    assert conditional.probe_calls == 1
    assert conditional.uploads == []
    assert transport.commit_calls == []
    assert _server_sources(ctx)[base]["skill_bundles"] == 0


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_org_push_explains_legacy_hold_without_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    json_output: bool,
) -> None:
    from local_operator import cli
    from local_operator.hub_sync.outbox import Outbox
    from tests.unit.hub_sync.test_push import FakeTransport

    root, base, _built, remote = _rig(tmp_path, visibility="org", tenant_id="org-1")
    ctx = _ctx(root, remote)
    result = svc.install_skill(
        ctx, hub_source=base, hub_id=HUB_ID, visibility="org", tenant_id="org-1", alias=NAME
    )
    local_id = result["link"]["local_id"]
    Outbox(root).enqueue(
        operation_id=f"push-skill-{local_id}",
        kind="skill",
        local_id=local_id,
        direction="push",
        generation=1,
    )
    svc.record_server_capabilities(
        ctx, {"revision_cas": 1, "skills": 1, "skill_bundles": 1}, source=base
    )
    (root / "skills" / NAME / "references" / "guide.md").write_text("v2\n", encoding="utf-8")
    transport = FakeTransport()
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync", lambda _cm: (lambda _t: remote, "ok")
    )
    monkeypatch.setattr(
        "local_operator.hub_sync.service.push_transport", lambda _ctx, _rec: (transport, None)
    )
    code = cli.skills_command(
        __import__("argparse").Namespace(
            skills_command="push", name=NAME, yes=True, json=json_output
        ),
        root,
    )
    output = capsys.readouterr().out
    assert code == 1 and "legacy-reconciliation-required" in output
    assert "guide://extensions" in output
    if json_output:
        assert json.loads(output)["recovery_guide"] == "guide://extensions"
    assert not transport.preview_calls and not transport.commit_calls and not remote.uploads


# -- the one-shot capability observation a fresh machine needs --------------------------


def _server_sources(ctx: svc.HubSyncContext) -> dict[str, Any]:
    return dict((ctx.store().load().get("server") or {}).get("sources") or {})


def test_a_fresh_store_observes_the_bundle_capability_for_the_preview(tmp_path: Path) -> None:
    root, base, _built, client = _published_rig(tmp_path)
    ctx = _ctx(root, client)
    assert _server_sources(ctx) == {}

    preview = _preview(ctx)

    assert client.probe_calls == 1
    assert preview["reason"] is None
    assert preview["can_confirm"] is True
    # Observation is persisted PER SOURCE, exactly as a check would record it.
    assert _server_sources(ctx)[base]["skill_bundles"] == 1


def test_a_server_without_the_carrier_is_refused_after_the_observation(
    tmp_path: Path,
) -> None:
    root, _base, _built, client = _published_rig(tmp_path)
    client.contract = {"revision_cas": 1, "skills": 1}
    ctx = _ctx(root, client)

    preview = _preview(ctx)

    assert client.probe_calls == 1
    assert preview["reason"] == "bundle-unsupported-server"
    assert client.uploads == []


def test_a_document_preview_never_probes(tmp_path: Path) -> None:
    root, _base, _built, client = _published_rig(tmp_path)
    ctx = _ctx(root, client)

    preview = _preview(ctx, form="document")

    assert client.probe_calls == 0
    assert _server_sources(ctx) == {}
    assert preview["form"] == "document"


def test_a_failed_probe_leaves_the_store_unchanged_and_refuses(tmp_path: Path) -> None:
    root, _base, _built, client = _published_rig(tmp_path)
    client.probe_error = RuntimeError("hub unreachable")
    ctx = _ctx(root, client)

    preview = _preview(ctx)

    assert client.probe_calls == 1
    assert preview["reason"] == "bundle-unsupported-server"
    assert _server_sources(ctx) == {}


def test_an_org_bundle_install_downloads_with_the_bearer(tmp_path: Path) -> None:
    root, base, built, remote = _rig(tmp_path, visibility="org", tenant_id="org-1")
    ctx = _ctx(root, remote)

    result = svc.install_skill(
        ctx,
        hub_source=base,
        hub_id=HUB_ID,
        visibility="org",
        tenant_id="org-1",
        alias=NAME,
    )

    # Org rows need the signed-in client, and the org role gate replaces the
    # public publisher confirmation.
    assert remote.bearers == [True]
    assert tree_hash_of(root / "skills" / NAME) == built.tree_hash
    assert result["link"]["local_id"]


# -- consent for a link that already exists (subscribe/unpull) --------------------------


def test_a_subscribed_link_still_requires_the_public_confirmation(tmp_path: Path) -> None:
    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    svc.subscribe_skill(
        ctx,
        hub_source=base,
        hub_id=HUB_ID,
        visibility="public",
        tenant_id=None,
        alias=NAME,
    )

    with pytest.raises(LinkError) as caught:
        _install(ctx, base)

    # The link's consent covers UPDATES of installed content, never the first
    # installation of bytes (subscribe -> pull with no confirm was the bypass).
    assert caught.value.code == "bundle-confirmation-required"
    assert not (root / "skills" / NAME).exists()
    assert remote.downloads == []


def test_an_unpulled_link_still_requires_the_public_confirmation(tmp_path: Path) -> None:
    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    link_id = result["link"]["link_id"]
    svc.unpull_skill(ctx, link_id=link_id)

    with pytest.raises(LinkError) as caught:
        _install(ctx, base)

    assert caught.value.code == "bundle-confirmation-required"
    assert not (root / "skills" / NAME).exists()


def test_the_exact_confirmation_installs_and_pins_the_publisher(tmp_path: Path) -> None:
    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)

    result = _install(
        ctx,
        base,
        confirm_publisher_id=PUBLISHER["account_id"],
        confirm_bundle_hash=built.bundle.hash,
    )

    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None
    assert record.bundle_confirmation == {
        "publisher_id": PUBLISHER["account_id"],
        "publisher_name": "Ada",
        "archive_hash": built.bundle.hash,
    }
    assert tree_hash_of(root / "skills" / NAME) == built.tree_hash


def test_a_wrong_confirmation_value_refuses_and_writes_nothing(tmp_path: Path) -> None:
    root, base, built, _remote = _rig(tmp_path)
    ctx = _ctx(root, _remote)

    for publisher, digest in (
        ("someone-else", built.bundle.hash),
        (PUBLISHER["account_id"], "0" * 64),
    ):
        with pytest.raises(LinkError) as caught:
            _install(
                ctx,
                base,
                confirm_publisher_id=publisher,
                confirm_bundle_hash=digest,
            )
        assert caught.value.code == "bundle-confirmation-mismatch"
    assert not (root / "skills" / NAME).exists()


# -- the publisher pin on update -------------------------------------------------------


def _edit_local(root: Path) -> None:
    (root / "skills" / NAME / "references" / "guide.md").write_text(
        "locally edited\n", encoding="utf-8"
    )


def test_an_update_from_the_same_publisher_applies(tmp_path: Path) -> None:
    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    newer = build_bundle(_authored(tmp_path, body="# Second version\n"))
    remote.document = _manifest_document(newer)
    remote.data = newer.data
    ctx = _ctx(root, remote)

    checks = _check(root, remote)
    assert checks[0].publisher == {"id": PUBLISHER["account_id"], "name": "Ada"}
    report = svc.apply_one(ctx, checks[0], auto=False)

    assert report.outcome == "merged"
    assert tree_hash_of(root / "skills" / NAME) == newer.tree_hash


def test_an_update_from_a_different_publisher_is_refused(tmp_path: Path) -> None:
    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    newer = build_bundle(_authored(tmp_path, body="# Second version\n"))
    document = _manifest_document(newer)
    document["published_by"] = {"account_id": "acct-other", "name": "Mallory"}
    remote.document = document
    remote.data = newer.data
    ctx = _ctx(root, remote)

    checks = _check(root, remote)
    report = svc.apply_one(ctx, checks[0], auto=False)

    assert report.outcome == "needs-review"
    assert report.error_class == "bundle-publisher-changed"
    assert tree_hash_of(root / "skills" / NAME) == _built.tree_hash


# -- a deleted entrypoint is a local change --------------------------------------------


def test_a_deleted_entrypoint_is_a_local_change_not_unavailable(tmp_path: Path) -> None:
    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    (root / "skills" / NAME / "SKILL.md").unlink()

    checks = _check(root, remote)

    assert len(checks) == 1
    assert checks[0].verdict != "unavailable"
    assert checks[0].classification is not None
    assert checks[0].classification.state == "local-only"
    # The local tree hash moved; the baseline still names the skill.
    assert checks[0].local is not None
    assert checks[0].local["name"] == NAME


def test_an_unchanged_snapshot_does_not_build_the_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from local_operator.hub_sync import skill_bundle_storage

    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)

    def boom(_path: Path) -> Any:
        raise AssertionError("an unchanged bundle must not be re-compressed")

    monkeypatch.setattr(skill_bundle_storage, "bundle_manifest_from_directory", boom)

    snapshot = skill_bundle_storage.ManagedBundleStorage(root).snapshot(result["link"]["local_id"])
    assert snapshot.fingerprint == _built.tree_hash
    assert snapshot.manifest.name == NAME


# -- preview facts and wording ---------------------------------------------------------


def test_a_bundle_preview_summarizes_the_file_list_and_states_the_review(
    tmp_path: Path,
) -> None:
    root, base, built, client = _published_rig(tmp_path)
    # Eleven references -> ten shown, one summarized.
    for index in range(9):
        (root / "skills" / NAME / f"asset-{index}.txt").write_text("x\n", encoding="utf-8")
    built = build_bundle(root / "skills" / NAME)
    client.document = _manifest_document(built)
    ctx = _ctx(root, client)
    svc.record_server_capabilities(
        ctx, {"revision_cas": 1, "skills": 1, "skill_bundles": 1}, source=base
    )

    preview = _preview(ctx)

    assert len(preview["bundle"]["files"]) == 10
    assert preview["bundle"]["files_more"] == 1
    assert any("generalizer" in note for note in preview["notes"])
    assert any("never runs code" in note for note in preview["notes"])


def test_a_document_publish_of_a_layout_error_does_not_suggest_bundle(tmp_path: Path) -> None:
    root = tmp_path / ".local-operator"
    source = _authored(root)
    (source / "SKILL.md").unlink()  # a LAYOUT error, not a file/bound refusal
    built = build_bundle(_authored(tmp_path))
    base = configured_radient_base_url(ConfigManager(root))
    ctx = _ctx(root, RemoteBundle(base, _manifest_document(built), built.data))

    with pytest.raises(LinkError) as caught:
        _preview(ctx, form="document")

    assert "--bundle" not in str(caught.value)


# -- CLI presentation: a query, safe text, consistent labels ---------------------------


def _cli_pull(monkeypatch: pytest.MonkeyPatch, root: Path, remote: Any, **overrides: Any) -> Any:
    from local_operator import cli

    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync", lambda _cm: (lambda _t: remote, "ok")
    )
    fields: dict[str, Any] = {
        "skills_command": "pull",
        "hub_id": HUB_ID,
        "public": True,
        "org": None,
        "alias": NAME,
        "no_subscribe": False,
        "confirm_publisher": None,
        "confirm_hash": None,
        "yes": False,
        "json": True,
    }
    fields.update(overrides)
    return cli.skills_command(__import__("argparse").Namespace(**fields), root)


def test_a_pull_query_prints_the_facts_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D2: without a confirmation the JSON pull is a QUERY, not an error."""

    root, _base, built, remote = _rig(tmp_path)

    code = _cli_pull(monkeypatch, root, remote)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["confirmation_required"] is True
    assert payload["publisher"] == {"id": PUBLISHER["account_id"], "name": "Ada"}
    assert payload["bundle"]["bundle"]["hash"] == built.bundle.hash
    assert not (root / "skills" / NAME).exists()


def test_hostile_publisher_text_cannot_repaint_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D1: remote-derived labels are stripped of control sequences before printing."""

    root, _base, _built, remote = _rig(tmp_path)
    remote.document["published_by"] = {
        "account_id": "acct\x1b[2K\rfake",
        "name": "Eve\x1b[31m",
    }

    _cli_pull(monkeypatch, root, remote, json=False)

    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "\r" not in out
    # The printable spelling survives; only the control sequence is removed.
    assert "fake" in out and "Eve" in out


def test_pull_output_uses_the_agreed_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D7: archive identity and content identity are labelled differently."""

    root, _base, _built, remote = _rig(tmp_path)

    _cli_pull(monkeypatch, root, remote, json=False)

    out = capsys.readouterr().out
    assert "archive sha256:" in out
    assert "tree hash:" in out
    assert "bytes packed /" in out


def test_a_binary_document_source_names_the_bundle_alternative(tmp_path: Path) -> None:
    root = tmp_path / ".local-operator"
    source = _authored(root)
    # Under an ALLOWED root: the refusal is the BINARY content, not the path --
    # only a content refusal has a carrier alternative to suggest.
    (source / "references" / "asset.bin").write_bytes(b"\xff\x00\xfe")
    built = build_bundle(_authored(tmp_path))
    base = configured_radient_base_url(ConfigManager(root))
    ctx = _ctx(root, RemoteBundle(base, _manifest_document(built), built.data))

    with pytest.raises(LinkError) as caught:
        _preview(ctx, form="document")

    assert "--bundle" in str(caught.value)


def test_a_client_without_the_bearer_parameter_falls_back_once(tmp_path: Path) -> None:
    """The compatibility fallback stays, but it is only for an OLD signature.

    The primary call always carries the link's decision (``False`` for a public
    row); a client that does not accept the keyword is called again without it.
    """

    class OldClient(RemoteBundle):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls: list[bool] = []

        def download_skill_bundle(self, skill_id: str, *, dest: Any = None, **kwargs: Any) -> Any:
            if "bearer" in kwargs:
                self.calls.append(kwargs["bearer"])
                raise TypeError("download_skill_bundle() got an unexpected keyword 'bearer'")
            self.calls.append(False)
            if dest is not None:
                dest.write(self.data)
                return SimpleNamespace(data=None, not_modified=False, etag=None, server_hash=None)
            return SimpleNamespace(data=self.data, not_modified=False, etag=None, server_hash=None)

    root, base, built, _remote = _rig(tmp_path)
    client = OldClient(base, _manifest_document(built), built.data)
    ctx = _ctx(root, client)

    result = _install(ctx, base, confirm=True)

    assert client.calls == [False, False]
    assert tree_hash_of(root / "skills" / NAME) == built.tree_hash
    assert result["link"]["name"] == NAME


def test_a_document_baseline_facing_a_bundle_row_refuses_as_a_form_change(
    tmp_path: Path,
) -> None:
    from local_operator.hub_sync.skill_document import SkillDocument, SkillFile

    root, base, _built, remote, record = _install_then_republish(tmp_path)
    document = SkillDocument(
        NAME,
        "Fill and validate PDF forms.",
        (
            SkillFile(
                "SKILL.md",
                f"---\nname: {NAME}\ndescription: Fill and validate PDF forms.\n---\n\n# Body\n",
            ),
        ),
    )
    fields = document.to_json()
    prov.write_baseline(
        root,
        replace(
            record,
            fields=fields,
            fingerprint=prov.fingerprint_fields("skill", fields),
            bundle_confirmation=None,
        ),
    )
    ctx = _ctx(root, remote)

    checks = _check(root, remote)
    report = svc.apply_one(ctx, checks[0], auto=False)

    assert report.outcome == "needs-review"
    assert report.error_class == "bundle-form-changed"


# -- round 2: the pin must bind ACROSS updates -----------------------------------------


def test_the_publisher_pin_survives_the_first_update_and_still_refuses_a_swap(
    tmp_path: Path,
) -> None:
    """A pin that only protects the first update protects nothing (round-2 M3)."""

    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    ctx = _ctx(root, remote)

    newer = build_bundle(_authored(tmp_path, body="# Second version\n"))
    remote.document = _manifest_document(newer)
    remote.data = newer.data
    first = svc.apply_one(ctx, _check(root, remote)[0], auto=False)
    assert first.outcome == "merged"
    record = prov.read_baseline(root, "skill", first.local_id)
    assert record is not None
    assert record.bundle_confirmation is not None
    assert record.bundle_confirmation["publisher_id"] == PUBLISHER["account_id"]
    assert record.bundle_confirmation["archive_hash"] == newer.bundle.hash

    third = build_bundle(_authored(tmp_path, body="# Third version\n"))
    swapped = _manifest_document(third)
    swapped["published_by"] = {"account_id": "acct-other", "name": "Mallory"}
    remote.document = swapped
    remote.data = third.data
    second = svc.apply_one(ctx, _check(root, remote)[0], auto=False)

    assert second.outcome == "needs-review"
    assert second.error_class == "bundle-publisher-changed"
    assert tree_hash_of(root / "skills" / NAME) == newer.tree_hash


def test_a_reinstall_accepts_a_named_publisher_change_and_repins(tmp_path: Path) -> None:
    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    newer = build_bundle(_authored(tmp_path, body="# New owner\n"))
    document = _manifest_document(newer)
    document["published_by"] = {"account_id": "acct-other", "name": "Mallory"}
    remote.document = document
    remote.data = newer.data
    ctx = _ctx(root, remote)

    refused = svc.apply_one(ctx, _check(root, remote)[0], auto=False)
    assert refused.error_class == "bundle-publisher-changed"

    result = svc.install_skill(
        ctx,
        hub_source=base,
        hub_id=HUB_ID,
        visibility="public",
        tenant_id=None,
        alias=NAME,
        confirm_publisher_id="acct-other",
        confirm_bundle_hash=newer.bundle.hash,
        reinstall=True,
    )

    assert result["reports"][0]["outcome"] == "merged"
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None
    assert record.bundle_confirmation == {
        "publisher_id": "acct-other",
        "publisher_name": "Mallory",
        "archive_hash": newer.bundle.hash,
    }
    assert tree_hash_of(root / "skills" / NAME) == newer.tree_hash


def test_a_malformed_pin_does_not_erase_the_link(tmp_path: Path) -> None:
    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    local_id = result["link"]["local_id"]
    path = prov.baseline_path(root, "skill", local_id)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["bundle_confirmation"]["archive_hash"] = "short"
    path.write_text(json.dumps(raw), encoding="utf-8")

    record = prov.read_baseline(root, "skill", local_id)

    assert record is not None
    assert record.bundle_confirmation is None


def test_a_preview_names_the_hidden_entries_it_skips(tmp_path: Path) -> None:
    root, base, _built, client = _published_rig(tmp_path)
    source = root / "skills" / NAME
    (source / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (source / ".git").mkdir(exist_ok=True)
    built = build_bundle(source)
    client.document = _manifest_document(built)
    ctx = _ctx(root, client)
    svc.record_server_capabilities(
        ctx, {"revision_cas": 1, "skills": 1, "skill_bundles": 1}, source=base
    )

    preview = _preview(ctx)

    assert ".env" in preview["bundle"]["skipped_hidden"]
    assert any("hidden" in note for note in preview["notes"])


# -- round 2: CLI refusals happen in the right place and the right format ------------


def test_an_unnamed_publisher_is_refused_before_the_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _base, _built, remote = _rig(tmp_path)
    remote.document.pop("published_by")
    prompts: list[Any] = []
    monkeypatch.setattr("builtins.input", lambda *args: prompts.append(args) or "y")

    code = _cli_pull(monkeypatch, root, remote, json=False)

    out = capsys.readouterr().out
    assert code == 1
    assert prompts == []
    assert "bundle-publisher-unnamed" in out
    assert "republish" in out


def test_a_json_refusal_is_one_parseable_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _base, built, remote = _rig(tmp_path)

    code = _cli_pull(
        monkeypatch,
        root,
        remote,
        confirm_publisher="someone-else",
        confirm_hash=built.bundle.hash,
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["code"] == "bundle-confirmation-mismatch"
    assert payload["error"]
    assert not (root / "skills" / NAME).exists()


def test_sync_with_no_links_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from argparse import Namespace

    from local_operator import cli

    code = cli.skills_command(
        Namespace(skills_command="sync", name=None, check=False, json=False, yes=False),
        tmp_path,
    )

    assert code == 0
    assert "No linked skills." in capsys.readouterr().out


def test_status_shows_the_publisher_the_install_was_confirmed_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    from local_operator import cli

    root, base, _built, remote = _rig(tmp_path)
    _install(_ctx(root, remote), base, confirm=True)
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync",
        lambda _cm: (lambda _t: remote, "ok"),
    )

    code = cli.skills_command(Namespace(skills_command="status", json=False), root)

    out = capsys.readouterr().out
    assert code == 0
    assert "publisher:" in out
    assert PUBLISHER["account_id"] in out
    assert "confirmed archive sha256:" in out


def test_publish_refusal_names_the_executable_entry_and_the_verb(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from argparse import Namespace

    from local_operator import cli

    root = tmp_path / ".local-operator"
    source = _authored(root)
    (source / "scripts").mkdir(exist_ok=True)
    script = source / "scripts" / "run.sh"
    script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    script.chmod(0o755)

    code = cli.skills_command(
        Namespace(
            skills_command="publish",
            name=NAME,
            public=True,
            org=None,
            bundle=True,
            alias=None,
            no_subscribe=False,
            yes=False,
            json=True,
        ),
        root,
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["code"] == "bundle-executable"
    assert "chmod -x scripts/run.sh" in payload["error"]
    assert "publish again" in payload["error"]


def test_an_org_bundle_install_needs_no_publisher_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D9: the CLI must not demand a check the service does not perform."""

    root, _base, built, client = _rig(tmp_path, visibility="org", tenant_id="t1")

    code = _cli_pull(
        monkeypatch,
        root,
        client,
        public=False,
        org="t1",
        json=False,
        yes=False,
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "installed" in out
    record = [r for r in prov.iter_baselines(root) if r.kind == "skill"][0]
    assert record.bundle_confirmation is None
    assert tree_hash_of(root / "skills" / NAME) == built.tree_hash


def test_a_publish_preview_reason_is_a_sentence_not_a_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """D6 residual: the preview answer is mapped like every other refusal."""

    from argparse import Namespace

    from local_operator import cli

    root, base, _built, client = _published_rig(tmp_path)
    svc.record_server_capabilities(
        _ctx(root, client),
        {"revision_cas": 1, "skills": 1, "skill_bundles": 1},
        source=base,
    )

    code = cli.skills_command(
        Namespace(
            skills_command="publish",
            name=NAME,
            public=True,
            org=None,
            bundle=True,
            alias=None,
            no_subscribe=False,
            yes=False,
            json=False,
        ),
        root,
    )

    out = capsys.readouterr().out
    assert code == 1
    assert "cannot publish: no-credential" not in out
    assert "this machine has no hub credential" in out
    assert "lop login radient" in out


# -- round 3: org JSON, replay wording, refusals, reinstall hygiene --------------------


def test_an_org_json_pull_does_not_demand_a_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D18: the JSON query is a PUBLIC gate; an org row installs on membership."""

    root, _base, built, client = _rig(tmp_path, visibility="org", tenant_id="t1")

    code = _cli_pull(monkeypatch, root, client, public=False, org="t1", json=True, yes=False)

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert "confirmation_required" not in payload
    assert tree_hash_of(root / "skills" / NAME) == built.tree_hash


def test_a_replay_says_already_installed_and_shows_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D19: a plain pull of a linked bundle must not claim an install."""

    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    _install(ctx, base, confirm=True)
    capsys.readouterr()

    code = _cli_pull(monkeypatch, root, remote, json=False, yes=True)

    out = capsys.readouterr().out
    assert code == 0
    assert "already installed; no change" in out
    assert "installed '" not in out and "installed pdf" not in out
    assert PUBLISHER["account_id"] in out
    assert "confirmed archive sha256:" in out


def test_sync_and_status_name_the_reinstall_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """D17: the human surfaces carry the next action, not just the JSON."""

    from argparse import Namespace

    from local_operator import cli

    root, base, _built, remote, _record = _install_then_republish(tmp_path)
    newer = build_bundle(_authored(tmp_path, body="# Other owner\n"))
    document = _manifest_document(newer)
    document["published_by"] = {"account_id": "acct-other", "name": "Mallory"}
    remote.document = document
    remote.data = newer.data
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync",
        lambda _cm: (lambda _t: remote, "ok"),
    )

    code = cli.skills_command(
        Namespace(skills_command="sync", name=None, check=False, json=False, yes=True),
        root,
    )
    sync_out = capsys.readouterr().out

    # A refused item is not "synced": the command exits 1 (the push contract).
    assert code == 1
    assert "bundle-publisher-changed" in sync_out
    assert "--reinstall" in sync_out

    code = cli.skills_command(Namespace(skills_command="status", json=False), root)
    status_out = capsys.readouterr().out

    assert code == 0
    assert "--reinstall" in status_out


def test_a_push_refusal_is_json_under_json_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """r3-m4: lineage refusals answer in the mode the caller asked for."""

    from argparse import Namespace

    from local_operator import cli

    root, base, _built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    record = prov.read_baseline(root, "skill", result["link"]["local_id"])
    assert record is not None
    # ``write_baseline`` deliberately refuses to LOWER lineage for legacy
    # helpers, so the seeding branch is reached through the recorded-by fact.
    prov.write_baseline(root, replace(record, recorded_by=prov.UNKNOWN_BASELINE))
    # A DIFFERING remote keeps the check from ADOPTING the unknown baseline
    # (L == R is adopted by design), so the seeding branch is what answers.
    newer = build_bundle(_authored(tmp_path, body="# Moved\n"))
    remote.document = _manifest_document(newer)
    remote.data = newer.data
    monkeypatch.setattr(
        "local_operator.hub_sync.service.build_clients_sync",
        lambda _cm: (lambda _t: remote, "ok"),
    )

    code = cli.skills_command(
        Namespace(skills_command="push", name=NAME, yes=True, json=True), root
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["code"] == "lineage-not-clean"
    assert payload["error"]


def test_a_reinstall_refuses_an_invalid_local_tree_before_the_download(
    tmp_path: Path,
) -> None:
    """r3-m1: a local safe-mode refusal names the LOCAL copy, and fetches nothing."""

    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    local_id = result["link"]["local_id"]
    script = root / "skills" / NAME / "scripts" / "run.sh"
    script.parent.mkdir(exist_ok=True)
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o755)
    remote.downloads.clear()
    downloads_root = root / "hub" / "downloads"

    with pytest.raises(LinkError) as caught:
        svc.install_skill(
            ctx,
            hub_source=base,
            hub_id=HUB_ID,
            visibility="public",
            tenant_id=None,
            alias=NAME,
            confirm_publisher_id=PUBLISHER["account_id"],
            confirm_bundle_hash=built.bundle.hash,
            reinstall=True,
        )

    assert caught.value.code == "reinstall-local-invalid"
    assert "local copy" in str(caught.value)
    assert "publish again" not in str(caught.value)
    assert remote.downloads == []
    assert not downloads_root.exists() or not any(downloads_root.iterdir())
    assert local_id


def test_a_reinstall_clears_the_stale_outbound_receipt(tmp_path: Path) -> None:
    """r3-m5: new bytes under a new consent must not keep the old ancestry."""

    root, base, built, remote = _rig(tmp_path)
    ctx = _ctx(root, remote)
    result = _install(ctx, base, confirm=True)
    local_id = result["link"]["local_id"]
    record = prov.read_baseline(root, "skill", local_id)
    assert record is not None
    from local_operator.hub_sync.push import receipt_for

    proven = dict(record.fields)
    prov.write_baseline(
        root,
        replace(
            record,
            outbound=receipt_for(
                "skill", proven, proven, revision=record.remote_revision, operation_id=None
            ),
        ),
    )

    svc.install_skill(
        ctx,
        hub_source=base,
        hub_id=HUB_ID,
        visibility="public",
        tenant_id=None,
        alias=NAME,
        confirm_publisher_id=PUBLISHER["account_id"],
        confirm_bundle_hash=built.bundle.hash,
        reinstall=True,
    )

    refreshed = prov.read_baseline(root, "skill", local_id)
    assert refreshed is not None
    assert refreshed.outbound is not None
    # The refreshed receipt describes EXACTLY the bytes this reinstall left, so
    # the next push has a truthful ancestor instead of the old conflict.
    assert refreshed.outbound.accepted_fields == dict(refreshed.fields)
    assert refreshed.outbound.input_fingerprint == refreshed.fingerprint


def test_an_embedded_quote_in_a_publisher_name_cannot_fabricate_an_id() -> None:
    """r3-m3: the quoted display name must not be able to close its segment."""

    from local_operator import cli

    lines = cli._bundle_lines(
        {
            "file_count": 1,
            "size": 1,
            "uncompressed_size": 1,
            "hash": "a" * 64,
            "tree_hash": "b" * 64,
        },
        publisher={"id": "acct-9", "name": 'Eve") (acct-9'},
    )

    rendered = "\n".join(lines)
    assert 'Eve\\") (acct-9' in rendered
    # Exactly ONE escaped quote: the embedded one. The two segment delimiters
    # are unescaped; nothing else can close the parenthetical early.
    assert rendered.count('\\"') == 1
