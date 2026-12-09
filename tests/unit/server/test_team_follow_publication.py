"""Disposable proofs for the real ordinary editor save and its untouched legacy wire."""

import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from local_operator import definition_transaction, teams
from local_operator.config import ConfigManager
from local_operator.network import definitions, identity, store, sync
from local_operator.network.team_follow_publisher import (
    OUTBOX_FILE,
    OwnerSaveEvidence,
    TeamFollowRefused,
)
from local_operator.network.team_follow_records import (
    FollowBaseline,
    FollowImage,
    FollowScope,
    PublicationOutbox,
    canonical,
    commitment,
)
from local_operator.network.types import MemberRecord, NetworkRecord
from local_operator.network.wire import b64u, unb64u
from local_operator.server.routes import desktop_profiles
from local_operator.teams import Team, TeamEditFields, TeamMember, TeamRegistry

TEAM_ID = "team-fixed"
PATH = "/v1/desktop/teams/audit"
TOKEN = "disposable-desktop-token"


def request(**fields):
    return {"request_id": str(uuid4()), **fields}


def initialise(root: Path) -> Team:
    return TeamRegistry(root).save_team(
        Team(
            id=TEAM_ID,
            name="audit",
            created_date=datetime(2026, 1, 2, tzinfo=timezone.utc),
            description="Before",
            manager="lead",
            members=[TeamMember(role="writer", tier="hi"), TeamMember(role="reviewer")],
            label="Audit",
            instructions="Keep this brief.\n",
            project="Original project.\n",
        )
    )


@pytest_asyncio.fixture
async def api(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_OPERATOR_DESKTOP_TOKEN", TOKEN)
    monkeypatch.setenv("LOP_LANG", "en")
    app = FastAPI()
    app.state.config_manager = ConfigManager(tmp_path)
    app.include_router(desktop_profiles.router)
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://localhost",
        headers={"Authorization": f"Bearer {TOKEN}"},
    ) as client:
        yield client, tmp_path


def assert_legacy_bundle(root: Path, device_id: str) -> None:
    # The expected compact payload includes every legacy key and both full
    # briefs, plus the independently calculated digest of the unsigned body.
    body = (
        '{"agents":[],"kind":"lop.mesh.definitions.v1","origin_device":"'
        + device_id
        + '","teams":[{"created_date":"2026-01-02T00:00:00+00:00",'
        '"description":"After","id":"team-fixed","instructions":"Keep this brief.\\n",'
        '"kind":"team","manager":"lead","members":[{"count":1,"kind":"agent","role":"writer"},'
        '{"count":1,"kind":"agent","role":"reviewer"}],"name":"audit",'
        '"project":"Original project.\\n"}],"version":1,"withheld":[]}'
    ).encode()
    digest = sha256(body).hexdigest().encode()
    expected = body.replace(b',"kind":', b',"digest":"' + digest + b'","kind":', 1)
    observed = definitions.canonical(definitions.local_bundle(root)).encode()
    assert observed == expected


@pytest.mark.asyncio
async def test_flag_off_preserves_full_http_and_mesh_bytes(api, monkeypatch):
    client, root = api
    initialise(root)
    device = identity.mint(root, name="disposable")

    def not_requested(_team_id):
        raise AssertionError("the disabled save must not request any owner evidence")

    monkeypatch.setattr(
        desktop_profiles,
        "team_registry",
        lambda _: TeamRegistry(root, _follow_owner_lookup=not_requested),
    )
    response = await client.patch(PATH, json=request(description="After"))
    assert response.status_code == 200, response.text
    assert response.content == (
        b'{"status":200,"message":"Desktop session result.","result":{"id":"team-fixed",'
        b'"name":"audit","created_date":"2026-01-02T00:00:00Z","description":"After",'
        b'"manager":"lead","members":[{"role":"writer","count":1,"kind":"agent","tier":"hi"},'
        b'{"role":"reviewer","count":1,"kind":"agent"}],"label":"Audit","aliases":[],'
        b'"instructions":"Keep this brief.\\n","project":"Original project.\\n",'
        b'"model_suggestion":null}}'
    )
    assert_legacy_bundle(root, device.device_id)
    assert {p.name for p in (root / "teams" / TEAM_ID).iterdir()} == {
        "team.yml",
        "instructions.md",
        "project.md",
    }
    assert not list(root.rglob("*follow*"))


@pytest.mark.asyncio
async def test_flag_off_preserves_legacy_brief_encoding(api):
    client, root = api
    initialise(root)
    briefs = {"instructions": "\ufeffLegacy instructions.\n", "project": "\ufeffLegacy project.\n"}
    response = await client.patch(PATH, json=request(**briefs))
    assert response.status_code == 200, response.text
    for field, text in briefs.items():
        assert response.json()["result"][field] == text
        written = text.replace("\n", os.linesep).encode("utf-8")
        assert (root / "teams" / TEAM_ID / f"{field}.md").read_bytes() == written
    assert not list(root.rglob("*follow*"))


@pytest.fixture
def managed(tmp_path, monkeypatch):
    team = initialise(tmp_path)
    device = identity.mint(tmp_path, name="disposable-head")
    record = NetworkRecord(
        network_id=store.new_network_id(),
        name="disposable-network",
        self_device_id=device.device_id,
        members=[MemberRecord(device_id=device.device_id, public_key=device.public_key)],
    )
    store.save(record, tmp_path)
    scope = FollowScope(
        network_id=record.network_id,
        trust_incarnation="fixture-incarnation",
        team_id=team.id,
        head_device_id=device.device_id,
        head_public_key=device.public_key,
        head_key_epoch="fixture-key-epoch",
    )
    closure = {role: commitment(role) for role in ("lead", "writer", "reviewer")}
    baseline = FollowBaseline(
        scope=scope,
        seed_receipt=commitment("fixture-authoritative-owner-create"),
        image=FollowImage(
            team=team.model_dump(mode="json"),
            dependencies=closure,
            policy_commitment=commitment("fixture-effective-policy"),
        ),
    )
    proof = OwnerSaveEvidence(
        scope=scope,
        baseline=baseline,
        seed_signature=b64u(device.sign(baseline.signing_bytes())),
        dependencies=closure,
        policy_commitment=baseline.image.policy_commitment,
    )
    outbox_path = tmp_path / "teams" / TEAM_ID / OUTBOX_FILE
    empty = PublicationOutbox(baseline_id=baseline.predecessor_id(), publications=[])
    outbox_path.write_bytes(canonical(empty.model_dump(mode="json")))
    monkeypatch.setattr(teams, "_TEAM_FOLLOW_PUBLICATION_ENABLED", True)
    return device, proof, outbox_path


def install_lookup(monkeypatch, proof):
    def lookup(request: Request) -> TeamRegistry:
        return TeamRegistry(request.app.state.config_manager.config_dir, _follow_owner_lookup=proof)

    monkeypatch.setattr(desktop_profiles, "team_registry", lookup)


@pytest.mark.asyncio
async def test_ordinary_http_save_publishes_exact_successors(api, managed, monkeypatch):
    client, root = api
    device, proof, path = managed
    source = {"proof": proof}
    install_lookup(monkeypatch, lambda wanted: source["proof"] if wanted == TEAM_ID else None)
    tag = (await client.get(PATH)).json()["result"]["definition_revision"]
    updated = await client.patch(
        PATH,
        json=request(
            expected_definition_revision=tag,
            description="One",
            instructions="Full α brief\n\n  trailing space \n",
            project="",
            members=[{"role": "writer", "tier": "hi"}],
        ),
    )
    assert updated.status_code == 200, updated.text
    first = PublicationOutbox.model_validate_json(path.read_bytes()).publications[0]
    assert first.publication.predecessor_id == proof.baseline.predecessor_id()
    assert first.publication.before_commitment == proof.baseline.image.digest()
    assert first.after.team == updated.json()["result"]
    assert first.after.team["instructions"] == "Full α brief\n\n  trailing space \n"
    assert first.after.team["project"] == ""
    assert first.after.dependencies == {k: proof.dependencies[k] for k in ("lead", "writer")}
    assert first.after.policy_commitment == proof.policy_commitment

    source["proof"] = replace(proof, dependencies=first.after.dependencies)
    before = path.read_bytes()
    stale = await client.patch(
        PATH, json=request(description="Stale", expected_definition_revision=tag)
    )
    assert stale.status_code == 409 and path.read_bytes() == before, stale.text
    second = await client.patch(PATH, json=request(project="Second project.\n"))
    assert second.status_code == 200, second.text
    result = PublicationOutbox.model_validate_json(path.read_bytes())
    assert len(result.publications) == 2
    next_record = result.publications[1]
    assert next_record.publication.predecessor_id == first.publication.publication_id()
    assert next_record.publication.before_commitment == first.after.digest()
    key = Ed25519PublicKey.from_public_bytes(device.public_key_bytes)
    for sequence, entry in enumerate(result.publications, 1):
        assert entry.publication.scope == proof.scope
        assert entry.publication.sequence == sequence
        assert entry.publication.after_commitment == entry.after.digest()
        key.verify(unb64u(entry.signature), entry.publication.signing_bytes())
    current = TeamRegistry(root).get_team(TEAM_ID)
    assert current is not None and current.model_dump(mode="json") == next_record.after.team
    before = path.read_bytes()
    noop = await client.patch(PATH, json=request(project="Second project.\n"))
    assert noop.status_code == 200 and path.read_bytes() == before, noop.text


@pytest.mark.parametrize("brief", ["instructions", "project"])
@pytest.mark.parametrize(
    "unsupported", ["\ufeffBOM-prefixed\n", "Two\r\nlines\r\n"], ids=["bom", "crlf"]
)
@pytest.mark.asyncio
async def test_managed_briefs_must_round_trip_through_the_real_reader(
    api, managed, monkeypatch, brief, unsupported
):
    client, root = api
    _, proof, path = managed
    install_lookup(monkeypatch, lambda _: proof)
    first = await client.patch(PATH, json=request(description="First"))
    assert first.status_code == 200, first.text
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    current = await client.get(PATH)
    assert current.status_code == 200, current.text
    tag = current.json()["result"]["definition_revision"]

    refused = await client.patch(
        PATH, json=request(expected_definition_revision=tag, **{brief: unsupported})
    )
    assert refused.status_code == 409, refused.text
    assert "does not round-trip" in refused.text
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before
    fresh = await client.get(PATH)
    assert fresh.status_code == 200 and fresh.json() == current.json(), fresh.text

    # Refuse the lossy boundary, not U+FEFF generally: an interior character
    # survives both decoders and must be part of the next authenticated image.
    text = "Exact \ufeff authored brief.\n"
    successor = await client.patch(
        PATH, json=request(expected_definition_revision=tag, **{brief: text})
    )
    assert successor.status_code == 200, successor.text
    assert (path.parent / f"{brief}.md").read_bytes() == text.replace("\n", os.linesep).encode()
    entries = PublicationOutbox.model_validate_json(path.read_bytes()).publications
    assert len(entries) == 2 and entries[-1].after.team == successor.json()["result"]
    assert entries[-1].publication.predecessor_id == entries[0].publication.publication_id()
    fresh = await client.get(PATH)
    assert fresh.status_code == 200, fresh.text
    installed = fresh.json()["result"]
    assert installed.pop("definition_revision") != tag
    assert installed.pop("scope") == "global"
    assert (
        installed
        == entries[-1].after.team
        == definition_transaction.team_image(TeamRegistry(root), TEAM_ID)
    )


@pytest.mark.parametrize("lifecycle", ["provisioning", "draining"])
@pytest.mark.asyncio
async def test_nonactive_lifecycle_cannot_append_a_publication(
    api, managed, monkeypatch, lifecycle
):
    client, root = api
    _, proof, path = managed
    install_lookup(monkeypatch, lambda _: proof)
    with store.mutate(proof.scope.network_id, root) as network:
        network.members[0].lifecycle = lifecycle
        store.save(network, root)
    (member,) = store.load(proof.scope.network_id, root).members
    assert member.lifecycle == lifecycle and member.active

    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    response = await client.patch(PATH, json=request(description="Must not sign"))
    assert response.status_code == 409, response.text
    assert "no active local membership" in response.text
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


@pytest.mark.asyncio
async def test_owner_publication_stays_out_of_legacy_transfers(api, managed, monkeypatch):
    client, root = api
    device, proof, path = managed
    install_lookup(monkeypatch, lambda wanted: proof if wanted == TEAM_ID else None)
    session_id = "b7d1c0ffee42"
    directory = sync.session_dir(root, session_id)
    directory.mkdir(parents=True)
    transcript = b'{"id":"e1","type":"message","content":"Disposable transcript"}\n'
    (directory / sync.TRANSCRIPT_NAME).write_bytes(transcript)
    before = {
        whole: sync.build_manifest(root, session_id, whole_transcript=whole)
        for whole in (False, True)
    }
    seed = path.read_bytes()
    assert not PublicationOutbox.model_validate_json(seed).publications

    response = await client.patch(PATH, json=request(description="After"))
    assert response.status_code == 200, response.text
    assert path == root / "teams" / TEAM_ID / OUTBOX_FILE
    assert set(root.rglob(OUTBOX_FILE)) == {path}
    committed = path.read_bytes()
    assert committed != seed
    (entry,) = PublicationOutbox.model_validate_json(committed).publications
    assert entry.after.team["description"] == "After"
    key = Ed25519PublicKey.from_public_bytes(device.public_key_bytes)
    key.verify(unb64u(entry.signature), entry.publication.signing_bytes())

    # A real nonempty session still has the exact same copy and move plans;
    # normal definition sync sends the edited team, not its publication proof.
    expected_digest = f"sha256:{sha256(transcript).hexdigest()}"
    for whole, expected in before.items():
        plan = sync.build_manifest(root, session_id, whole_transcript=whole)
        assert plan["transcript"]["digest"] == expected_digest
        assert plan == expected
        assert OUTBOX_FILE not in definitions.canonical(plan)
    assert_legacy_bundle(root, device.device_id)


@pytest.mark.parametrize(
    "fields",
    [
        {"manager": "different"},
        {"members": [{"role": "writer", "tier": "med"}]},
        {"members": [{"role": "writer", "count": 2}]},
        {"members": [{"role": "writer", "kind": "team"}]},
        {"members": [{"role": "reviewer"}, {"role": "writer", "tier": "hi"}]},
        {"members": [{"role": "writer", "tier": "hi"}, {"role": "different"}]},
    ],
)
def test_unsupported_ordinary_edits_leave_exact_committed_row(managed, tmp_path, fields):
    _, proof, path = managed
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    registry = TeamRegistry(tmp_path, _follow_owner_lookup=lambda _: proof)
    with pytest.raises(TeamFollowRefused):
        registry.update_team(TEAM_ID, TeamEditFields(**fields), _ordinary_owner_save=True)
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


@pytest.mark.parametrize(
    "refusal",
    ["absent", "mirror", "other_head", "scope", "dependency", "shape", "inactive", "outbox"],
)
def test_owner_provenance_and_exact_predecessor_required(managed, tmp_path, refusal):
    _, proof, path = managed
    if refusal == "absent":
        proof = None
    elif refusal == "mirror":
        definitions.write_index(
            tmp_path,
            {"version": 1, "agents": {}, "teams": {"audit": {"id": TEAM_ID, "origin": "peer"}}},
        )
    elif refusal == "other_head":
        alternate = identity.mint(tmp_path / "different-device", name="different-device")
        identity.save(alternate, tmp_path)
    elif refusal == "scope":
        proof = replace(proof, scope=proof.scope.model_copy(update={"trust_incarnation": "other"}))
    elif refusal == "dependency":
        proof = replace(proof, dependencies={**proof.dependencies, "lead": commitment("different")})
    elif refusal == "shape":
        metadata = path.parent / "team.yml"
        metadata.write_bytes(metadata.read_bytes() + b"unknown_field: true\n")
    elif refusal == "inactive":
        with store.mutate(proof.scope.network_id, tmp_path) as network:
            network.trust = "untrusted"
            store.save(network, tmp_path)
        # The publisher reloads trust from disk, not from the mutated snapshot.
        assert store.load(proof.scope.network_id, tmp_path).trust == "untrusted"
    elif refusal == "outbox":
        path.unlink()  # A missing outbox must not be mistaken for a new baseline.
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    registry = TeamRegistry(tmp_path, _follow_owner_lookup=lambda _: proof)
    with pytest.raises(TeamFollowRefused):
        registry.update_team(
            TEAM_ID, TeamEditFields(description="After"), _ordinary_owner_save=True
        )
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before
    if refusal == "inactive":
        assert PublicationOutbox.model_validate_json(path.read_bytes()).publications == []


def test_outbox_uses_existing_directory_swap_rollback(managed, tmp_path, monkeypatch):
    _, proof, path = managed
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    real_swap = teams.os.replace
    saw = []

    def fail_publish(source, target):
        if Path(target) == path.parent and (Path(source) / OUTBOX_FILE).is_file():
            if ".backup." not in Path(source).name:
                staged = PublicationOutbox.model_validate_json(
                    (Path(source) / OUTBOX_FILE).read_bytes()
                )
                saw.append(staged.publications[0].after.team["description"])
                raise OSError("disposable row-rename fault")
        return real_swap(source, target)

    monkeypatch.setattr(teams.os, "replace", fail_publish)
    registry = TeamRegistry(tmp_path, _follow_owner_lookup=lambda _: proof)
    with pytest.raises(Exception, match="disposable row-rename fault"):
        registry.update_team(
            TEAM_ID, TeamEditFields(description="After"), _ordinary_owner_save=True
        )
    assert saw == ["After"]
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


def test_definition_exception_rollback_restores_original_outbox(managed, tmp_path, monkeypatch):
    _, proof, path = managed
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    read = definition_transaction.team_image
    failed = False

    def fail_first_readback(registry, team_id):
        nonlocal failed
        image = read(registry, team_id)
        if not failed and image is not None and image["description"] == "After":
            failed = True
            raise OSError("disposable after-image read fault")
        return image

    monkeypatch.setattr(definition_transaction, "team_image", fail_first_readback)
    registry = TeamRegistry(tmp_path, _follow_owner_lookup=lambda _: proof)
    with pytest.raises(OSError, match="disposable after-image read fault"):
        registry.update_team(
            TEAM_ID, TeamEditFields(description="After"), _ordinary_owner_save=True
        )
    assert failed
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before


@pytest.mark.parametrize(
    "fault", ["before_complete", "after_complete", "completion_fsync", "rollback_outbox"]
)
@pytest.mark.asyncio
async def test_managed_completion_fault_settles_or_fences_the_exact_pair(
    api, managed, monkeypatch, fault
):
    client, root = api
    _, proof, path = managed
    install_lookup(monkeypatch, lambda _: proof)
    intent = root / "profile-transactions" / f".follow-{TEAM_ID}.intent"

    def files():
        return {p.name: p.read_bytes() for p in path.parent.iterdir()}

    for description in ("First", "Second"):
        saved = await client.patch(PATH, json=request(description=description))
        assert saved.status_code == 200, saved.text
    previous = json.loads(intent.read_text(encoding="utf-8"))
    assert previous["state"] == "complete"
    before = files()
    first_two = PublicationOutbox.model_validate_json(before[OUTBOX_FILE]).publications
    assert [p.publication.sequence for p in first_two] == [1, 2]
    previous_view = (await client.get(PATH)).json()

    write = definition_transaction._durable_json
    sync_journal = definition_transaction._sync_directory
    save = TeamRegistry._save_team_locked
    prepared, published = {}, {}

    def fail_at_completion(target, record):
        if target != intent or record["state"] != "complete" or prepared:
            return write(target, record)
        prepared.update(json.loads(intent.read_text(encoding="utf-8")))
        published.update(files())
        if fault in {"after_complete", "completion_fsync"}:
            write(target, record)
        raise OSError("disposable completion fault")

    def fail_journal_sync(directory):
        if prepared and directory == intent.parent:
            raise OSError("disposable directory fsync fault")
        sync_journal(directory)

    def restore_row_but_not_outbox(registry, *args, **kwargs):
        saved = save(registry, *args, **kwargs)
        if kwargs.get("restore_outbox") is not None:
            path.write_bytes(published[OUTBOX_FILE])
        return saved

    monkeypatch.setattr(definition_transaction, "_durable_json", fail_at_completion)
    if fault == "rollback_outbox":
        monkeypatch.setattr(TeamRegistry, "_save_team_locked", restore_row_but_not_outbox)
    elif fault == "completion_fsync":
        monkeypatch.setattr(definition_transaction, "_sync_directory", fail_journal_sync)
    result = await client.patch(PATH, json=request(description="Attempted", project="Third\n"))
    assert prepared["state"] == "prepared"
    assert prepared["before"] == previous["after"]
    assert prepared["before_image"]["files"] == {
        name: sha256(content).hexdigest() for name, content in before.items()
    }
    third = PublicationOutbox.model_validate_json(published[OUTBOX_FILE]).publications[-1]
    assert third.publication.sequence == 3 and third.after.team["description"] == "Attempted"
    journal = intent.read_bytes()
    state = json.loads(journal)

    if fault == "after_complete":
        # An error after durable completion must acknowledge exactly the pair
        # already committed, not roll back or duplicate its successor.
        assert result.status_code == 200, result.text
        assert result.json()["result"] == third.after.team
        assert state["state"] == "complete" and files() == published
    elif fault == "completion_fsync":
        # Rename made the terminal marker visible, but an ongoing sync error
        # means visibility alone must not acknowledge it or allow extension.
        assert result.status_code == 500, result.text
        assert state["state"] == "complete" and files() == published
        refused = await client.patch(PATH, json=request(description="Must not extend"))
        assert refused.status_code == 409, refused.text
        assert "publication outcome is unconfirmed" in refused.text
        assert intent.read_bytes() == journal and files() == published
        monkeypatch.setattr(definition_transaction, "_sync_directory", sync_journal)
    elif fault == "before_complete":
        assert result.status_code == 500, result.text
        assert state == {**prepared, "state": "rolled_back"}
        assert files() == before
        assert (await client.get(PATH)).json() == previous_view
    else:
        # Metadata/brief readback alone looks rolled back but the outbox is
        # still the new one. Even a fresh request cannot start another edit.
        assert result.status_code == 500, result.text
        assert state == prepared
        assert files() == {**before, OUTBOX_FILE: published[OUTBOX_FILE]}
        assert (await client.get(PATH)).json() == previous_view
        refused = await client.patch(PATH, json=request(description="Must not extend"))
        assert refused.status_code == 409, refused.text
        assert "publication outcome is unconfirmed" in refused.text
        assert intent.read_bytes() == journal
        assert files() == {**before, OUTBOX_FILE: published[OUTBOX_FILE]}
        return

    fresh = await client.get(PATH)
    assert fresh.status_code == 200, fresh.text
    following = await client.patch(
        PATH,
        json=request(
            description="Following",
            expected_definition_revision=fresh.json()["result"]["definition_revision"],
        ),
    )
    assert following.status_code == 200, following.text
    entries = PublicationOutbox.model_validate_json(path.read_bytes()).publications
    prior = first_two[-1] if fault == "before_complete" else third
    assert len(entries) == prior.publication.sequence + 1
    assert entries[-1].publication.predecessor_id == prior.publication.publication_id()
    assert entries[-1].after.team == following.json()["result"]
    assert json.loads(intent.read_bytes())["state"] == "complete"


@pytest.mark.asyncio
async def test_flag_off_keeps_legacy_completion_error_behavior(api, monkeypatch):
    client, root = api
    initialise(root)
    write = definition_transaction._durable_json

    def fail_at_completion(path, record):
        if record["state"] == "complete":
            raise OSError("disposable legacy completion fault")
        return write(path, record)

    monkeypatch.setattr(definition_transaction, "_durable_json", fail_at_completion)
    failed = await client.patch(PATH, json=request(description="Legacy written row"))
    assert failed.status_code == 500, failed.text
    fresh = await client.get(PATH)
    assert (
        fresh.status_code == 200 and fresh.json()["result"]["description"] == "Legacy written row"
    )
    assert not list(root.rglob("*follow*"))


@pytest.mark.asyncio
async def test_unmanaged_save_does_not_enrol_even_with_flag_on(api, monkeypatch):
    client, root = api
    initialise(root)
    monkeypatch.setattr(teams, "_TEAM_FOLLOW_PUBLICATION_ENABLED", True)
    response = await client.patch(PATH, json=request(description="After"))
    assert response.status_code == 200 and response.json()["result"]["description"] == "After"
    assert not list(root.rglob("*follow*"))
