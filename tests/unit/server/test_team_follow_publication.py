"""Disposable proofs for the real ordinary editor save and its untouched legacy wire."""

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


@pytest.mark.asyncio
async def test_unmanaged_save_does_not_enrol_even_with_flag_on(api, monkeypatch):
    client, root = api
    initialise(root)
    monkeypatch.setattr(teams, "_TEAM_FOLLOW_PUBLICATION_ENABLED", True)
    response = await client.patch(PATH, json=request(description="After"))
    assert response.status_code == 200 and response.json()["result"]["description"] == "After"
    assert not list(root.rglob("*follow*"))
