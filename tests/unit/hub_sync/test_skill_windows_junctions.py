"""Windows links that look like folders: creating or editing must not follow them."""

import os
from dataclasses import replace
from pathlib import Path

import pytest

from local_operator.hub_sync.identity import LinkError, LinkIdentity
from local_operator.hub_sync.provenance import make_record
from local_operator.hub_sync.skill_document import SkillDocument, SkillValidationError
from local_operator.hub_sync.skill_storage import ManagedSkillStorage
from local_operator.hub_sync.transactions import TransactionError

from .test_skill_document import manifest

WINDOWS = os.name == "nt"
pytestmark = pytest.mark.skipif(not WINDOWS, reason="junctions exist on Windows only")


def _doc(body: str = "# Body\n") -> SkillDocument:
    value = manifest(files=[{"path": "references/source.md", "content": body}])
    return SkillDocument.from_json(value)


def _junction(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    create = getattr(__import__("_winapi"), "CreateJunction")
    create(str(target), str(link))


def _linked(tmp_path: Path):
    identity = LinkIdentity(
        "skill", "immutable-local", "https://example.invalid/v1", "org", "tenant-1", "remote"
    )
    document = _doc()
    baseline = replace(
        make_record(
            "skill", identity.local_id, identity.hub_id, "tenant-1", document.to_json(), "pull"
        ),
        identity=identity,
        remote_revision='"revision-1"',
        lineage="clean",
        local_alias=document.name,
    )
    storage = ManagedSkillStorage(tmp_path / "profile")
    storage.apply(identity, document.name, document, baseline, expected_fingerprint=None)
    return storage, identity, document


@pytest.mark.parametrize(
    "where",
    ["root", "alias", "inside", "hub", "staging", "backups", "transactions", "transaction-leases"],
)
def test_a_junction_never_redirects_a_skill_write(tmp_path: Path, where: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    config = tmp_path / "profile"
    storage = ManagedSkillStorage(config)
    document = _doc()
    if where == "inside":
        storage.author(document.name, document, None)
        inside = storage.path(document.name) / "references"
        for child in inside.iterdir():
            child.unlink()
        inside.rmdir()
        _junction(inside, outside)
    elif where == "alias":
        (config / "skills").mkdir(parents=True)
        _junction(config / "skills" / document.name, outside)
    elif where == "root":
        _junction(config / "skills", outside)
    elif where == "hub":
        config.mkdir(parents=True)
        _junction(config / "hub", outside)
    else:
        config.mkdir(parents=True)
        (config / "hub").mkdir()
        _junction(config / "hub" / where, outside)
    before = sorted(p.relative_to(outside).as_posix() for p in outside.rglob("*"))
    with pytest.raises((LinkError, SkillValidationError, TransactionError, OSError)):
        if where == "inside":
            storage.author(document.name, _doc("# Changed\n"), document.fingerprint)
        else:
            storage.author(document.name, document, None)
    assert sorted(p.relative_to(outside).as_posix() for p in outside.rglob("*")) == before


@pytest.mark.parametrize("variant", ["local-cleanup", "linked-cleanup", "backup-folder"])
def test_cleanup_refuses_a_linked_skill_folder(tmp_path: Path, variant: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    config = tmp_path / "profile"
    if variant == "backup-folder":
        storage, identity, document = _linked(tmp_path)
        backups = config / "hub" / "backups"
        if backups.exists():
            import shutil

            shutil.rmtree(backups)
        _junction(backups, outside)
        with pytest.raises((LinkError, OSError)):
            storage.unpull(identity.local_id)
        assert storage.path(document.name).is_dir()
    elif variant == "local-cleanup":
        storage = ManagedSkillStorage(config)
        document = _doc()
        storage.author(document.name, document, None)
        import shutil

        shutil.rmtree(storage.path(document.name))
        _junction(storage.path(document.name), outside)
        with pytest.raises(LinkError):
            storage.remove_local(document.name)
    else:
        storage, identity, document = _linked(tmp_path)
        import shutil

        shutil.rmtree(storage.path(document.name))
        _junction(storage.path(document.name), outside)
        with pytest.raises(LinkError):
            storage.unpull(identity.local_id)
    assert list(outside.iterdir()) == []
