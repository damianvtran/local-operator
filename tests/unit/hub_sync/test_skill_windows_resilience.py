"""Windows skill names and damage resilience: one record or program cannot break all skills."""

import os
from pathlib import Path

import pytest

from local_operator import procstate
from local_operator.hub_sync import skill_bundle, skill_storage
from local_operator.hub_sync.identity import LinkError, LinkIdentity
from local_operator.hub_sync.skill_document import (
    SkillDocument,
    SkillValidationError,
    validate_name,
    validate_path,
)
from local_operator.hub_sync.skill_storage import ManagedSkillStorage
from local_operator.hub_sync.transactions import TransactionJournal

from .test_skill_document import manifest

WINDOWS = os.name == "nt"


def _doc(body: str = "# Body\n"):
    return SkillDocument.from_json(
        manifest(files=[{"path": "references/source.md", "content": body}])
    )


@pytest.mark.skipif(not WINDOWS, reason="Windows reserved names are refused on Windows only")
@pytest.mark.parametrize("name", ["con", "aux", "nul", "prn", "com1", "com9", "lpt1", "lpt9"])
def test_reserved_skill_names_are_refused_before_a_record(tmp_path: Path, name: str) -> None:
    with pytest.raises(SkillValidationError, match="Windows"):
        validate_name(name)
    config = tmp_path / "profile"
    with pytest.raises(SkillValidationError, match="Windows"):
        ManagedSkillStorage(config).author(name, _doc(), None)
    transactions = config / "hub" / "transactions"
    assert not transactions.exists() or list(transactions.iterdir()) == []


@pytest.mark.skipif(not WINDOWS, reason="Windows reserved names are refused on Windows only")
@pytest.mark.parametrize(
    "path", ["references/con.md", "references/NUL", "references/a.md.", "references/a?.md"]
)
def test_reserved_and_forbidden_file_names_are_refused(tmp_path: Path, path: str) -> None:
    with pytest.raises(SkillValidationError):
        validate_path(path)
    with pytest.raises(SkillValidationError):
        SkillDocument.from_json(manifest(files=[{"path": path, "content": "x"}]))
    with pytest.raises(skill_bundle.SkillBundleError):
        skill_bundle.validate_bundle_path(path)


@pytest.mark.skipif(not WINDOWS, reason="Windows reserved names are refused on Windows only")
def test_a_reserved_skill_from_another_device_is_refused_clearly() -> None:
    from local_operator.network import skillsync

    answer = skillsync.apply_skill(
        Path("."),
        {
            "kind": skillsync.BUNDLE_KIND,
            "version": skillsync.BUNDLE_VERSION,
            "name": "con",
            "bundle": {},
        },
        origin_device="dev-b",
    )
    assert answer["outcome"] == "refused" and "Windows" in answer["reason"]


def test_one_unreadable_record_does_not_block_every_skill(tmp_path: Path) -> None:
    config = tmp_path / "profile"
    storage = ManagedSkillStorage(config)
    good = _doc()
    storage.author(good.name, good, None)
    journal = TransactionJournal(config)
    transactions = config / "hub" / "transactions"
    transactions.mkdir(parents=True, exist_ok=True)
    (transactions / ("a" * 32 + ".json")).write_text("{not json", encoding="utf-8")
    identity = LinkIdentity(
        "skill", "local-bad", "https://example.invalid/v1", "public", None, "local-edit"
    )
    bad = journal.prepare(
        identity,
        "pull",
        before_fingerprint=None,
        after_fingerprint="0" * 64,
        payload={"adapter": "managed-skill", "local_alias": "../escape", "raw_before": None},
    )
    storage.recover()
    record = journal.read(bad.operation_id)
    assert record is not None and record.phase == "blocked"
    assert storage.author(good.name, _doc("# edited\n"), good.fingerprint).changed


def test_a_file_held_during_the_swap_puts_the_old_skill_back(tmp_path: Path, monkeypatch) -> None:
    storage = ManagedSkillStorage(tmp_path / "profile")
    first = _doc()
    storage.author(first.name, first, None)
    second = _doc("# second\n")
    real = skill_storage.replace_waited
    calls = []

    def busy_once(source: Path, target: Path, **kw):
        calls.append((Path(source).name, Path(target).name))
        if len(calls) == 1:
            raise PermissionError(13, "folder in use")
        return real(source, target, **kw)

    monkeypatch.setattr(skill_storage, "replace_waited", busy_once)
    with pytest.raises(LinkError) as caught:
        storage.author(first.name, second, first.fingerprint)
    assert caught.value.code == "skill-folder-in-use" and "in use" in str(caught.value)
    assert SkillDocument.from_directory(storage.path(first.name)) == first
    assert not list((tmp_path / "profile" / "hub" / "staging").glob("*/*"))
    journal = TransactionJournal(tmp_path / "profile")
    assert [r.phase for r in journal.pending(kind="skill")] == ["blocked"]


def test_a_busy_new_copy_restores_the_old_folder_and_retries(tmp_path: Path, monkeypatch) -> None:
    storage = ManagedSkillStorage(tmp_path / "profile")
    first = _doc()
    storage.author(first.name, first, None)
    second = _doc("# second\n")
    real = skill_storage.replace_waited
    failed = []

    def busy_new(source: Path, target: Path, **kw):
        if Path(source).name == "content" and Path(target).name == first.name and not failed:
            failed.append(True)
            raise PermissionError(13, "folder in use")
        return real(source, target, **kw)

    monkeypatch.setattr(skill_storage, "replace_waited", busy_new)
    with pytest.raises(LinkError) as caught:
        storage.author(first.name, second, first.fingerprint)
    assert caught.value.code == "skill-folder-in-use"
    assert SkillDocument.from_directory(storage.path(first.name)) == first
    assert not list((tmp_path / "profile" / "hub" / "staging").glob("*/*"))


def test_a_short_hold_is_waited_out_and_the_edit_succeeds(tmp_path: Path, monkeypatch) -> None:
    storage = ManagedSkillStorage(tmp_path / "profile")
    first = _doc()
    storage.author(first.name, first, None)
    second = _doc("# second\n")
    monkeypatch.setattr(procstate, "is_windows", lambda: True)
    real_replace = os.replace
    holds = {"left": 2}

    def briefly_held(source, target, *args, **kw):
        if Path(source).name == "content" and holds["left"]:
            holds["left"] -= 1
            raise PermissionError(13, "briefly held")
        return real_replace(source, target, *args, **kw)

    monkeypatch.setattr(os, "replace", briefly_held)
    storage.author(first.name, second, first.fingerprint)
    assert holds["left"] == 0
    assert SkillDocument.from_directory(storage.path(first.name)) == second


def test_a_held_folder_during_recovery_leaves_the_record_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A momentary OSError in recovery is retried, not closed as an unreadable record."""
    storage = ManagedSkillStorage(tmp_path / "profile")
    first = _doc()
    storage.author(first.name, first, None)
    second = _doc("# second\n")

    def crash(phase: str) -> None:
        if phase == "old-renamed":
            raise RuntimeError("synthetic crash")

    with pytest.raises(RuntimeError, match="synthetic crash"):
        storage.author(first.name, second, first.fingerprint, checkpoint=crash)
    pending = storage.journal.pending(kind="skill")
    assert [record.phase for record in pending] == ["prepared"]
    destination, _staged, backup = storage._locations(pending[0])

    real_replace = os.replace
    refused = []

    def held_once(source, target, *args, **kw):
        if Path(source) == backup and Path(target) == destination and not refused:
            refused.append(True)
            raise PermissionError(13, "folder held by another program")
        return real_replace(source, target, *args, **kw)

    monkeypatch.setattr(os, "replace", held_once)
    storage.recover()
    record = storage.journal.read(pending[0].operation_id)
    assert record is not None and record.phase == "prepared"
    assert not destination.exists()
    storage.recover()
    assert SkillDocument.from_directory(storage.path(first.name)) == first
    record = storage.journal.read(pending[0].operation_id)
    assert record is not None and record.phase == "aborted"
