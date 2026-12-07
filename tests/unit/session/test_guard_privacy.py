"""Guard's host-only veto, exercised against a fresh synthetic store."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

import pytest

from local_operator.session import temporary
from local_operator.session.retention import session_activity
from local_operator.session.temporary import (
    guard_privacy_markers_absent,
    mark_guard_private,
)

SID = "a" * 12
PRIVATE_NAME = ".guard-private"

pytestmark = pytest.mark.skipif(
    not (
        getattr(os, "O_DIRECTORY", 0)
        and getattr(os, "O_NOFOLLOW", 0)
        and getattr(os, "O_NONBLOCK", 0)
        and {os.open, os.stat} <= os.supports_dir_fd
        and os.stat in os.supports_follow_symlinks
    ),
    reason="requires no-follow directory-relative operations",
)


@pytest.fixture
def work_root(tmp_path: Path) -> tuple[Path, Path]:
    config = tmp_path.resolve() / "config"
    directory = config / "sessions" / SID
    directory.mkdir(parents=True, mode=0o700)
    (directory / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")
    return config, directory


def test_guard_privacy_observation_never_writes(work_root: tuple[Path, Path]) -> None:
    config, directory = work_root
    paths = (config, directory.parent, directory, directory / "transcript.jsonl")

    def footprint() -> list[tuple[int, int]]:
        return [(s.st_mtime_ns, s.st_ctime_ns) for s in (path.stat() for path in paths)]

    before = footprint()
    assert guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
    assert footprint() == before
    assert list(directory.iterdir()) == [paths[-1]]
    assert list(directory.parent.iterdir()) == [directory]
    assert list(config.iterdir()) == [directory.parent]


def test_guard_private_mark_survives_reopen_and_is_idempotent(work_root: tuple[Path, Path]) -> None:
    config, directory = work_root
    activity = session_activity(directory)
    assert mark_guard_private(config, SID, expected_session_dir=directory)
    marker = directory / PRIVATE_NAME
    before = marker.lstat()
    assert stat.S_ISREG(before.st_mode)
    assert stat.S_IMODE(before.st_mode) == 0o600
    assert before.st_uid == os.geteuid()
    assert before.st_size == 0 and before.st_nlink == 1

    reopened = Path(os.fspath(config)) / "sessions" / SID
    assert not guard_privacy_markers_absent(config, SID, expected_session_dir=reopened)
    assert temporary.guard_temporary_marker_absent(config, SID, expected_session_dir=reopened)
    assert mark_guard_private(config, SID, expected_session_dir=reopened)
    after = marker.lstat()
    assert after == before
    assert (after.st_mtime_ns, after.st_ctime_ns) == (before.st_mtime_ns, before.st_ctime_ns)
    assert session_activity(reopened) == activity


def test_guard_combined_veto_survives_a_real_keep(work_root: tuple[Path, Path]) -> None:
    config, directory = work_root
    assert guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
    assert temporary.write_mark(config, SID, True, by="desktop").ok
    assert temporary.is_marked(config, SID)
    assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)

    assert temporary.write_mark(config, SID, False, by="desktop").ok
    assert not temporary.is_marked(config, SID)
    assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
    assert not (directory / PRIVATE_NAME).exists()


def test_guard_privacy_requires_the_authoritative_root(work_root: tuple[Path, Path]) -> None:
    config, directory = work_root
    other = config.parent / "other" / "sessions" / SID
    other.mkdir(parents=True)
    for expected in (None, other):
        assert not guard_privacy_markers_absent(config, SID, expected_session_dir=expected)
        assert not mark_guard_private(config, SID, expected_session_dir=expected)
    assert not (other / PRIVATE_NAME).exists()
    assert not (directory / PRIVATE_NAME).exists()


def test_guard_privacy_will_not_follow_a_config_ancestor(work_root: tuple[Path, Path]) -> None:
    config, directory = work_root
    alias = config.parent / "alias"
    alias.symlink_to(config.parent, target_is_directory=True)
    try:
        aliased = alias / config.name
        expected = aliased / "sessions" / SID
        assert not guard_privacy_markers_absent(aliased, SID, expected_session_dir=expected)
        assert not mark_guard_private(aliased, SID, expected_session_dir=expected)
        assert not (directory / PRIVATE_NAME).exists()
    finally:
        alias.unlink()


@pytest.mark.parametrize("dangling", [False, True])
def test_guard_privacy_will_not_follow_or_replace_a_private_link(
    work_root: tuple[Path, Path], dangling: bool
) -> None:
    config, directory = work_root
    target = config.parent / "other"
    if not dangling:
        target.write_bytes(b"fixture")
    marker = directory / PRIVATE_NAME
    marker.symlink_to(target)
    try:
        before = marker.lstat()
        assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
        assert not mark_guard_private(config, SID, expected_session_dir=directory)
        assert marker.lstat() == before
        assert marker.readlink() == target
        if dangling:
            assert not target.exists()
        else:
            assert target.read_bytes() == b"fixture"
    finally:
        marker.unlink()


@pytest.mark.parametrize(
    "shape", ["payload", "unreadable", "other-reader", "directory", "hardlink"]
)
def test_guard_privacy_does_not_accept_or_mutate_a_damaged_private_entry(
    work_root: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    config, directory = work_root
    marker = directory / PRIVATE_NAME
    if shape == "directory":
        marker.mkdir(mode=0o700)
    elif shape == "hardlink":
        target = config.parent / "other"
        target.touch(mode=0o600)
        os.link(target, marker)
    else:
        marker.touch(mode=0o600)
        if shape == "payload":
            marker.write_bytes(b"planted fixture payload")
        else:
            marker.chmod(0o644 if shape == "other-reader" else 0)
    before = marker.lstat()

    def unexpected_read(*_args, **_kwargs):
        pytest.fail("Guard must not read a private marker's contents")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", unexpected_read)
        patch.setattr(os, "read", unexpected_read)
        assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
        assert not mark_guard_private(config, SID, expected_session_dir=directory)
    assert marker.lstat() == before
    if shape == "payload":
        assert marker.read_bytes() == b"planted fixture payload"


def test_guard_privacy_refuses_unsupported_primitives(
    work_root: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, directory = work_root
    with monkeypatch.context() as patch:
        patch.setattr(os, "supports_follow_symlinks", set())
        assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
        assert not mark_guard_private(config, SID, expected_session_dir=directory)
    with monkeypatch.context() as patch:
        patch.delattr(os, "fsync")
        assert not mark_guard_private(config, SID, expected_session_dir=directory)
    assert not (directory / PRIVATE_NAME).exists()


def test_guard_privacy_refuses_an_unreadable_root(work_root: tuple[Path, Path]) -> None:
    config, directory = work_root
    directory.chmod(0o100)
    try:
        if os.access(directory, os.R_OK):
            pytest.skip("requires a non-privileged reader")
        assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
        assert not mark_guard_private(config, SID, expected_session_dir=directory)
        assert not (directory / PRIVATE_NAME).exists()
    finally:
        directory.chmod(0o700)


@pytest.mark.parametrize("name", [temporary.MARK_NAME, PRIVATE_NAME])
def test_guard_privacy_refuses_ambiguous_marker_metadata(
    work_root: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    config, directory = work_root
    real_stat = os.stat
    attempted = []

    def unreliable_stat(path, *args, **kwargs):
        if path == name:
            assert kwargs.get("dir_fd") is not None and kwargs.get("follow_symlinks") is False
            attempted.append(path)
            raise OSError(errno.EIO, "synthetic metadata failure")
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {unreliable_stat})
        patch.setattr(
            os, "supports_follow_symlinks", os.supports_follow_symlinks | {unreliable_stat}
        )
        patch.setattr(os, "stat", unreliable_stat)
        assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
        if name == PRIVATE_NAME:
            marker = directory / PRIVATE_NAME
            marker.touch(mode=0o600)
            before = real_stat(marker, follow_symlinks=False)
            assert not mark_guard_private(config, SID, expected_session_dir=directory)
            assert real_stat(marker, follow_symlinks=False) == before
    assert attempted == ([name, name] if name == PRIVATE_NAME else [name])


@pytest.mark.parametrize(
    "fail_on", [None, stat.S_IFREG, stat.S_IFDIR], ids=["none", "file", "parent"]
)
def test_guard_private_syncs_in_order_and_keeps_the_mark_on_failure(
    work_root: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, fail_on: int | None
) -> None:
    config, directory = work_root
    real_sync = os.fsync
    marker = directory / PRIVATE_NAME
    synced = []

    def traced_sync(fd: int) -> None:
        info = os.fstat(fd)
        file_type = stat.S_IFMT(info.st_mode)
        synced.append(file_type)
        assert os.path.samestat(info, (marker if file_type == stat.S_IFREG else directory).lstat())
        if file_type == fail_on:
            raise OSError(errno.EIO, "synthetic sync failure")
        real_sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", traced_sync)
        marked = mark_guard_private(config, SID, expected_session_dir=directory)
        assert marked == (fail_on is None)
    assert synced == ([stat.S_IFREG] if fail_on == stat.S_IFREG else [stat.S_IFREG, stat.S_IFDIR])
    assert not guard_privacy_markers_absent(config, SID, expected_session_dir=directory)
    before = marker.lstat()
    assert mark_guard_private(config, SID, expected_session_dir=directory)
    assert marker.lstat() == before


@pytest.mark.parametrize("when", ["before-create", "after-create"])
def test_guard_private_refuses_when_the_expected_root_is_replaced(
    work_root: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    config, directory = work_root
    detached = config.parent / "detached"
    real_open, real_sync = os.open, os.fsync
    replaced = False

    def replace_root() -> None:
        nonlocal replaced
        directory.rename(detached)
        directory.mkdir()
        replaced = True

    def open_then_replace(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if path == SID and kwargs.get("dir_fd") is not None:
            replace_root()
        return fd

    def sync_then_replace(fd: int) -> None:
        real_sync(fd)
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            replace_root()

    with monkeypatch.context() as patch:
        if when == "before-create":
            patch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {open_then_replace})
            patch.setattr(os, "open", open_then_replace)
        else:
            patch.setattr(os, "fsync", sync_then_replace)
        assert not mark_guard_private(config, SID, expected_session_dir=directory)
    assert replaced
    assert not (directory / PRIVATE_NAME).exists()
    assert (detached / PRIVATE_NAME).exists() == (when == "after-create")
