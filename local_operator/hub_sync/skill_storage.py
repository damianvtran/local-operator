"""Managed text skill adapter: staged whole-directory commits and journal recovery.

Only the active profile's native skills root is writable. Project, ecosystem and
packaged roots remain publication INPUTS, never destinations. Readers use the
same short config-root transaction lock, so the two directory renames cannot
be observed as a missing/half-new skill by another harness reader. External
editors do not honor advisory locks: every commit/recovery compares actual bytes
and preserves unexpected edits instead of restoring a stale snapshot.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import re
import shutil
import stat
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from local_operator.atomic_files import is_link, replace_waited
from local_operator.config import ConfigManager, read_config_values
from local_operator.config_writer import config_write_lock
from local_operator.hub_sync.identity import LinkError, LinkIdentity
from local_operator.hub_sync.policies import materialize_policy, read_policy
from local_operator.hub_sync.provenance import (
    BaselineRecord,
    alias_owner,
    baseline_path,
    parse_baseline_record,
    read_baseline,
    write_baseline,
)
from local_operator.hub_sync.skill_document import (
    SkillDocument,
    SkillValidationError,
    validate_name,
)
from local_operator.hub_sync.transactions import (
    MAX_RECORD_BYTES,
    LocalTransaction,
    TransactionError,
    TransactionJournal,
    _sync_ancestors,
    _sync_directory,
    atomic_json,
)

logger = logging.getLogger(__name__)

#: The exact tombstone suffix unpull mints: ``uuid.uuid4().hex``.
_UNPULL_OPERATION = re.compile(r"^[a-f0-9]{32}$")

#: The journal ``basis`` of an edit authored on this machine (``author``). It is
#: the ONE basis whose ``_finalize`` is a no-op: an integration (``apply``) moves
#: the link baseline and policy to the bytes it wrote, while a local edit must
#: leave both exactly where they were -- the gap between the baseline and the
#: folder IS the "local change" the link engine reports as ``local-only`` /
#: ``both-changed`` and merges outbound, so advancing the baseline would erase it.
LOCAL_EDIT_BASIS = "local-edit"

#: Where an unlinked skill's journal record points. A journal record must carry a
#: structurally valid link identity, and a purely local skill has none; this
#: reserved, non-routable origin names "no hub" without inventing a real one. It
#: is never written to a baseline and never reaches a network client.
_LOCAL_EDIT_SOURCE = "https://local-edit.invalid"

#: A staged file with no local predecessor lands owner-readable and never
#: executable: the document carrier has no mode on the wire, so a fresh install
#: (or a path the remote just added) has no local choice to preserve and must
#: stay inert.
_DEFAULT_FILE_MODE = 0o644

#: Group/other WRITE never rides a stage. Those bits are a property of the source
#: checkout's umask, not a decision about content the store now serves to several
#: harness roots; a file any local account can rewrite is a supply-chain footgun
#: even on a single-user machine.
_STRIPPED_FILE_BITS = 0o022


def _sanitise_staged_mode(st_mode: int) -> int:
    """The permission bits a stored file may carry, from a source's raw ``st_mode``.

    ``S_IMODE`` keeps ``0o7777``, so ``& 0o777`` is what drops setuid, setgid and
    sticky: executing a stored skill must never change the identity the process
    runs as. Group/other write then goes for the reasons in the constants above.
    """

    return stat.S_IMODE(st_mode) & 0o777 & ~_STRIPPED_FILE_BITS


def _staged_file_mode(source: Path) -> int:
    """The mode a staged file inherits from the local file it replaces.

    WHY the source, not a constant ``0600``: the store's DIRECTORY is the privacy
    boundary. The root, every staging directory and every alias directory are
    ``0700``, so only the owner can traverse them; a per-file ``0600`` therefore
    adds no confidentiality on this machine while costing exactly the two things
    the store now needs:

    * **executability** -- harness skill roots are symlinked at these files, so a
      user's ``0755`` ``scripts/doctor.sh`` that lands ``0600`` cannot run at all;
    * **cross-tool readability** -- several harnesses read the same file as the
      owner, and the tighter per-file bit can only refuse them.

    The source is the file at the same relative path in the destination alias
    BEFORE the swap -- the local copy this document replaces. A path with no
    predecessor (a fresh install, or a remote-added file) has no local mode to
    preserve and lands ``_DEFAULT_FILE_MODE``, so remote content is never
    executable merely because it arrived.

    Sanitised by :func:`_sanitise_staged_mode`: setuid, setgid and sticky never
    travel, and group/other write is stripped. A source that cannot be statted,
    or is not a regular file, falls back to the default rather than propagating
    an unreadable mode.
    """

    try:
        info = os.stat(source, follow_symlinks=False)
    except OSError:
        return _DEFAULT_FILE_MODE
    if not stat.S_ISREG(info.st_mode):
        return _DEFAULT_FILE_MODE
    return _sanitise_staged_mode(info.st_mode)


@dataclass(frozen=True)
class AuthoredSkill:
    """What :meth:`ManagedSkillStorage.author` committed (or found already true).

    ``baseline_fingerprint`` is the link baseline's fingerprint AFTER the write
    (``None`` for an unlinked skill). It is returned so a caller -- and a test --
    can see that an edit left it exactly where it was.
    """

    alias: str
    local_id: str
    before_fingerprint: str | None
    fingerprint: str
    baseline_fingerprint: str | None
    linked: bool
    changed: bool


@dataclass(frozen=True)
class SkillSnapshot:
    local_id: str
    alias: str
    document: SkillDocument
    fingerprint: str


class ManagedSkillStorage:
    def __init__(self, config_dir: Path) -> None:
        self.config_dir = Path(config_dir).expanduser().resolve()
        self.root = self.config_dir / "skills"
        self.journal = TransactionJournal(self.config_dir)

    @staticmethod
    def _projection_supported() -> bool:
        # Capability names survive instrumentation wrapping os.unlink/open; the
        # supports_dir_fd set describes the backend, not the current wrapper.
        supported = {function.__name__ for function in os.supports_dir_fd}
        return (
            hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NOFOLLOW")
            and {"open", "mkdir", "stat", "unlink", "rename"} <= supported
        )

    def _require_projection_support(self) -> None:
        if not self._projection_supported():
            from local_operator.i18n.keys.wire_skill_adoption import (
                projection_unsupported,
            )

            refusal = projection_unsupported()
            raise LinkError("projection-unsupported", refusal.envelope()["text"], msg=refusal)

    def _projection_windows_absent(self, alias: str, *, _kernel: Any = None) -> bool:
        """Absence-only Windows probe; existing projections need a native adapter.

        OPEN_REPARSE_POINT refuses traversal through links/junctions after their
        attributes are checked. Omitting SHARE_DELETE pins each opened directory
        against rename/removal while its absolute child path is opened. Keep the
        entire chain until the leaf probe finishes; lstat checks alone cannot
        establish absence when an ancestor can be replaced between checks.
        The resolved config root's ancestry is trusted, as on the POSIX path.
        """
        import ctypes

        # WinDLL exists only on Windows; resolve it lazily so non-Windows
        # imports/type checking do not imply that native API is available here.
        kernel = _kernel if _kernel is not None else getattr(ctypes, "WinDLL")("kernel32")
        kernel.CreateFileW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        kernel.CreateFileW.restype = ctypes.c_void_p
        kernel.GetFileInformationByHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel.GetFileInformationByHandle.restype = ctypes.c_int32
        kernel.GetLastError.argtypes = []
        kernel.GetLastError.restype = ctypes.c_uint32
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle.restype = ctypes.c_int32
        handles = []
        invalid = ctypes.c_void_p(-1).value
        path = self.config_dir
        try:
            for component in (None, "hub", "skill-projections", f"{alias}.json"):
                if component is not None:
                    path = path / component
                handle = kernel.CreateFileW(
                    str(path),
                    0x0080,
                    0x0001 | 0x0002,
                    None,
                    3,
                    0x00200000 | 0x02000000,
                    None,
                )  # READ_ATTRIBUTES, SHARE_READ|WRITE, OPEN_EXISTING, NOFOLLOW|BACKUP
                if handle == invalid:
                    error = kernel.GetLastError()
                    if error in (2, 3):  # FILE_NOT_FOUND / PATH_NOT_FOUND only
                        return True
                    raise LinkError("skill-validation", "local projection path is unsafe")
                handles.append(handle)
                # BY_HANDLE_FILE_INFORMATION is thirteen fixed-width DWORDs;
                # its first field is attributes. Fixed widths matter on LP64 hosts
                # running the simulated API tests as well as Windows itself.
                info = (ctypes.c_uint32 * 13)()
                if not kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
                    raise LinkError("skill-validation", "local projection path is unsafe")
                attributes = info[0]
                if attributes & 0x0400:  # ALL reparse points, not only symlinks
                    raise LinkError("skill-validation", "local projection path is unsafe")
                if component == f"{alias}.json":
                    return False  # Never read or silently ignore an existing projection.
                if not attributes & 0x0010:  # FILE_ATTRIBUTE_DIRECTORY
                    raise LinkError("skill-validation", "local projection path is unsafe")
        finally:
            close_failed = False
            for handle in reversed(handles):
                if not kernel.CloseHandle(handle):
                    close_failed = True
            if close_failed:
                raise LinkError("skill-validation", "local projection path is unsafe")
        return False

    def _projection_absent(self, alias: str) -> bool:
        if os.name == "nt":
            return self._projection_windows_absent(alias)
        # Simulated capability-loss tests still use the real POSIX nofollow
        # probe, never a pathname approximation of the Windows handle contract.
        with self._projection_directory() as directory:
            return directory is None or not self._projection_regular(directory, f"{alias}.json")

    def _require_projection_absent(self, alias: str) -> None:
        if not self._projection_absent(alias):
            from local_operator.i18n.keys.wire_skill_adoption import (
                projection_unsupported,
            )

            refusal = projection_unsupported()
            raise LinkError("projection-unsupported", refusal.envelope()["text"], msg=refusal)

    @contextmanager
    def _projection_directory(self, *, create: bool = False) -> Iterator[int | None]:
        """Pin every component below the trusted resolved config root, never a link.

        Checking a pathname and then reopening it leaves an ancestor-swap window.
        Retaining descriptors means a concurrent rename can at most detach our
        original directory; it cannot redirect a read, replacement or retirement
        into sessions (or any other unrelated tree). No pathname fallback is safe
        on hosts without these primitives: a Windows port needs native no-reparse
        directory handles and handle-relative operations, not lstat/resolve checks.
        """
        descriptors: list[int] = []
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            if create:
                self.config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                descriptors.append(os.open(self.config_dir, flags))
            except FileNotFoundError:
                yield None
                return
            for component in ("hub", "skill-projections"):
                parent = descriptors[-1]
                if create:
                    try:
                        os.mkdir(component, mode=0o700, dir_fd=parent)
                    except FileExistsError:
                        pass
                    else:
                        # Persist each new directory entry before trusting a record
                        # after crash recovery, just like atomic_json's ancestors.
                        os.fsync(parent)
                try:
                    descriptors.append(os.open(component, flags, dir_fd=parent))
                except FileNotFoundError:
                    yield None
                    return
            yield descriptors[-1]
        except OSError as exc:
            raise LinkError("skill-validation", "local projection path is unsafe") from exc
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    @staticmethod
    def _projection_regular(directory: int, leaf: str) -> bool:
        try:
            info = os.stat(leaf, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISREG(info.st_mode):
            raise LinkError("skill-validation", "local projection path is unsafe")
        return True

    def _projection_path(self, alias: str) -> Path:
        # Compatibility/introspection only: IO must retain _projection_directory's
        # descriptor rather than treating this checked pathname as a capability.
        validate_name(alias)
        if not self._projection_supported():
            self._require_projection_absent(alias)
        else:
            with self._projection_directory() as directory:
                if directory is not None:
                    self._projection_regular(directory, f"{alias}.json")
        return self.config_dir / "hub" / "skill-projections" / f"{alias}.json"

    def _projection(self, alias: str) -> Mapping[str, Any] | None:
        validate_name(alias)
        if not self._projection_supported():
            self._require_projection_absent(alias)
            return None
        with self._projection_directory() as directory:
            if directory is None:
                return None
            try:
                descriptor = os.open(
                    f"{alias}.json",
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=directory,
                )
            except FileNotFoundError:
                return None
            with os.fdopen(descriptor, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise LinkError("skill-validation", "local projection path is unsafe")
                body = stream.read(MAX_RECORD_BYTES + 1)
                if len(body) > MAX_RECORD_BYTES:
                    raise LinkError("skill-too-large", "local projection exceeds its bound")
                value = json.loads(body)
        if not isinstance(value, dict) or value.get("alias") != alias:
            raise LinkError("skill-validation", "invalid local projection")
        paths = value.get("carried_paths")
        if not isinstance(paths, list) or any(not isinstance(p, str) for p in paths):
            raise LinkError("skill-validation", "invalid carried paths")
        return value

    def _write_projection(self, alias: str, value: Mapping[str, Any]) -> None:
        validate_name(alias)
        self._require_projection_support()
        try:
            body = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode(
                "utf-8"
            )
        except (TypeError, ValueError, UnicodeError, RecursionError):
            raise LinkError("skill-validation", "invalid local projection") from None
        if len(body) > MAX_RECORD_BYTES:
            raise LinkError("skill-too-large", "local projection exceeds its bound")
        with self._projection_directory(create=True) as directory:
            assert directory is not None
            leaf = f"{alias}.json"
            self._projection_regular(directory, leaf)
            temporary = f".projection-{uuid.uuid4().hex}.tmp"
            descriptor = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory,
            )
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(body)
                    stream.flush()
                    os.fsync(stream.fileno())
                # rename replaces the leaf entry itself; a raced-in symlink is
                # never followed, and both names remain in our pinned directory.
                os.replace(temporary, leaf, src_dir_fd=directory, dst_dir_fd=directory)
                os.fsync(directory)
            finally:
                try:
                    os.unlink(temporary, dir_fd=directory)
                except FileNotFoundError:
                    pass

    def _retire_projection(self, alias: str) -> None:
        # Exclusions belong to the removed content, not to an alias forever.
        validate_name(alias)
        if not self._projection_supported():
            self._require_projection_absent(alias)
            return
        with self._projection_directory() as directory:
            if directory is not None and self._projection_regular(directory, f"{alias}.json"):
                try:
                    # unlink never follows the final component, even if it changes
                    # after the regular-file check; ancestors stay pinned above.
                    os.unlink(f"{alias}.json", dir_fd=directory)
                except FileNotFoundError:
                    return
                os.fsync(directory)

    def adoption_subject(self, identity: LinkIdentity, alias: str) -> Path:
        """Shared preview/apply ownership gate; no schema relaxation or origin bypass."""
        if identity.kind != "skill":
            raise LinkError("origin-conflict", "adoption requires a skill identity")
        # Preview enters here before snapshots/model work; refusing only when the
        # projection is finally written would leave an unsupported adoption half committed.
        self._require_projection_support()
        destination = self.path(alias)
        self.recover()
        self._recover_unpull_locked(local_id=identity.local_id)
        owner = alias_owner(self.config_dir, "skill", alias)
        existing = read_baseline(self.config_dir, "skill", identity.local_id)
        if existing is not None and existing.identity is not None:
            existing.identity.require_same_origin(identity)
        # A subscription owns lineage but has never installed content. It is
        # precisely the same adoption input, not permission to relink a live copy.
        resumable = (
            existing is not None
            and existing.identity == identity
            and existing.local_alias == alias
            and existing.content_state == "absent"
        )
        if (
            (owner is not None and owner != identity.local_id)
            or (existing is not None and not resumable)
            or (owner is not None and not resumable)
        ):
            raise LinkError("origin-conflict", "adoption requires an unlinked local folder")
        if self._projection(alias) is not None:
            raise LinkError("origin-conflict", "adoption alias has an existing projection")
        if not destination.is_dir():
            raise LinkError("alias-occupied", "adoption requires a local folder")
        for pending in self.journal.pending(kind="skill"):
            if pending.payload.get("local_alias") == alias:
                raise LinkError("local-concurrent-edit", "adoption alias has a pending transaction")
        return destination

    def adopt(
        self,
        identity: LinkIdentity,
        alias: str,
        document: SkillDocument | None,
        baseline: BaselineRecord,
        *,
        expected_tree_hash: str,
        snapshot: Mapping[str, Any],
        expected_policy_revision: str | None = None,
        basis: str = "adopt-merge",
        carried_paths: tuple[str, ...] = (),
        commit_admit: Callable[[], bool] | None = None,
        checkpoint: Callable[[str], None] | None = None,
    ) -> LocalTransaction:
        """CAS an unlinked ORIGINAL raw tree; None links without any content write.

        The snapshot supplied by preview must already be durable before model work.
        Journal hashes use raw bytes/modes, not the lossy document projection, so
        recovery can distinguish edits even in carried binary assets.
        """
        from local_operator.hub_sync.skill_adoption import local_projection, read_tree

        self._require_projection_support()
        if baseline.identity != identity or baseline.local_alias != alias:
            raise LinkError("origin-conflict", "adoption baseline identity does not match")
        if document is not None and document.name != alias:
            raise LinkError("skill-validation", "adoption document name differs from alias")
        if (
            SkillDocument.from_json(dict(baseline.fields)).fingerprint != baseline.fingerprint
            or parse_baseline_record(baseline.to_json(), "skill", identity.local_id) is None
        ):
            raise LinkError("baseline-unknown", "adoption baseline is invalid")
        notify = checkpoint or (lambda _phase: None)
        with config_write_lock(self.config_dir):
            destination = self.adoption_subject(identity, alias)
            tree = read_tree(destination)
            if tree.tree_hash != expected_tree_hash:
                raise LinkError("local-concurrent-edit", "local folder changed since preview")
            snapshot_path = Path(str(snapshot.get("path", "")))
            backups = self.config_dir / "hub" / "backups"
            if (
                snapshot_path.parent != backups
                or not snapshot_path.name.startswith(f"skill-adopt-{alias}-")
                or is_link(snapshot_path)
                or is_link(backups)
            ):
                raise LinkError("skill-validation", "adoption snapshot location is invalid")
            manifest_path = snapshot_path / "manifest.json"
            if is_link(manifest_path):
                raise LinkError("skill-validation", "adoption snapshot manifest is unsafe")
            persisted = json.loads(manifest_path.read_text())
            if (
                persisted != dict(snapshot)
                or snapshot.get("tree_hash") != expected_tree_hash
                or snapshot.get("manifest") != tree.manifest()
                or read_tree(snapshot_path / "content").tree_hash != expected_tree_hash
            ):
                raise LinkError("local-concurrent-edit", "adoption snapshot no longer matches")
            carried_paths = tuple(sorted(set(carried_paths)))
            if not set(carried_paths) <= {entry.path for entry in tree.entries}:
                raise LinkError("skill-validation", "carried asset is not in the local snapshot")
            if "SKILL.md" in carried_paths:
                raise LinkError("skill-validation", "SKILL.md cannot be excluded from projection")
            projection = {"alias": alias, "carried_paths": list(carried_paths)}
            if document is None:
                local_projection(tree, carried_paths=carried_paths)
            values = read_config_values(self.config_dir)
            if values is None and (self.config_dir / "config.yml").exists():
                raise LinkError("invalid-link-policy", "configuration is unreadable")
            policy = read_policy(values or {}, identity)
            if expected_policy_revision is not None and policy.revision != expected_policy_revision:
                raise LinkError("policy-revision-changed", "adoption policy changed")
            if commit_admit is not None and not commit_admit():
                raise PermissionError("the signed-in Team account or subscription changed")
            transaction = self.journal.prepare(
                identity,
                "pull",
                before_fingerprint=expected_tree_hash,
                after_fingerprint=expected_tree_hash if document is None else None,
                payload={
                    "adapter": "managed-skill-adopt",
                    "local_alias": alias,
                    "baseline": baseline.to_json(),
                    "snapshot": dict(snapshot),
                    "projection": projection,
                    "policy_revision": policy.revision,
                    "keep_raw": document is None,
                },
                basis=basis,
            )
            notify("prepared")
            _, staged, backup = self._locations(transaction)
            if document is not None:
                self._stage(transaction, document)
                for entry in tree.entries:
                    if entry.path not in carried_paths:
                        continue
                    target = staged / entry.path
                    if target.exists() or any(
                        (staged / file.path).is_relative_to(target) for file in document.files
                    ):
                        raise LinkError(
                            "adoption-needs-choice",
                            "carried asset collides with proposed document",
                        )
                    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(entry.data)
                        stream.flush()
                        os.fchmod(stream.fileno(), _sanitise_staged_mode(entry.mode))
                        os.fsync(stream.fileno())
                for directory, _, _ in os.walk(staged, topdown=False):
                    _sync_directory(Path(directory))
                after = read_tree(staged).tree_hash
                transaction = replace(transaction, after_fingerprint=after)
                self.journal.write(transaction)
            if read_tree(destination).tree_hash != expected_tree_hash:
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
                raise LinkError("local-concurrent-edit", "local folder changed during adoption")
            if document is not None:
                backup.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _sync_ancestors(backup.parent, self.config_dir / "hub")
                _sync_ancestors(staged.parent, self.config_dir / "hub")
                os.replace(destination, backup)
                _sync_directory(self.root)
                _sync_directory(backup.parent)
                notify("old-renamed")
                if read_tree(backup).tree_hash != expected_tree_hash:
                    os.replace(backup, destination)
                    _sync_directory(self.root)
                    self.journal.transition(
                        transaction,
                        "blocked",
                        error_class="local-concurrent-edit",
                    )
                    raise LinkError(
                        "local-concurrent-edit",
                        "local folder changed at adoption commit",
                    )
                os.replace(staged, destination)
                _sync_directory(self.root)
                _sync_directory(staged.parent)
                notify("new-renamed")
            if read_tree(destination).tree_hash != transaction.after_fingerprint:
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
                raise LinkError("local-concurrent-edit", "adopted folder changed at commit")
            transaction = self.journal.transition(transaction, "content-committed")
            notify("content-committed")
            self._finish_adoption(transaction)
            notify("complete")
            return self.journal.read(transaction.operation_id) or transaction

    def _finish_adoption(self, transaction: LocalTransaction) -> None:
        alias = validate_name(transaction.payload.get("local_alias"))
        identity = LinkIdentity.from_json(transaction.link)
        owner = alias_owner(self.config_dir, "skill", alias)
        if owner is not None and owner != identity.local_id:
            raise LinkError("origin-conflict", "adoption alias belongs to another origin")
        self._write_projection(alias, dict(transaction.payload["projection"]))
        self._finalize(transaction)

    def _recover_adoption(self, transaction: LocalTransaction) -> None:
        from local_operator.hub_sync.skill_adoption import read_tree

        self._require_projection_support()
        if transaction.phase == "blocked":
            return
        destination, staged, backup = self._locations(transaction)
        actual = read_tree(destination).tree_hash if destination.exists() else None
        if actual == transaction.after_fingerprint and (
            not transaction.payload.get("keep_raw") or transaction.phase == "content-committed"
        ):
            self._finish_adoption(transaction)
        elif actual is None and backup.exists():
            if read_tree(backup).tree_hash == transaction.before_fingerprint:
                os.replace(backup, destination)
                _sync_directory(self.root)
                _sync_directory(backup.parent)
                self.journal.transition(transaction, "aborted")
            else:
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
        elif actual == transaction.before_fingerprint:
            self.journal.transition(transaction, "aborted")
        else:
            self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")

    # -- unpull (content removal that keeps the link) -------------------------------

    def unpull_marker(self, local_id: str) -> Path:
        """The intent record for one unpull, named from the validated baseline path.

        ``baseline_path`` validates ``local_id`` as a single safe path segment; reusing
        it means the marker cannot be aimed outside ``hub/unpull`` by a crafted id.
        """
        return (
            self.config_dir
            / "hub"
            / "unpull"
            / baseline_path(self.config_dir, "skill", local_id).name
        )

    def _tombstone(self, local_id: str, operation: str) -> Path:
        return self.config_dir / "hub" / "backups" / f"skill-{local_id}-unpull-{operation}"

    def _record_absent(self, record: BaselineRecord) -> None:
        """The state write half of unpull, separated so recovery and tests can name it."""
        write_baseline(self.config_dir, replace(record, content_state="absent"))

    def path(self, alias: str) -> Path:
        validate_name(alias)
        path = self.root / alias
        if is_link(self.root) or is_link(path):
            raise LinkError("skill-validation", "managed skill root or alias is unsafe")
        return path

    def _document(self, alias: str) -> SkillDocument | None:
        path = self.path(alias)
        if not path.exists():
            return None
        if not path.is_dir():
            # A FILE is a different fact from an unowned skill directory (the
            # ``apply`` refusal), and it carries the same ``alias-occupied``
            # category the publish preview reports: the client keys on the code
            # rather than on words inside the sentence (D1), and the storage
            # layer cannot know which operation -- pull, publish, update or
            # unpull -- sent it here.
            raise LinkError(
                "alias-occupied",
                f"a file named {alias!r} is already in the skills folder; "
                "move it somewhere else, then try again",
            )
        projection = self._projection(alias)
        if projection is None:
            document = SkillDocument.from_directory(path)
        else:
            from local_operator.hub_sync.skill_adoption import (
                local_projection,
                read_tree,
            )

            document = local_projection(
                read_tree(path), carried_paths=projection["carried_paths"]
            ).with_name(alias)
        if document.name != alias:
            raise LinkError("skill-validation", "managed skill name must match its recorded alias")
        return document

    def snapshot(self, local_id: str) -> SkillSnapshot:
        with config_write_lock(self.config_dir):
            if not self._projection_supported():
                record = read_baseline(self.config_dir, "skill", local_id)
                if record is not None and record.local_alias is not None:
                    self._require_projection_absent(record.local_alias)
            self.recover(local_id=local_id)
            # A crashed unpull is settled BEFORE the record is read, so a reader
            # either sees the content (the rename never happened) or the explicit
            # absent state (the rename did) -- never the gap between the two.
            self._recover_unpull_locked(local_id=local_id)
            record = read_baseline(self.config_dir, "skill", local_id)
            if record is None or record.local_alias is None:
                raise LinkError("baseline-unknown", "managed skill has no recorded local alias")
            if record.content_state == "absent":
                raise LinkError("local-concurrent-edit", "managed skill is absent locally")
            document = self._document(record.local_alias)
            if document is None:
                raise LinkError("local-concurrent-edit", "managed skill is missing locally")
            return SkillSnapshot(local_id, record.local_alias, document, document.fingerprint)

    def _stage(
        self,
        record: LocalTransaction,
        document: SkillDocument,
        *,
        mode_source: Path | None = None,
    ) -> Path:
        # Refuse unsupported/unsafe projection reads before even staging bytes.
        projection = self._projection(document.name)
        hub = self.config_dir / "hub"
        staging = hub / "staging"
        operation = staging / record.operation_id
        content = operation / "content"
        for directory in (hub, staging, operation, content):
            if is_link(directory):
                raise LinkError("skill-validation", "managed skill staging is unsafe")
            directory.mkdir(mode=0o700, exist_ok=True)
        # The PREVIOUS local copy is the source of each file's mode. Validate the
        # payload value on the same boundary the commit uses (Any -> checked
        # kebab-case name) and let ``path`` keep its own symlink refusal.
        # ``mode_source`` names another folder to inherit modes from when this
        # alias has no predecessor yet (a copy of a read-only skill keeps its
        # executable ``scripts/`` rather than silently defaulting them to 0644).
        previous = self.path(validate_name(record.payload.get("local_alias")))
        if mode_source is not None and not previous.exists():
            previous = mode_source
        for file in document.files:
            target = content / file.path
            parent = content
            for component in Path(file.path).parts[:-1]:
                parent = parent / component
                parent.mkdir(mode=0o700, exist_ok=True)
            # Create private, then widen: the file never exists under a broader
            # mode than the one it ends up with, and the chmod lands BEFORE the
            # fsync so the mode is as durable as the bytes it belongs to.
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(file.content.encode("utf-8"))
                stream.flush()
                os.chmod(target, _staged_file_mode(previous / file.path))
                os.fsync(stream.fileno())
        if projection is not None and previous.exists():
            from local_operator.hub_sync.skill_adoption import read_tree

            for entry in read_tree(previous).entries:
                if entry.path not in projection["carried_paths"]:
                    continue
                target = content / entry.path
                if target.exists():
                    raise LinkError(
                        "adoption-needs-choice",
                        "hub file collides with carried local asset",
                    )
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(entry.data)
                    stream.flush()
                    os.chmod(target, _sanitise_staged_mode(entry.mode))
                    os.fsync(stream.fileno())
        for directory, _children, _files in os.walk(content, topdown=False):
            _sync_directory(Path(directory))
        if self._fingerprint_path(content, alias=document.name) != document.fingerprint:
            raise LinkError("local-concurrent-edit", "staged skill does not match its proposal")
        return content

    def _locations(self, transaction: LocalTransaction) -> tuple[Path, Path, Path]:
        # validate_name AUTHENTICATES the payload value (Any -> a checked
        # kebab-case name) and returns it; binding the return carries that
        # runtime verification into the type at this one payload boundary.
        alias = validate_name(transaction.payload.get("local_alias"))
        destination = self.path(alias)
        staged = self.config_dir / "hub" / "staging" / transaction.operation_id / "content"
        backups = self.config_dir / "hub" / "backups"
        backup = backups / f"skill-{transaction.local_id}-{transaction.operation_id}"
        for directory in (
            self.config_dir / "hub",
            self.config_dir / "hub" / "staging",
            staged.parent,
            staged,
            backups,
            backup,
        ):
            if is_link(directory):
                raise LinkError("skill-validation", "managed skill transaction path is unsafe")
        return destination, staged, backup

    def _fingerprint_path(self, path: Path, *, alias: str | None = None) -> str | None:
        if not path.exists():
            return None
        projection = self._projection(alias) if alias is not None else None
        if projection is None:
            return SkillDocument.from_directory(path).fingerprint
        from local_operator.hub_sync.skill_adoption import local_projection, read_tree

        assert alias is not None
        document = local_projection(read_tree(path), carried_paths=projection["carried_paths"])
        return document.with_name(alias).fingerprint

    def _raw_hash(self, path: Path) -> str | None:
        from local_operator.hub_sync.skill_adoption import read_tree

        return read_tree(path).tree_hash if path.exists() else None

    def _raw_matches(self, transaction: LocalTransaction, path: Path, key: str) -> bool:
        # Old journals have only canonical ancestry pins. New writes additionally
        # pin bytes/modes, including explicitly excluded local assets.
        return key not in transaction.payload or self._raw_hash(path) == transaction.payload[key]

    def _manager(self) -> ConfigManager:
        # A recovery reader must not seed defaults or move an unreadable file
        # aside merely by constructing the existing config loader.
        if (
            read_config_values(self.config_dir) is None
            and (self.config_dir / "config.yml").exists()
        ):
            raise LinkError("invalid-link-policy", "configuration is unreadable")
        return ConfigManager(self.config_dir)

    def _finalize(self, transaction: LocalTransaction) -> None:
        if transaction.basis == LOCAL_EDIT_BASIS:
            # The basis is a string read back from disk, and it SKIPS the
            # baseline/policy settlement -- so it is trusted only when the record
            # has the shape ``author`` writes: the reserved local-edit origin and
            # no baseline payload. Anything else claiming it is a malformed or
            # forged journal record, never a licence to skip finalisation.
            if transaction.link.get("hub_source") != _LOCAL_EDIT_SOURCE or (
                "baseline" in transaction.payload
            ):
                raise TransactionError(
                    "local-concurrent-edit", "local-edit journal record is malformed"
                )
            # A local edit has no baseline or policy to settle (see
            # ``LOCAL_EDIT_BASIS``); completing the journal record is all of it.
            self.journal.transition(transaction, "complete")
            return
        value = transaction.payload.get("baseline")
        if not isinstance(value, Mapping):
            raise TransactionError("baseline-unknown", "skill integration baseline is missing")
        # The adapter wrote this complete baseline before content commit. Parse
        # it through the same strict side-store reader, never an imported skill
        # metadata field, and keep every other baseline/receipt field intact.
        identity = LinkIdentity.from_json(transaction.link)
        if identity.kind != "skill":
            raise LinkError("origin-conflict", "skill integration origin is invalid")
        existing = read_baseline(self.config_dir, "skill", transaction.local_id)
        if existing is not None and existing.identity is not None:
            existing.identity.require_same_origin(identity)
        if value.get("kind") != "skill" or value.get("local_id") != transaction.local_id:
            raise LinkError(
                "origin-conflict", "skill integration baseline targets another artifact"
            )
        if value.get("identity") != identity.to_json():
            raise LinkError("origin-conflict", "skill integration baseline targets another origin")
        restored = parse_baseline_record(dict(value), "skill", transaction.local_id)
        if restored is None or restored.local_alias != transaction.payload["local_alias"]:
            raise TransactionError("baseline-unknown", "skill integration baseline is invalid")
        if SkillDocument.from_json(dict(restored.fields)).fingerprint != restored.fingerprint:
            raise TransactionError(
                "baseline-unknown", "skill integration baseline fingerprint is invalid"
            )
        manager = self._manager()
        # A newly imported private link must never be visible with a kind's
        # default policy, even if the process stops between these two writes.
        if identity.visibility == "org":
            materialize_policy(
                manager, identity, legacy_subscribe_hint=restored.legacy_subscribe_hint
            )
        write_baseline(self.config_dir, restored)
        if identity.visibility != "org":
            materialize_policy(
                manager, identity, legacy_subscribe_hint=restored.legacy_subscribe_hint
            )
        self.journal.transition(transaction, "complete")

    def _swap(
        self,
        transaction: LocalTransaction,
        destination: Path,
        staged: Path,
        backup: Path,
        before: str | None,
        document: SkillDocument,
        notify: Callable[[str], None],
    ) -> None:
        """The two-rename directory swap, shared by ``apply`` and ``author``.

        Caller holds ``config_write_lock`` and has already compared ``before`` with
        the live bytes; a mismatch found INSIDE the swap (an external editor, which
        ignores advisory locks) restores the original and blocks the record.
        """
        self.root.mkdir(mode=0o700, exist_ok=True)
        backup.parent.mkdir(mode=0o700, exist_ok=True)
        # A rename is durable only in the directory whose entries changed.
        # The backup/staging PARENT entries (and any ancestor created this
        # call) are fsynced exactly once before the swap, so a power loss
        # cannot leave the newly-created hubs undurable; no blanket fsync of
        # unrelated tree members (reviewer R4).
        _sync_ancestors(backup.parent, self.config_dir / "hub")
        _sync_ancestors(staged.parent, self.config_dir / "hub")
        if before != document.fingerprint:
            old_moved = False
            if destination.exists():
                try:
                    replace_waited(destination, backup)
                except PermissionError as exc:
                    self._close_busy(transaction, staged, exc)
                old_moved = True
                _sync_directory(self.root)
                notify("old-renamed")
                # Catch an external edit between precondition read and the
                # old directory rename; the backup contains those real bytes.
                if self._fingerprint_path(
                    backup, alias=document.name
                ) != before or not self._raw_matches(transaction, backup, "raw_before"):
                    replace_waited(backup, destination)
                    self.journal.transition(
                        transaction, "blocked", error_class="local-concurrent-edit"
                    )
                    raise LinkError("local-concurrent-edit", "managed skill changed during commit")
            if not self._raw_matches(transaction, staged, "raw_after"):
                if backup.exists():
                    replace_waited(backup, destination)
                    _sync_directory(self.root)
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
                raise LinkError("local-concurrent-edit", "managed staging changed during commit")
            try:
                replace_waited(staged, destination)
            except PermissionError as exc:
                if old_moved:
                    try:
                        replace_waited(backup, destination)
                    except OSError:
                        pass
                self._close_busy(transaction, staged, exc)
            _sync_directory(self.root)
            notify("new-renamed")
        raw_key = "raw_after" if before != document.fingerprint else "raw_before"
        if self._fingerprint_path(
            destination, alias=document.name
        ) != document.fingerprint or not self._raw_matches(transaction, destination, raw_key):
            self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
            raise LinkError("local-concurrent-edit", "managed skill changed after commit")

    def _close_busy(
        self, transaction: LocalTransaction, staged: Path, exc: PermissionError
    ) -> None:
        """A rename refused because another program holds the folder: put old back and say so."""
        try:
            self.journal.transition(transaction, "blocked", error_class="skill-folder-in-use")
        except Exception:
            pass
        for leftover in (staged, staged.parent):
            try:
                shutil.rmtree(leftover)
            except OSError:
                pass
        raise LinkError(
            "skill-folder-in-use",
            "The skill folder is in use by another program. Close the program or terminal "
            "using it, then try again.",
        ) from exc

    def apply(
        self,
        identity: LinkIdentity,
        alias: str,
        document: SkillDocument,
        baseline: BaselineRecord,
        *,
        expected_fingerprint: str | None,
        expected_policy_revision: str | None = None,
        automatic: bool = False,
        basis: str = "integrated-baseline",
        commit_admit: Callable[[], bool] | None = None,
        checkpoint: Callable[[str], None] | None = None,
    ) -> LocalTransaction:
        """Commit already-validated merged bytes; no model/network calls here.

        ``document`` is the exact LOCAL alias-rendered proposal. Baseline fields
        are actual canonical remote R, not that local result. A new destination
        must be absent, or already belong to this immutable local id; an unknown
        authored folder is never overwritten by a pull.
        """
        if (
            identity.kind != "skill"
            or baseline.identity != identity
            or baseline.local_alias != alias
        ):
            raise LinkError("origin-conflict", "managed skill integration identity does not match")
        validate_name(alias)
        if document.name != alias:
            raise LinkError("skill-validation", "managed skill name must match its local alias")
        if not self._projection_supported():
            self._require_projection_absent(alias)
        # Test fault-injection ONLY; production notifications run after return,
        # never inside the config/definition transaction lock.
        notify = checkpoint or (lambda _phase: None)
        with config_write_lock(self.config_dir):
            self.recover(local_id=identity.local_id)
            # A completed-then-crashed unpull leaves an intent marker (and its
            # tombstone) behind. Content is about to be written, so settle it
            # FIRST: an old marker left lying would later let a genuine loss be
            # read as a deliberate absence. Settling also aborts a marker whose
            # rename never happened, which leaves the content this call expects.
            self._recover_unpull_locked(local_id=identity.local_id)
            current_record = read_baseline(self.config_dir, "skill", identity.local_id)
            current = self._document(alias)
            # ALIAS OWNERSHIP IS DURABLE, NOT LIVE-DIRECTORY-LOCAL. A crash
            # between the two renames leaves the alias absent from the root while
            # its baseline still owns it; reading only the live directory let a
            # DIFFERENT origin install the same alias and then serve the other
            # origin's text (reviewer R5). An alias that belongs to another
            # immutable local id is refused, present or not.
            owner = alias_owner(self.config_dir, "skill", alias)
            if owner is not None and owner != identity.local_id:
                raise LinkError(
                    "origin-conflict", "managed alias belongs to another local skill origin"
                )
            if current is not None and (
                current_record is None
                or current_record.local_alias != alias
                or current_record.identity != identity
            ):
                # Reached by pull, publish AND update: name the standing fact
                # and the remedy every one of them shares. Do NOT name "pull"
                # here -- update arrives through the same chokepoint. The code
                # is ``alias-occupied``, not ``origin-conflict``: a name
                # collision is not a lineage conflict, and the desktop keys its
                # "that alias is already used" copy on the category.
                raise LinkError(
                    "alias-occupied",
                    f"a skill named {alias!r} already exists on this machine outside the hub; "
                    "move it elsewhere or give it a different name, then try again",
                )
            before = current.fingerprint if current is not None else None
            if before != expected_fingerprint:
                raise LinkError("local-concurrent-edit", "managed skill changed before integration")
            values = read_config_values(self.config_dir)
            if values is None and (self.config_dir / "config.yml").exists():
                raise LinkError("invalid-link-policy", "configuration is unreadable")
            policy = read_policy(values or {}, identity)
            if expected_policy_revision is not None and policy.revision != expected_policy_revision:
                raise LinkError("policy-revision-changed", "link policy changed before integration")
            if automatic and not policy.policy.subscribe:
                raise LinkError("policy-revision-changed", "subscription is off")
            transaction = self.journal.prepare(
                identity,
                "pull",
                before_fingerprint=before,
                after_fingerprint=document.fingerprint,
                payload={
                    "adapter": "managed-skill",
                    "local_alias": alias,
                    "baseline": baseline.to_json(),
                    "policy_revision": policy.revision,
                    "automatic": automatic,
                    "raw_before": self._raw_hash(self.path(alias)),
                },
                basis=basis,
            )
            lease = self.journal.claim(transaction.operation_id)
            if not lease.__enter__():
                lease.__exit__(None, None, None)
                raise TransactionError(
                    "local-concurrent-edit", "skill transaction is already active"
                )
        try:
            # Slow fsync preparation is outside the short read/commit lock. Actual
            # bytes/policy are checked again when the prepared directory is ready.
            staged = self._stage(transaction, document)
            transaction = replace(
                transaction,
                payload={
                    **transaction.payload,
                    "raw_after": self._raw_hash(staged),
                },
            )
            self.journal.write(transaction)
            notify("staged")
            with config_write_lock(self.config_dir):
                destination, _staged, backup = self._locations(transaction)
                fresh = self._fingerprint_path(destination, alias=alias)
                if fresh != before or not self._raw_matches(transaction, destination, "raw_before"):
                    self.journal.transition(
                        transaction, "blocked", error_class="local-concurrent-edit"
                    )
                    raise LinkError(
                        "local-concurrent-edit", "managed skill changed during preparation"
                    )
                values = read_config_values(self.config_dir)
                if values is None and (self.config_dir / "config.yml").exists():
                    raise LinkError("invalid-link-policy", "configuration is unreadable")
                fresh_policy = read_policy(values or {}, identity)
                if commit_admit is not None and not commit_admit():
                    self.journal.transition(
                        transaction, "aborted", error_class="policy-revision-changed"
                    )
                    raise PermissionError("the signed-in Team account or subscription changed")
                if fresh_policy.revision != transaction.payload["policy_revision"]:
                    self.journal.transition(
                        transaction, "aborted", error_class="policy-revision-changed"
                    )
                    raise LinkError(
                        "policy-revision-changed", "link policy changed during preparation"
                    )
                if self._fingerprint_path(
                    staged, alias=alias
                ) != document.fingerprint or not self._raw_matches(
                    transaction, staged, "raw_after"
                ):
                    self.journal.transition(
                        transaction, "blocked", error_class="local-concurrent-edit"
                    )
                    raise LinkError(
                        "local-concurrent-edit", "managed staging changed before commit"
                    )
                self._swap(transaction, destination, staged, backup, before, document, notify)
                transaction = self.journal.transition(transaction, "content-committed")
                notify("content-committed")
                self._finalize(transaction)
                notify("complete")
                return self.journal.read(transaction.operation_id) or transaction

        finally:
            lease.__exit__(None, None, None)

    # -- authoring: a LOCAL edit, never an integration -----------------------------------

    def _edit_subject(self, alias: str) -> tuple[str, BaselineRecord | None]:
        """``(journal local id, link baseline or None)`` for an edit of ``alias``.

        Ownership is read from the durable baselines (``alias_owner``), not from
        the directory, so an alias whose link is mid-crash is still its link's.
        Whatever crashed for that id is settled FIRST -- a half-finished unpull or
        pull must be resolved before the edit reads "the current bytes".
        """
        owner = alias_owner(self.config_dir, "skill", alias)
        local_id = owner if owner is not None else f"local-{alias}"
        self.recover(local_id=local_id)
        if owner is not None:
            self._recover_unpull_locked(local_id=owner)
        record = read_baseline(self.config_dir, "skill", owner) if owner is not None else None
        if owner is not None and record is None:
            raise LinkError("baseline-unknown", "the skill's link baseline is unreadable")
        return local_id, record

    def refuse_live_transaction(self, local_id: str) -> None:
        # After ``recover`` the only unsettled records left are (a) blocked ones --
        # recovery already declared them dead, ``apply`` ignores them too, and
        # refusing on them would lock a skill forever -- and (b) one whose lease a
        # LIVE writer still holds. Racing (b) would swap a directory it is staging.
        for record in self.journal.pending(kind="skill", local_id=local_id):
            if record.phase != "blocked" and record.payload.get("adapter") == "managed-skill":
                raise TransactionError(
                    "local-concurrent-edit", "skill transaction is already active"
                )

    def author(
        self,
        alias: str,
        document: SkillDocument,
        expected_fingerprint: str | None,
        *,
        mode_source: Path | None = None,
        checkpoint: Callable[[str], None] | None = None,
    ) -> AuthoredSkill:
        """Commit bytes the USER (or an editor acting for them) authored locally.

        WHY THIS IS NOT ``apply``. ``apply`` integrates REMOTE bytes: it advances
        the link baseline to what it wrote and settles the policy. A local edit is
        the opposite fact -- the folder now differs from the baseline -- and that
        difference is exactly what the link check reports as ``local-only`` /
        ``both-changed`` and the outbound path merges. Advancing the baseline
        here would erase the signal that the change is local and unpublished. So
        this reuses the staging and the two-rename swap but journals
        ``basis="local-edit"``, whose ``_finalize`` touches neither baseline nor
        policy, and crash recovery (``_recover_one``) settles it by bytes alone.

        ``expected_fingerprint`` is a compare-and-swap on the CURRENT folder:
        ``None`` means "create, and the name must be free" (an existing folder or
        a link that owns the alias is ``alias-occupied``); a string means "update
        the folder that fingerprints to this", and anything else is
        ``local-concurrent-edit`` with the disk untouched. An update whose result
        is already on disk is a no-op success, so a retry after a lost response
        does not 409 against its own first effect.

        Linked and unlinked skills share this path and the same root lock, so a
        reader (``managed_skill_read``) never sees the half-swapped directory.
        Bundle-form links and unpulled (absent) links are not editable here.
        """
        validate_name(alias)
        if document.name != alias:
            raise LinkError("skill-validation", "managed skill name must match its local alias")
        notify = checkpoint or (lambda _phase: None)
        with config_write_lock(self.config_dir):
            local_id, record = self._edit_subject(alias)
            # A create names a FREE alias; a link that owns it (even unpulled or a
            # bundle) makes the name occupied, which is the answer the caller can
            # act on. "Not editable" is only the answer for an UPDATE.
            if record is not None and expected_fingerprint is not None:
                if "bundle" in (record.fields or {}) or record.content_state == "absent":
                    raise LinkError(
                        "skill-not-editable", "this skill's link has no editable text copy here"
                    )
            self.refuse_live_transaction(local_id)
            destination = self.path(alias)
            if expected_fingerprint is None:
                if record is not None or destination.exists():
                    raise LinkError(
                        "alias-occupied",
                        f"a skill named {alias!r} already exists on this machine",
                    )
                before: str | None = None
            else:
                current = self._document(alias)
                if current is None:
                    raise LinkError("skill-not-found", "no such skill in the managed skills folder")
                before = current.fingerprint
                if before == document.fingerprint:
                    return AuthoredSkill(
                        alias,
                        local_id,
                        before,
                        before,
                        record.fingerprint if record is not None else None,
                        record is not None,
                        False,
                    )
                if before != expected_fingerprint:
                    raise LinkError("local-concurrent-edit", "the skill changed since it was read")
            transaction = self.journal.prepare(
                LinkIdentity("skill", local_id, _LOCAL_EDIT_SOURCE, "public", None, "local-edit"),
                "pull",
                before_fingerprint=before,
                after_fingerprint=document.fingerprint,
                payload={
                    "adapter": "managed-skill",
                    "local_alias": alias,
                    "raw_before": self._raw_hash(destination),
                },
                basis=LOCAL_EDIT_BASIS,
            )
            lease = self.journal.claim(transaction.operation_id)
            if not lease.__enter__():
                lease.__exit__(None, None, None)
                raise TransactionError(
                    "local-concurrent-edit", "skill transaction is already active"
                )
        try:
            # Slow fsync staging happens outside the short root lock; the bytes
            # are compared again under it before anything is renamed.
            staged = self._stage(transaction, document, mode_source=mode_source)
            transaction = replace(
                transaction,
                payload={
                    **transaction.payload,
                    "raw_after": self._raw_hash(staged),
                },
            )
            self.journal.write(transaction)
            notify("staged")
            with config_write_lock(self.config_dir):
                destination, _staged, backup = self._locations(transaction)
                if self._fingerprint_path(
                    destination, alias=alias
                ) != before or not self._raw_matches(transaction, destination, "raw_before"):
                    self.journal.transition(
                        transaction, "blocked", error_class="local-concurrent-edit"
                    )
                    raise LinkError(
                        "local-concurrent-edit", "managed skill changed during preparation"
                    )
                if self._fingerprint_path(
                    staged, alias=alias
                ) != document.fingerprint or not self._raw_matches(
                    transaction, staged, "raw_after"
                ):
                    self.journal.transition(
                        transaction, "blocked", error_class="local-concurrent-edit"
                    )
                    raise LinkError(
                        "local-concurrent-edit", "managed staging changed before commit"
                    )
                self._swap(transaction, destination, staged, backup, before, document, notify)
                transaction = self.journal.transition(transaction, "content-committed")
                notify("content-committed")
                self._finalize(transaction)
                notify("complete")
                settled = read_baseline(self.config_dir, "skill", local_id) if record else None
                return AuthoredSkill(
                    alias,
                    local_id,
                    before,
                    document.fingerprint,
                    settled.fingerprint if settled is not None else None,
                    record is not None,
                    True,
                )
        finally:
            lease.__exit__(None, None, None)

    def keep_copy(self, alias: str) -> Path:
        """COPY a skill folder to ``hub/backups/skill-local-<alias>-<op>`` and return it.

        For a removal that is about to destroy the only copy of local edits (the
        unpull of a modified linked skill deletes its own tombstone). Symlinks are
        copied AS links, never followed: the backup must not pull outside bytes in.
        """
        validate_name(alias)
        with config_write_lock(self.config_dir):
            source = self.path(alias)
            backup = self.config_dir / "hub" / "backups" / f"skill-local-{alias}-{uuid.uuid4().hex}"
            for directory in (self.config_dir / "hub", backup.parent):
                if is_link(directory):
                    raise LinkError("skill-validation", "managed skill backup path is unsafe")
            backup.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _sync_ancestors(backup.parent, self.config_dir / "hub")
            shutil.copytree(source, backup, symlinks=True)
            _sync_directory(backup.parent)
            return backup

    def remove_local(self, alias: str) -> Path:
        """Take an UNLINKED skill out of the skills folder, KEEPING its bytes.

        A single same-filesystem rename into ``hub/backups/skill-local-<alias>-<op>``:
        atomic (a reader sees the skill or not, never half), recoverable by hand,
        and never an ``rmtree`` -- the user's authored text is not ours to destroy.
        A linked alias is refused: removing one is :meth:`unpull`, which keeps the
        link. No journal is needed because there is no second step to crash between.
        """
        validate_name(alias)
        with config_write_lock(self.config_dir):
            if alias_owner(self.config_dir, "skill", alias) is not None:
                raise LinkError("origin-conflict", "a linked skill is removed by unpulling it")
            self.recover(local_id=f"local-{alias}")
            self.refuse_live_transaction(f"local-{alias}")
            source = self.path(alias)
            if not source.exists():
                raise LinkError("skill-not-found", "no such skill in the managed skills folder")
            if not source.is_dir():
                raise LinkError(
                    "alias-occupied",
                    f"a file named {alias!r} is in the skills folder, not a skill",
                )
            backup = self.config_dir / "hub" / "backups" / f"skill-local-{alias}-{uuid.uuid4().hex}"
            for directory in (self.config_dir / "hub", backup.parent):
                if is_link(directory):
                    raise LinkError("skill-validation", "managed skill backup path is unsafe")
            backup.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _sync_ancestors(backup.parent, self.config_dir / "hub")
            os.replace(source, backup)
            _sync_directory(self.root)
            _sync_directory(backup.parent)
            return backup

    def recover(self, *, local_id: str | None = None) -> None:
        """Recover only skill commits; never lock/recover an agent from a reader."""
        with config_write_lock(self.config_dir):
            for transaction in self.journal.pending(kind="skill", local_id=local_id):
                adapter = transaction.payload.get("adapter")
                if adapter not in ("managed-skill", "managed-skill-adopt"):
                    continue
                try:
                    if not self._projection_supported():
                        if adapter == "managed-skill-adopt":
                            self._require_projection_support()
                        self._require_projection_absent(
                            validate_name(transaction.payload.get("local_alias"))
                        )
                    with self.journal.claim(transaction.operation_id) as claimed:
                        if claimed:
                            if adapter == "managed-skill-adopt":
                                self._recover_adoption(transaction)
                            else:
                                self._recover_one(transaction)
                except OSError as exc:
                    # A folder held while an interrupted swap is put back (a scanner or
                    # antivirus) is momentary, not a damaged record. Blocking it would
                    # close the only automatic repair and hide the skill until someone
                    # edits the journal by hand. Leave it pending for the next read;
                    # recovery aimed at THIS local id still re-raises.
                    logger.warning(
                        "will retry skill transaction %s after %s",
                        transaction.operation_id,
                        exc,
                    )
                    if local_id is not None:
                        raise
                except (LinkError, TransactionError, SkillValidationError, ValueError):
                    # Recovery aimed at THIS local id refuses BEFORE touching the record:
                    # a caller asking about one skill must not block a content-committed
                    # transaction (or a forged alias) on its way out. A bulk read
                    # (local_id=None) closes only the unusable record so every other
                    # skill stays readable.
                    if local_id is not None:
                        raise
                    logger.warning(
                        "could not recover skill transaction %s", transaction.operation_id
                    )
                    try:
                        self.journal.transition(
                            transaction, "blocked", error_class="unreadable-record"
                        )
                    except Exception:
                        pass

    # -- unpull: remove the managed copy, keep the link ------------------------------

    def unpull(self, local_id: str) -> BaselineRecord:
        """Remove one skill's managed directory and record ``content_state: absent``.

        The link is the membership: baseline, alias reservation and policy all stay,
        so a later check/apply can reinstall from the same origin and no other origin
        can claim the alias meanwhile. The removal is a SAME-FILESYSTEM rename into
        the hub backup area (atomic, so a reader never sees a half-deleted directory),
        then the state write, then the tombstone is dropped. The intent marker is what
        makes the gap recoverable: a crash after the rename leaves the marker and the
        tombstone, and :meth:`recover_unpull` finishes the state write from that
        evidence instead of inferring absence from a missing directory.

        Already-absent is a no-op success -- unpull is an idempotent state transition,
        not a delete, so a retried request must not fail on its own earlier effect.
        """
        with config_write_lock(self.config_dir):
            if not self._projection_supported():
                record = read_baseline(self.config_dir, "skill", local_id)
                if record is not None and record.local_alias is not None:
                    self._require_projection_absent(record.local_alias)
            # Settle a crashed PULL first, exactly as a reader does: its journal
            # may be mid-swap, and unpull must see the real destination (or none)
            # instead of refusing a stale state.
            self.recover(local_id=local_id)
            self._recover_unpull_locked(local_id=local_id)
            record = read_baseline(self.config_dir, "skill", local_id)
            if record is None or record.identity is None or record.local_alias is None:
                raise LinkError("baseline-unknown", "managed skill has no recorded local alias")
            if record.content_state == "absent":
                return record
            alias = record.local_alias
            destination = self.path(alias)
            if not destination.exists():
                # No marker and no directory: this is the genuine loss the check
                # already reports, not a state this route may paper over.
                raise LinkError("local-concurrent-edit", "managed skill is missing locally")
            if not destination.is_dir():
                # Same fact and same code as ``_document``: a file holds the
                # name, so recovery reuses that category and sentence rather
                # than the skill one.
                raise LinkError(
                    "alias-occupied",
                    f"a file named {alias!r} is already in the skills folder; "
                    "move it somewhere else, then try again",
                )
            operation = uuid.uuid4().hex
            tombstone = self._tombstone(local_id, operation)
            marker = self.unpull_marker(local_id)
            for directory in (
                self.config_dir / "hub",
                marker.parent,
                tombstone.parent,
            ):
                if is_link(directory):
                    raise LinkError("skill-validation", "managed skill unpull path is unsafe")
            marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            tombstone.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _sync_ancestors(marker.parent, self.config_dir / "hub")
            _sync_ancestors(tombstone.parent, self.config_dir / "hub")
            atomic_json(
                marker,
                {
                    "operation": operation,
                    "local_id": local_id,
                    "alias": alias,
                    "tombstone": tombstone.name,
                },
            )
            os.replace(destination, tombstone)
            # A rename changes entries in BOTH directories: the removal in the
            # skills root and the addition in the backups root. Syncing only one
            # leaves a power-loss window where the tombstone is absent and the
            # state write lands anyway -- the fourth case, a link that reports
            # content it cannot show.
            _sync_directory(self.root)
            _sync_directory(tombstone.parent)
            self._retire_projection(alias)
            self._record_absent(record)
            marker.unlink(missing_ok=True)
            # Deleting the tombstone is allowed once the state is durable: the
            # link no longer points at those bytes and no reader resolves them.
            shutil.rmtree(tombstone, ignore_errors=True)
            _sync_directory(tombstone.parent)
            settled = read_baseline(self.config_dir, "skill", local_id)
            return settled if settled is not None else replace(record, content_state="absent")

    def recover_unpull(self, *, local_id: str | None = None) -> None:
        """Public recovery entry for a caller that is not already holding the lock."""
        with config_write_lock(self.config_dir):
            self._recover_unpull_locked(local_id=local_id)

    def _recover_unpull_locked(self, *, local_id: str | None = None) -> None:
        """Settle crashed unpull attempts from their durable evidence.

        Only the THIRD case may WRITE ``absent``:

        * state already absent -> the state write landed; drop any leftover marker
          and tombstone;
        * destination still present -> the rename never happened; abort the intent
          and leave the content exactly as it is;
        * destination gone AND tombstone present -> our rename happened and the
          state write did not; finish it, then drop the tombstone.

        Destination gone with NO tombstone is the fourth case and is DELIBERATELY
        not settled: nothing proves the copy was ours to remove, so the marker is
        dropped and the genuine loss stays the error it is today.
        """

        if local_id is not None:
            markers = [self.unpull_marker(local_id)]
        else:
            directory = self.config_dir / "hub" / "unpull"
            try:
                markers = sorted(directory.glob("skill-*.json"))
            except OSError:
                return
        for marker in markers:
            if not marker.exists():
                continue
            if is_link(marker):
                logger.warning("ignoring symlinked unpull marker %s", marker)
                continue
            try:
                payload = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("ignoring unreadable unpull marker %s", marker)
                continue
            if not isinstance(payload, Mapping):
                continue
            attempted_id = payload.get("local_id")
            marker_id = marker.name[len("skill-") : -len(".json")]
            if not isinstance(attempted_id, str) or attempted_id != marker_id:
                continue
            # The id must be ONE safe path segment; ``baseline_path`` is the
            # same validator every other hub path uses, and its basename is
            # exactly this marker's expected name.
            try:
                expected_marker = baseline_path(self.config_dir, "skill", attempted_id)
            except Exception:  # noqa: BLE001 - a tampered id names no marker of ours
                logger.warning("ignoring malformed unpull marker %s", marker)
                continue
            if marker.name != expected_marker.name:
                continue
            if local_id is not None and attempted_id != local_id:
                continue
            operation = payload.get("operation")
            alias = payload.get("alias")
            tombstone_name = payload.get("tombstone")
            expected_tombstone = f"skill-{attempted_id}-unpull-{operation}"
            # THE TOMBSTONE MUST BE EXACTLY ONE NAME UNDER hub/backups. The
            # operation is a uuid4 hex and the id is validated above, so the
            # equality check alone confines it -- but the separator/traversal
            # checks are stated explicitly because this is the ALLOW-LISTED
            # ``rmtree``: on Windows a backslash is a separator too, and a
            # crafted marker must never aim this call at another directory
            # (``..\..\sessions\<id>``). No path is joined before this passes.
            if (
                not isinstance(operation, str)
                or not _UNPULL_OPERATION.fullmatch(operation)
                or not isinstance(alias, str)
                or not isinstance(tombstone_name, str)
                or tombstone_name != expected_tombstone
                or any(separator in tombstone_name for separator in ("/", "\\"))
                or ".." in tombstone_name
            ):
                logger.warning("ignoring malformed unpull marker %s", marker)
                continue
            if not self._projection_supported():
                self._require_projection_absent(validate_name(alias))
            record = read_baseline(self.config_dir, "skill", attempted_id)
            if record is None:
                marker.unlink(missing_ok=True)
                continue
            if record.local_alias != alias:
                # The alias cannot change for one local id; a marker naming another
                # one belongs to a superseded attempt and cannot describe this copy.
                marker.unlink(missing_ok=True)
                continue
            tombstone = self.config_dir / "hub" / "backups" / tombstone_name
            if record.content_state == "absent":
                self._retire_projection(alias)
                marker.unlink(missing_ok=True)
                shutil.rmtree(tombstone, ignore_errors=True)
                continue
            try:
                destination = self.path(alias)
            except LinkError:
                continue
            if destination.exists():
                marker.unlink(missing_ok=True)
                continue
            if not tombstone.exists():
                marker.unlink(missing_ok=True)
                continue
            self._retire_projection(alias)
            self._record_absent(record)
            marker.unlink(missing_ok=True)
            shutil.rmtree(tombstone, ignore_errors=True)

    def _recover_one(self, transaction: LocalTransaction) -> None:
        if transaction.phase == "blocked":
            return
        destination, staged, backup = self._locations(transaction)
        actual = self._fingerprint_path(destination, alias=transaction.payload["local_alias"])
        if actual == transaction.after_fingerprint:
            if (
                "raw_before" in transaction.payload
                and "raw_after" not in transaction.payload
                and transaction.before_fingerprint != transaction.after_fingerprint
            ):
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
                return
            key = (
                "raw_before"
                if transaction.before_fingerprint == transaction.after_fingerprint
                else "raw_after"
            )
            if not self._raw_matches(transaction, destination, key):
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
                return
            self._finalize(transaction)
            return
        if actual is None and backup.exists() and staged.exists():
            if self._fingerprint_path(
                backup, alias=transaction.payload["local_alias"]
            ) != transaction.before_fingerprint or not self._raw_matches(
                transaction, backup, "raw_before"
            ):
                # External editors do not hold the advisory lease. Even a crash
                # gap is not permission to promote an unexpectedly changed backup.
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
                return
            # A crash in the two-rename gap restores the real original;
            # it does not blindly finish a now-unconfirmed prepared pull.
            os.replace(backup, destination)
            _sync_directory(self.root)
            self.journal.transition(transaction, "aborted")
            return
        if actual == transaction.before_fingerprint:
            if not self._raw_matches(transaction, destination, "raw_before"):
                self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")
                return
            self.journal.transition(transaction, "aborted")
            if staged.exists():
                shutil.rmtree(staged)  # only this operation's own prepared tree
            return
        self.journal.transition(transaction, "blocked", error_class="local-concurrent-edit")


# Frozen at import time so class-level monkeypatches bypass the shared empty-journal shortcut.
_DEFAULT_DOC_RECOVER = ManagedSkillStorage.recover


_ACTIVE_MANAGED_READS: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "hub_sync_active_managed_skill_reads", default=frozenset()
)


@contextmanager
def managed_skill_read(config_dir: Path) -> Iterator[None]:
    """A consistent owned-root discovery/body/reference read, with crash recovery.

    Only callers' explicitly injected ACTIVE native root uses this writer/read
    discipline. No project/ecosystem/builtin directory is modified or recovered.
    A live preparation is skipped by its nonblocking kernel lease; swaps happen
    under this same short root lock, not under slow staging/model work.
    """
    cfg_key = os.fspath(config_dir.resolve()) if config_dir.exists() else os.fspath(config_dir)
    active = _ACTIVE_MANAGED_READS.get()
    if cfg_key in active:
        # Re-entrant inside an outer ``managed_skill_read`` (e.g. a single
        # ``discover_skills`` + ``roots_fingerprint`` pass): lock and recovery
        # already ran once for this scope.
        yield
        return
    storage = ManagedSkillStorage(config_dir)
    # A bundle install shares this journal and this managed root. Recovery must
    # therefore settle BOTH adapters before a reader sees the root: a crashed
    # bundle swap is just as invisible/half-new to discovery as a text one.
    from local_operator.hub_sync.skill_bundle_storage import (
        _DEFAULT_BUNDLE_RECOVER,
        ManagedBundleStorage,
    )

    bundles = ManagedBundleStorage(config_dir)
    if not storage.root.exists() and not (config_dir / "hub" / "transactions").exists():
        # Discovery of a never-created root is read-only. A first installation
        # swaps its complete staged directory into an absent alias atomically;
        # there is no old directory's two-rename gap to guard here. Existing
        # journals still require recovery even if a crashed swap hid the root.
        yield
        return
    with config_write_lock(config_dir):
        doc_default = (
            type(storage).recover is _DEFAULT_DOC_RECOVER and "recover" not in storage.__dict__
        )
        bundle_default = (
            type(bundles).recover is _DEFAULT_BUNDLE_RECOVER and "recover" not in bundles.__dict__
        )
        if doc_default and bundle_default:
            # Share one ``pending(kind="skill")`` scan across both adapters.
            pending_skills = storage.journal.pending(kind="skill")
            has_doc = any(
                tx.payload.get("adapter") in ("managed-skill", "managed-skill-adopt")
                for tx in pending_skills
            )
            has_bundle = any(tx.payload.get("adapter") == bundles.ADAPTER for tx in pending_skills)
            if has_doc:
                storage.recover()
            if has_bundle:
                bundles.recover()
            else:
                bundles._cleanup_stages()
        else:
            storage.recover()
            bundles.recover()
        token = _ACTIVE_MANAGED_READS.set(active | {cfg_key})
        try:
            yield
        finally:
            _ACTIVE_MANAGED_READS.reset(token)
