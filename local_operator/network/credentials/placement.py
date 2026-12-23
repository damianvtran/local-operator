"""The placement document: who owns each credential, and who may borrow it.

``<config>/network/credentials/<network_id>/placement.json``, 0600, written only
by the device that OWNS an entry. This file is the whole authorisation model for
the broker: a device not in an entry's ``holders`` is refused, and absence of an
entry is a refusal too. It carries no credential material at all — not a token,
not a refresh token, not a prefix, not a hash of either (design §2.1, A5).

WHY THE DOCUMENT IS SAFE TO SYNC, and why those rules are enforced here rather
than trusted:

* **Single-writer rows.** Only ``entry.owner_device`` may write that entry.
  :meth:`PlacementDocument.merge` refuses a peer's version of an entry it does not
  own, so a synced document can never take ownership of a credential away from the
  device holding it. Ownership MOVES only through an explicit local act on the new
  owner, which is the same rule stated as code.
* **Per-entry ``doc_rev``, not per-document.** Two devices declaring different
  providers must not have one's whole file win, and a tie inside one key needs a
  total order: the higher ``doc_rev`` wins that key, and an equal revision loses to
  the local copy (so a replayed frame is a no-op rather than a rewrite).
* **No material, checked on every write.** :func:`_assert_no_material` walks the
  serialised payload and refuses a forbidden field name, so "the placement document
  never carries a token" is a property of the writer rather than a promise in a
  docstring. It does NOT reuse ``audit.FORBIDDEN_DETAIL_KEYS`` verbatim, and the
  reason is worth stating: in the audit's namespace ``key`` means KEY MATERIAL,
  while here ``key`` is the credential's NAME (``openai``) — the first field of
  every entry. A shared list would have refused every legitimate document, which is
  how a safety check gets deleted instead of fixed.

WHERE THE FILES LIVE, and why not beside the network record. ``store`` keeps
``<config>/network/networks/<id>.json`` and its ``.secrets.json``, and
``store.purge_network_artifacts`` deletes those two by name. A third file in that
directory would be left behind by every ``lop network disconnect`` — a stale
placement document is not material, but it IS authority, and a device that left a
network should not keep a copy of who may borrow what. Keeping them under
``credentials/<network_id>/`` with the rest of this slice's state means the purge
question is this module's to answer, and :func:`forget_network` answers it.
"""

from __future__ import annotations

import json
import os
import stat
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Iterator, NoReturn, Sequence

from local_operator.atomic_files import stat_is_link
from local_operator.network.credentials.types import (
    CredentialPlacementEntry,
    Holder,
    credential_key_for_mcp,
    credential_key_for_provider,
    credential_key_for_secret,
    is_device_bound_provider,
    peer_int,
)

#: The document's integer schema, matching the transport's whole-file convention
#: (``mesh-transport-identity.md`` §4.2/§4.3): a whole file carries an integer
#: ``schema``, a standalone log record a namespaced string one.
PLACEMENT_SCHEMA = 1

PLACEMENT_FILENAME = "placement.json"
STATE_FILENAME = "placement.state.json"

DIR_MODE = 0o700
FILE_MODE = 0o600

#: Field names that must never appear in a placement document, anywhere.
#:
#: NOT ``audit.FORBIDDEN_DETAIL_KEYS`` — see the module docstring: that list
#: forbids ``key`` because in an audit record ``key`` is key material, while here
#: it is the credential's name. A list shared between two namespaces that disagree
#: about one of its entries is a list that gets relaxed the first time it fires
#: wrongly, so these are the fields that would be material in THIS document.
_FORBIDDEN_PLACEMENT_KEYS: frozenset[str] = frozenset(
    {
        "access",
        "access_token",
        "refresh_token",
        "token",
        "id_token",
        "secret",
        "client_secret",
        "private_key",
        "password",
        "data",
        "creds",
        "credentials_data",
    }
)


#: One lock per document, and it is the STORE'S lock rather than a second registry
#: here. The relay thread merges a peer's document while the CLI (same process)
#: declares or revokes, and a read-modify-write across those two threads loses one
#: of the two updates; two registries for one file would serialise nothing, so
#: :func:`_write_lock` — an RLock, keyed by path — is reused for the whole
#: read-modify-write rather than only for the write. See :func:`mutate`.
#:
#: THE THREAD LOCK IS NOT ENOUGH, and the gap was reproduced (review round 1, F2):
#: ``lop network credential revoke`` runs in the CLI PROCESS while the relay that
#: serves the broker is another process, so an in-process lock serialises nothing
#: between them. A relay that loaded the document, then saved it after a CLI revoke
#: landed, wrote the revoked holder straight back. :func:`_document_lock` therefore
#: also takes an ``flock`` on a lock file beside the document, for the whole
#: read-modify-write.
@contextmanager
def _document_lock(target: Path, *, root: Path) -> Iterator[None]:
    from local_operator.network import store

    with store._write_lock(target):
        with _cross_process_lock(target.parent / PLACEMENT_LOCK_FILENAME, root=root):
            yield


#: The lock file beside each document. Dotted, never unlinked while it may be
#: contended (unlinking would split two waiters across two inodes, the hazard
#: ``wakes/lock.py`` documents), and removed only with its directory by
#: :func:`forget_network`.
PLACEMENT_LOCK_FILENAME = ".placement.lock"

#: How long a placement writer waits for another PROCESS's writer before refusing.
#: The hold is one small JSON read and write, so seconds of contention mean a writer
#: is wedged; refusing (nothing written) is safe, and waiting forever is not.
PLACEMENT_LOCK_WAIT_S = 10.0


@contextmanager
def _cross_process_lock(path: Path, *, root: Path) -> Iterator[None]:
    """An exclusive ``flock`` on ``path``, bounded, that REFUSES rather than degrades.

    The non-blocking primitive is ``wakes.lock``'s (``session_factory`` shares it the
    same way), so the platform branches live in one place. Retried to a deadline
    rather than a blocking ``flock``: a thread parked inside ``flock()`` on macOS
    blocks a sibling's ``close()`` of the same descriptor. Running UNLOCKED on a
    timeout would be the lost-revoke this lock exists to close, so a timeout raises.
    """
    from local_operator.network.types import MeshRefusal
    from local_operator.wakes.lock import _try_lock, _unlock

    _ensure_private_dir(path.parent, root=root)
    fd = _open_lock(path)
    try:
        deadline = time.monotonic() + PLACEMENT_LOCK_WAIT_S
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                raise MeshRefusal(
                    "busy",
                    "another writer is changing who may borrow a credential on this device; "
                    "nothing was changed, try again in a moment",
                )
            time.sleep(0.02)
        try:
            yield
        finally:
            try:
                _unlock(fd)
            except OSError:
                pass
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def credentials_root(root: Path | None = None) -> Path:
    """``<config>/network/credentials``. DOES NOT CREATE IT — see :func:`credentials_dir_for`.

    A read that mkdirs is a read with a side effect, and this one would be paid on
    every session construction (``build_auth_store`` asks whether any placement
    exists). ``paths.config_dir`` may be read-only in a container, and creating
    ``<config>/network`` on a device that has never joined a network is a visible
    footprint for a feature it is not using.
    """
    return _config_root(root) / "network" / "credentials"


def credentials_dir_for(network_id: str, root: Path | None = None) -> Path:
    """The per-network directory, created 0700. The WRITE path only."""
    from local_operator.network import store

    store.safe_component(network_id)
    root = _config_root(root)
    path = root / "network" / "credentials" / network_id
    _ensure_private_dir(path, root=root)
    return path


def _config_root(root: Path | None) -> Path:
    # Configuration is an OS path, not a network ID. Resolve trusted aliases and
    # relative overrides at this public call's cwd; do not cache ambient defaults.
    if root is None:
        from local_operator.paths import config_dir

        root = config_dir()
    return Path(root).resolve()


def _path_refusal() -> NoReturn:
    from local_operator.network.types import MeshRefusal

    raise MeshRefusal(
        "credential_path_invalid",
        "The credential metadata path changed or is not a safe directory/file; "
        "preparation refused this path.",
    )


def _checked_info(info: os.stat_result, *, directory: bool, private: bool = True) -> None:
    # Windows junctions may be directories without S_ISLNK. chmod there requests
    # legacy writable/private modes; it does NOT establish owner-only ACLs.
    if (
        stat_is_link(info)
        or getattr(info, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        or not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
        or (not directory and info.st_nlink > 1)
    ):
        _path_refusal()
    if private and os.name != "nt" and hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        _path_refusal()


def _same_node(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino, stat.S_IFMT(left.st_mode)) == (
        right.st_dev,
        right.st_ino,
        stat.S_IFMT(right.st_mode),
    )


def _private_mode(path: Path, before: os.stat_result, *, directory: bool) -> None:
    """Prep-only permission change on an observed private descendant, not a sandbox.

    Descriptor validation/fchmod is preferred on POSIX. Missing optional flags
    retain checked pathname compatibility (including Windows), with a check/use
    race. Neither branch confines later path-based payload publication or defeats
    malicious same-UID namespace replacement. No preexisting chosen root is passed.
    """
    _checked_info(before, directory=directory)
    fd = None
    use_fd = (
        os.name != "nt"
        and hasattr(os, "fchmod")
        and bool(getattr(os, "O_NOFOLLOW", 0))
        and (not directory or bool(getattr(os, "O_DIRECTORY", 0)))
    )
    mode = DIR_MODE if directory else FILE_MODE
    try:
        if use_fd:
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
            if directory:
                flags |= os.O_DIRECTORY
            fd = os.open(path, flags)
            actual = os.fstat(fd)
            _checked_info(actual, directory=directory)
            if not _same_node(before, actual) or not _same_node(actual, path.lstat()):
                _path_refusal()
            os.fchmod(fd, mode)
        else:
            if not _same_node(before, path.lstat()):
                _path_refusal()
            # Deliberately no ancestor walk; the fallback is not FD confinement.
            os.chmod(path, mode)
        after = path.lstat()
        _checked_info(after, directory=directory)
        if not _same_node(before, after):
            _path_refusal()
    finally:
        if fd is not None:
            os.close(fd)


def _ensure_private_dir(path: Path, *, root: Path) -> Path:
    """Prepare ONLY private descendants beneath one already selected config root.

    Existing root/ancestor modes are configuration, never credentials metadata.
    Even HOME or '/' is a valid chosen root. Missing leaf roots may be created
    under an existing parent, but custom ancestors require profile initialization.
    Readers use pure constructors instead; they never reach this writer helper.
    """
    from local_operator.network.types import MeshRefusal

    path, root = Path(path), Path(root)
    if not root.is_absolute() or ".." in path.parts:
        _path_refusal()
    try:
        relative = path.relative_to(root)
    except ValueError:
        _path_refusal()
    try:
        root_info = root.lstat()
    except FileNotFoundError:
        try:
            parent_info = root.parent.lstat()
        except FileNotFoundError:
            raise MeshRefusal(
                "profile_parent_missing",
                "Initialize the selected profile's parent directory "
                "before writing credential metadata.",
            ) from None
        _checked_info(parent_info, directory=True, private=False)
        created = False
        try:
            root.mkdir(mode=DIR_MODE)
            created = True
        except FileExistsError:
            pass
        root_info = root.lstat()
        _checked_info(root_info, directory=True, private=False)
        if created:
            _private_mode(root, root_info, directory=True)
    _checked_info(root_info, directory=True, private=False)
    current = root
    for component in relative.parts:
        current = current / component
        try:
            current.mkdir(mode=DIR_MODE)
        except FileExistsError:
            pass
        info = current.lstat()
        _private_mode(current, info, directory=True)
    # Check the chosen root identity, not its permissions. This is observation,
    # not a promise against hostile renames between checks or later publication.
    if not _same_node(root_info, root.lstat()):
        _path_refusal()
    return path


def _open_lock(path: Path) -> int:
    """Open the stable lock leaf without unlinking it or silently following links."""
    from local_operator.procstate import O_BINARY

    try:
        before = path.lstat()
    except FileNotFoundError:
        before = None
    if before is not None:
        _checked_info(before, directory=False)
    flags = os.O_CREAT | os.O_RDWR | O_BINARY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, FILE_MODE)
    try:
        actual = os.fstat(fd)
        _checked_info(actual, directory=False)
        named = path.lstat()
        _checked_info(named, directory=False)
        if not _same_node(actual, named) or (before is not None and not _same_node(before, actual)):
            _path_refusal()
        if os.name != "nt" and hasattr(os, "fchmod"):
            os.fchmod(fd, FILE_MODE)
        else:
            # Checked-path fallback: Windows chmod is not an ACL guarantee.
            os.chmod(path, FILE_MODE)
        if not _same_node(actual, path.lstat()):
            _path_refusal()
        return fd
    except BaseException:
        os.close(fd)
        raise


def network_credentials_dir(network_id: str, root: Path | None = None) -> Path:
    return credentials_dir_for(network_id, root)


def placement_path(network_id: str, root: Path | None = None) -> Path:
    """The document's path. NEVER CREATES anything."""
    return credentials_root(root) / network_id / PLACEMENT_FILENAME


def placement_state_path(network_id: str, root: Path | None = None) -> Path:
    """The observation document's path. NEVER CREATES anything."""
    return credentials_root(root) / network_id / STATE_FILENAME


def has_any_placement(root: Path | None = None) -> bool:
    """Whether this device holds any placement document at all.

    THE CHEAP PREDICATE, and the one ``build_auth_store`` needs: it runs on every
    session construction, and a synthetic home has no ``credentials`` directory. A
    device with no document cannot borrow anything, so it gets the plain store and
    runs byte-identical code (design §5.1).

    IT MUST NOT CREATE THE DIRECTORY, and that is why it globs a bare path rather
    than calling :func:`credentials_root`'s mkdir'ing sibling: this predicate gates
    the identity read that follows it, and both must be side-effect free for a
    device that has never joined a network. ``Path.glob`` on a missing directory
    yields nothing rather than raising.
    """
    try:
        return any((credentials_root(root)).glob(f"*/{PLACEMENT_FILENAME}"))
    except OSError:
        return False


def forget_network(network_id: str, root: Path | None = None) -> int:
    """Delete this network's placement and state documents. Returns files removed.

    Called by ``lop network disconnect``/``rm`` (this slice's ``credential``
    verbs) so a device that left a network does not keep a copy of WHO MAY BORROW
    WHAT from it. Nothing here is material, but the holder list is authority, and
    an authority kept past the membership that justified it is the kind of leftover
    an uninstall is supposed to prevent.
    """
    import shutil

    directory = credentials_root(root) / network_id
    if not directory.is_dir():
        return 0
    removed = 0
    for name in (PLACEMENT_FILENAME, STATE_FILENAME):
        if (directory / name).exists():
            removed += 1
    shutil.rmtree(directory, ignore_errors=True)
    return removed


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _assert_no_material(payload: Any, *, where: str = "placement") -> None:
    """Refuse a payload carrying a field that could be credential material.

    Raises ``ValueError`` rather than dropping the field: a writer that tried to
    put a token in the placement document has misunderstood the model, and a
    silent drop would leave it believing the value had been recorded.
    """
    if isinstance(payload, dict):
        for name, value in payload.items():
            if str(name) in _FORBIDDEN_PLACEMENT_KEYS:
                raise ValueError(
                    f"{where} document would carry the field {name!r}, which can hold "
                    "credential material; the placement document carries WHO owns a "
                    "credential, never the credential (design §2.1)"
                )
            _assert_no_material(value, where=where)
    elif isinstance(payload, list):
        for item in payload:
            _assert_no_material(item, where=where)


def refuse_device_bound(key: str, provider: str) -> None:
    """Refuse to place a provider whose grants are device-bound.

    Called on DECLARE and on GRANT, both, because either one alone leaves a way in:
    a document written before this rule existed would otherwise still be honoured.
    Both key and provider are resolved through the one alias-aware predicate.
    """
    from local_operator.network.types import MeshRefusal

    if is_device_bound_provider(key) or is_device_bound_provider(provider):
        from local_operator.network.credentials.types import device_bound_refusal

        raise MeshRefusal("device_bound", device_bound_refusal(provider))


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


class PlacementDocument:
    """This device's view of who owns which credential.

    Loaded from disk, mutated locally or merged from a peer, saved back. Every
    mutation that writes goes through :meth:`save`, which is the only writer and
    therefore the only place ``_assert_no_material`` has to be armed.
    """

    def __init__(
        self,
        network_id: str,
        entries: dict[str, CredentialPlacementEntry] | None = None,
        *,
        root: Path | None = None,
        epoch: int = 0,
        written_by: str = "",
    ) -> None:
        self.network_id = network_id
        self.entries: dict[str, CredentialPlacementEntry] = dict(entries or {})
        self.root = _config_root(root)
        self.epoch = epoch
        self.written_by = written_by

    # -- reads --------------------------------------------------------------

    @property
    def path(self) -> Path:
        return placement_path(self.network_id, self.root)

    def entry(self, key: str) -> CredentialPlacementEntry | None:
        return self.entries.get(key)

    def owner_of(self, key: str) -> str:
        entry = self.entries.get(key)
        return entry.owner_device if entry is not None else ""

    def is_holder(self, key: str, device: str) -> bool:
        entry = self.entries.get(key)
        return entry is not None and entry.is_holder(device)

    def keys_owned_by(self, device: str) -> list[str]:
        """``device``'s keys, without any that name a forge worker's secret (:meth:`published`)."""
        rows = self.published().entries
        return [key for key, row in sorted(rows.items()) if row.owner_device == device]

    def published(self) -> PlacementDocument:
        """This document as another device may see it.

        :meth:`grant` refuses a row for a forge worker's secret, but a row written before
        the worker was configured can still be here, and its key is the secret's name.
        """
        from local_operator.network.credentials.forge.workers import (
            is_worker_secret_key,
        )

        return PlacementDocument(
            self.network_id,
            {k: row for k, row in self.entries.items() if not is_worker_secret_key(k, self.root)},
            root=self.root,
            epoch=self.epoch,
            written_by=self.written_by,
        )

    def borrowable_keys(self, device: str) -> list[str]:
        """Keys ``device`` is a holder for and does NOT own.

        A holder for a key it owns is not borrowing — the local cascade already
        answers, and treating that as a borrow would put an owner's own request on
        the wire.
        """
        return [
            key
            for key, row in sorted(self.entries.items())
            if row.owner_device != device and row.is_holder(device)
        ]

    def has_remote_owner_for(self, device: str) -> bool:
        """Whether any key is owned elsewhere and held here. The wrap predicate."""
        return bool(self.borrowable_keys(device))

    # -- writes -------------------------------------------------------------

    def declare(
        self,
        key: str,
        *,
        owner_device: str,
        owner_device_name: str = "",
        provider: str = "",
        kind: str = "oauth-rotating",
        identity_label: str = "",
        by: str = "",
    ) -> CredentialPlacementEntry:
        """Declare (or re-declare) ownership of ``key`` on ``owner_device``.

        ``by`` is the device making the call, and it MUST be ``owner_device``: a
        device may only ever declare what IT holds. That is the single-writer rule
        at the only place it can be broken locally, and it is checked here rather
        than trusted to the caller.
        """
        from local_operator.network.types import MeshRefusal

        actor = by or owner_device
        if actor != owner_device:
            raise MeshRefusal(
                "not_owner",
                f"this device cannot declare ownership of {key!r} on behalf of "
                f"{owner_device}: a credential is declared by the device that holds it",
            )
        self._refuse_worker_secret(key)
        resolved_provider = provider or (key if not key.startswith("mcp:") else "")
        refuse_device_bound(key, resolved_provider)
        existing = self.entries.get(key)
        entry = CredentialPlacementEntry(
            key=key,
            provider=resolved_provider,
            kind=kind,
            owner_device=owner_device,
            owner_device_name=owner_device_name,
            identity_label=identity_label,
            holders=list(existing.holders) if existing is not None else [],
            declared_at=time.time(),
            doc_rev=(existing.doc_rev + 1) if existing is not None else 1,
        )
        if entry.holder(owner_device) is None:
            # The owner is ALWAYS its own holder at device scope: a device that
            # could not borrow what it holds would take the broker rung for its own
            # requests, and the grant narrows nothing but adds a hop.
            entry.holders.append(
                Holder(
                    device=owner_device,
                    scope="device",
                    granted_at=entry.declared_at,
                    granted_by=owner_device,
                )
            )
        self.entries[key] = entry
        return entry

    def _refuse_worker_secret(self, key: str) -> None:
        """No row may ever exist for a secret a forge worker uses.

        Refused in the document, under every verb that writes one, because the document
        itself is sent to other devices and a row would carry the secret's name.
        """
        from local_operator.network.credentials.forge.workers import (
            is_worker_secret_key,
        )
        from local_operator.network.types import MeshRefusal

        if is_worker_secret_key(key, self.root):
            raise MeshRefusal(
                "local_only",
                "that secret belongs to a forge worker (or the worker settings cannot be "
                "read), so it never leaves this device. Share the worker instead: "
                "'lop network credential share forge:<worker> --with <device>'.",
            )

    def grant(
        self,
        key: str,
        device: str,
        *,
        scope: str = "session",
        by: str = "",
        provenance: str = "",
    ) -> CredentialPlacementEntry:
        """Add ``device`` to ``key``'s holders. OWNER-DEVICE-ONLY.

        ``provenance`` (default: the owner, i.e. an explicit share) marks a holder the
        owner DERIVED from a signed approval (``consent:<approval ref>``, written only
        by ``reconcile``). It lives in the existing ``Holder.granted_by`` field, so
        there is no schema change, and it is authority only on the OWNER, read from
        the owner's own file: a recipient's copy of the string is informational. A
        re-grant of an existing holder resets it to the owner — an explicit share
        supersedes a derived grant.
        """
        from local_operator.network.credentials import github
        from local_operator.network.credentials.types import is_forge_key
        from local_operator.network.types import MeshRefusal

        self._refuse_worker_secret(key)
        entry = self.entries.get(key)
        if entry is None:
            raise MeshRefusal(
                "no_local_credential",
                f"this device has no placement for {key!r}, so there is nothing to share; "
                f"sign in here first ('lop login {key}') and share it again",
            )
        if by and by != entry.owner_device:
            raise MeshRefusal(
                "not_owner",
                f"only the device that owns {key!r} may change who may borrow it",
            )
        refuse_device_bound(key, entry.provider)
        if scope not in ("session", "device"):
            raise MeshRefusal("bad_request", f"scope must be 'session' or 'device', not {scope!r}")
        # GITHUB IS DEVICE-SCOPED BY CONSTRUCTION (design F3, github adapter): the
        # borrower side has no rail-authenticated session identity — a same-uid
        # process can claim any session id — so a session-scoped row would enforce
        # nothing while reading as a bound. The refusal lives HERE, in the
        # document, so an older CLI or a hand-written file cannot write the claim
        # either; the owner refuses to serve such a row as well (fail-closed).
        if github.is_github_key(key) and scope == "session":
            raise MeshRefusal(
                github.CODE_DEVICE_SCOPE,
                "a GitHub credential is lent to the DEVICE, not to a session: the "
                "loan is authorised by the device (any process on the borrower may use "
                "it while the share stands), and a session-scoped row would claim a "
                "bound that does not exist. Share it again with --scope device.",
            )
        if is_forge_key(key) and scope == "session":
            # The same rule for the same reason: the owner knows which device asks, and
            # nothing it can check says which session there does.
            raise MeshRefusal(
                github.CODE_DEVICE_SCOPE,
                "a forge worker is switched on for a whole device, not for one session. "
                "Share it again with --scope device.",
            )
        existing = entry.holder(device)
        if existing is None:
            entry.holders.append(
                Holder(
                    device=device,
                    scope=scope,
                    granted_at=time.time(),
                    granted_by=provenance or entry.owner_device,
                )
            )
        else:
            # A re-grant WIDENS (session → device) or is a no-op. It never narrows:
            # narrowing is `revoke`, and making a re-share silently reduce an
            # existing device-scope grant would break a working peer for a typo.
            if scope == "device":
                existing.scope = "device"
            existing.granted_at = time.time()
            existing.granted_by = entry.owner_device
        entry.doc_rev += 1
        return entry

    def revoke(self, key: str, device: str, *, by: str = "") -> CredentialPlacementEntry:
        """Remove ``device`` from ``key``'s holders. OWNER-DEVICE-ONLY.

        The owner may not revoke itself: its own device-scope holder row is what
        keeps the entry coherent, and a document whose owner is not a holder is one
        no reader can interpret.
        """
        from local_operator.network.types import MeshRefusal

        entry = self.entries.get(key)
        if entry is None:
            raise MeshRefusal("not_a_holder", f"this device has no placement for {key!r}")
        if by and by != entry.owner_device:
            raise MeshRefusal(
                "not_owner", f"only the device that owns {key!r} may change who may borrow it"
            )
        if device == entry.owner_device:
            raise MeshRefusal(
                "not_owner",
                f"{device} owns {key!r} and cannot revoke its own access to it; stop "
                "sharing it by revoking the OTHER devices, or sign out here",
            )
        before = len(entry.holders)
        entry.holders = [row for row in entry.holders if row.device != device]
        if len(entry.holders) == before:
            raise MeshRefusal(
                "not_a_holder",
                f"{device} was not borrowing {entry.provider or key!r} from this device",
            )
        entry.doc_rev += 1
        return entry

    def _is_own_worker(self, key: str) -> bool:
        from local_operator.network.credentials.forge.errors import ForgeConfigError
        from local_operator.network.credentials.forge.workers import worker_for_key

        try:
            return worker_for_key(key, self.root) is not None
        except ForgeConfigError:
            return True

    def merge(
        self, incoming: dict[str, Any], *, from_device: str, self_device: str = ""
    ) -> list[str]:
        """Merge a peer's document. Returns the keys that changed.

        ``from_device`` MUST be the device the TRANSPORT authenticated, never a field
        of the frame the document arrived in: a frame field is the sender's claim, and
        taking it as fact let a stranger claim to be this device and rewrite its own
        holder list (review round 1, F1). ``self_device`` is this device's id, and a
        document that claims to come from it is refused outright.

        THE OWNER-WRITE RULE IS ENFORCED HERE, and this is the only place a
        document that did not originate locally enters memory. Four refusals:

        * anything at all "from" this device — no peer is this device, so such a
          document is a forgery by construction;

        * an entry whose ``owner_device`` is not the SENDING device is dropped — a
          peer may only tell us about the credentials IT owns, so a relayed claim
          about a third device is not a membership statement, it is a rumour;
        * an entry for a key we own locally is dropped — we are the authority for
          our own rows, and accepting a peer's version would let a stale document
          overwrite who may borrow what this device holds;
        * a lower-or-equal ``doc_rev`` for a key we already have is dropped, so a
          replayed frame cannot revert a newer revoke.
        """
        changed: list[str] = []
        if not from_device or (self_device and from_device == self_device):
            return changed
        # THE ONE THIRD-PARTY RELAY THIS MERGE ACCEPTS (§3.4 Channel 1), and the only
        # place the owner-write rule below is narrowed. A revocation is an
        # operator-SIGNED statement: the signature is the authority, never the
        # sender, so any member may carry it and a node that cannot reach its owner
        # still learns within one hop. It can only ever REDUCE — the handler writes
        # a local stop, never a grant — and an unverifiable statement is dropped
        # silently, leaving the node's fence closed rather than open.
        relayed = incoming.get("refresh_deny")
        if isinstance(relayed, str) and relayed:
            from local_operator.network.credentials import refresh as refresh_mod

            try:
                refresh_mod.note_deny(
                    relayed,
                    network_id=self.network_id,
                    root=self.root,
                    recipient=self_device or "",
                )
            except Exception:  # noqa: BLE001 — a bad relay must not fail a merge
                pass
        for keyword in incoming.get("credentials") or []:
            if not isinstance(keyword, dict) or not keyword.get("key"):
                continue
            candidate = CredentialPlacementEntry.from_json(keyword)
            if candidate.owner_device != from_device:
                continue
            # Belt and braces for the rule above: a row naming THIS device as its
            # owner is only ever written here, by the local owner's own verb.
            if self_device and candidate.owner_device == self_device:
                continue
            local = self.entries.get(candidate.key)
            if local is not None and local.owner_device != candidate.owner_device:
                continue
            # A worker configured HERE is this device's before its first share writes a row.
            # Adopting a peer's claim to it would refuse that share as ``not_owner``.
            if self_device and self._is_own_worker(candidate.key):
                continue
            if local is not None and candidate.doc_rev <= local.doc_rev:
                continue
            self.entries[candidate.key] = candidate
            changed.append(candidate.key)
        if changed:
            self.epoch = max(self.epoch, peer_int(incoming.get("epoch")))
        return changed

    # -- persistence --------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        payload = {
            "schema": PLACEMENT_SCHEMA,
            "network_id": self.network_id,
            "epoch": self.epoch,
            "written_by": self.written_by,
            "written_at": time.time(),
            "credentials": [row.to_json() for _, row in sorted(self.entries.items())],
        }
        _assert_no_material(payload)
        return payload

    def save(self) -> Path:
        """Write the document. The ONE writer, and therefore the one authorisation point."""
        from local_operator.network import store

        payload = self.to_json()
        _ensure_private_dir(self.path.parent, root=self.root)
        with store._write_lock(self.path):
            return store._write_private_json(self.path, payload)

    @classmethod
    def load(
        cls,
        network_id: str,
        root: Path | None = None,
        *,
        self_device: str = "",
    ) -> PlacementDocument:
        """Read the document, or an empty one. Never raises for a missing file.

        A corrupt or unreadable document yields an EMPTY document, which refuses
        every borrow rather than allowing one. That is the safe direction: the
        failure mode of "I cannot read who may borrow what" must be "nobody may",
        and the caller's refusal sentence then names the owner as unknown rather
        than serving a credential on a guess.
        """
        root = _config_root(root)
        path = placement_path(network_id, root)
        document = cls(network_id, root=root, written_by=self_device)
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return document
        try:
            payload = json.loads(raw)
        except ValueError:
            return document
        if not isinstance(payload, dict):
            return document
        document.epoch = peer_int(payload.get("epoch"))
        document.written_by = str(payload.get("written_by") or self_device)
        for row in payload.get("credentials") or []:
            if not isinstance(row, dict) or not row.get("key"):
                continue
            entry = CredentialPlacementEntry.from_json(row)
            document.entries[entry.key] = entry
        return document

    @classmethod
    def resolve(
        cls,
        root: Path | None = None,
        *,
        self_device: str = "",
        network_id: str = "",
    ) -> PlacementDocument | None:
        """The document for ``network_id``, or for whichever network this device is in.

        ``None`` when this device has no document at all — the 0-peer case, and the
        one every caller must handle by taking the plain local path.

        IT ENUMERATES THE DOCUMENTS, NOT THE NETWORK RECORDS, and the difference is
        not stylistic: a device that has been SHARED a credential may hold a placement
        file without yet holding a network record for it (a share that arrived before
        the record was re-read, or a root where only the placement was restored).
        Gating on ``store.list_networks`` made that device answer "nothing is shared
        with me" — the exact state this slice exists to remove — so the files are the
        authority for the question the files answer.
        """
        root = _config_root(root)
        if not has_any_placement(root):
            return None
        if network_id:
            return cls.load(network_id, root, self_device=self_device)
        for path in sorted(credentials_root(root).glob(f"*/{PLACEMENT_FILENAME}")):
            candidate = cls.load(path.parent.name, root, self_device=self_device)
            if candidate.entries:
                return candidate
        return None


def placement_for_store(
    root: Path | None = None,
    *,
    self_device: str = "",
) -> tuple[str, PlacementDocument] | None:
    """``(network_id, document)`` when this device may borrow something, else ``None``.

    THE ONE PREDICATE THAT DECIDES WHETHER A BORROWER-SIDE WRAPPER EXISTS, and it
    is deliberately narrower than "a document exists": it also requires a key this
    device is a holder for and does not own. A device that owns everything it knows
    about — or holds nothing — can never reach the broker rung, so wrapping its
    store would add a delegation layer that can only ever delegate to itself.

    Reads the identity WITHOUT minting one: ``identity.load`` returns ``None`` for a
    device that has no keypair, and a device with no keypair is not in a network.
    Using ``load_or_mint`` here would create a keypair on every machine that so much
    as constructed a session.
    """
    from local_operator.network.identity import load as load_identity

    root = _config_root(root)
    if not has_any_placement(root):
        return None
    identity = load_identity(root)
    if identity is None:
        return None
    device = self_device or identity.device_id
    document = PlacementDocument.resolve(root, self_device=device)
    if document is None or not document.has_remote_owner_for(device):
        return None
    return document.network_id, document


def placement_entries_for(
    *,
    provider: str = "",
    mcp_url: str = "",
    secret: str = "",
    root: Path | None = None,
    network_id: str = "",
) -> tuple[str, CredentialPlacementEntry] | None:
    """The placement entry for a provider, an MCP server URL or a store secret.

    ``network_id`` narrows the search to ONE network. Without it the first
    network carrying the key wins, which is wrong for a question about a
    specific peer when this device belongs to several networks (readiness's
    ``model_switch`` row, review round 1 MINOR-3).

    The MCP path's lookup: ``mcp/manager.py`` knows a server URL and nothing else,
    so the key is built here rather than at the call site — one spelling of
    ``mcp:<url>`` for the whole slice. ``secret`` is the class-2 sibling, used by
    readiness to decide whether a peer's missing reference has a share behind it
    (copy remedy) or no source anywhere (set-it-here remedy).
    """
    if secret:
        key = credential_key_for_secret(secret)
    elif mcp_url:
        key = credential_key_for_mcp(mcp_url)
    else:
        key = credential_key_for_provider(provider)
    from local_operator.network import store

    for record in store.list_networks(root):
        if network_id and record.network_id != network_id:
            continue
        document = PlacementDocument.load(record.network_id, root)
        entry = document.entry(key)
        if entry is not None:
            return record.network_id, entry
    return None


@contextmanager
def mutate(
    network_id: str, root: Path | None = None, *, self_device: str = ""
) -> Iterator[PlacementDocument]:
    """Read-modify-write the document under its lock.

    The ``store.mutate`` shape, for the same stated reason (``store``'s module
    docstring): a caller that loads, edits and saves without holding the target's
    lock writes back a document that predates another writer's save, which silently
    REVERTS a share or a revoke. The CLI and the relay are the two writers here.
    """
    root = _config_root(root)
    path = placement_path(network_id, root)
    with _document_lock(path, root=root):
        document = PlacementDocument.load(network_id, root, self_device=self_device)
        yield document
        document.save()


def owner_rows_digest(document: PlacementDocument | None, owner_device: str) -> str:
    """The digest of the rows ONE device owns — the set a peer's merge would act on.

    THE VALIDATOR OF THE CONDITIONAL PULL (``wire.CREDENTIAL_PLACEMENT_DIGEST_V1``),
    and its contract is the whole safety argument: EQUAL DIGESTS MUST IMPLY THAT
    :func:`merge_from_peer` WOULD CHANGE NOTHING. That is why it hashes exactly the
    rows ``merge`` can adopt — those whose ``owner_device`` is ``owner_device``, since a
    peer may only ever tell us about the rows IT owns — and nothing else:

    * THE DOCUMENT'S ``epoch`` IS EXCLUDED. ``merge`` only lifts it on a pass that
      changed a row, so an epoch-only difference changes nothing; hashing it would
      stop two files that are legitimately in step from ever answering ``unchanged``.
    * THE ROWS' OWN FIELDS ARE INCLUDED WHOLESALE, ``doc_rev`` and ``declared_at``
      among them, through the same :meth:`CredentialPlacementEntry.to_json` both ends
      serialise with. Re-serialising on the reader's side is what keeps the two
      digests over ONE shape: a field a build defaults differently would otherwise
      make an unchanged pair disagree for ever (harmless, but the saving would never
      arrive).

    BOTH SIDES CALL THIS. The owner passes its own device id over its own document; a
    peer passes the id of the device it pulled over its own copy. A digest that does
    not match is always safe — it costs exactly the full document the pull sends today.

    AND ON ONE PAIR IT CAN BE THE PERMANENT ANSWER (review round 1, M3). ``merge`` only
    ever ADOPTS: it has no deletion branch, so a row the owner stops publishing — an
    owner sign-out, ``revoke_device_everywhere`` deleting a row it owned — stays in the
    asker's file, and the asker's digest then includes a row the owner no longer hashes.
    That pair never answers ``unchanged`` again: every later pull is a full document,
    each merge is a no-op, and nothing clears it. Safe (no stale authority, because the
    owner authorises every grant against its own row and its own document) and not a
    regression against the pre-digest behaviour, which sent that full document anyway —
    but it is a durability caveat, not an occasional mismatch. The sweep that would
    prune a dropped row is deliberately NOT here; the loss is bytes, never access.

    NO SECRET IS HASHED. This is the same metadata the unanswered pull puts on the
    wire in full (``_assert_no_material`` guards the document itself), so an answer of
    ``unchanged`` discloses strictly less than the document it replaces.

    ``document`` may be ``None`` — a device with no placement file at all holds nothing
    from anyone, and that is the COMMONEST idle state (nothing has been shared yet). It
    must hash to the empty set rather than being skipped, or the biggest saving on a
    fresh mesh would never be taken.
    """
    from local_operator.network import wire

    rows = [
        entry.to_json()
        for _, entry in sorted((document.entries if document is not None else {}).items())
        if entry.owner_device == owner_device
    ]
    return wire.hex64(wire.sha256(wire.canonical_json(rows)))


def merge_from_peer(
    network_id: str,
    incoming: dict[str, Any],
    *,
    from_device: str,
    self_device: str,
    root: Path | None = None,
) -> list[str]:
    """Merge a peer's document INTO THE FILE, under the lock. Returns changed keys.

    THE ONLY WAY A PEER'S DOCUMENT REACHES DISK, and it replaced two writers that
    each saved an in-memory copy loaded at relay start (the broker's and the relay
    client's). Saving such a copy wrote back whatever it held, so a CLI revoke made
    after the relay started was reverted by the next merge (review round 1, F2).
    Loading INSIDE the lock means the document merged into is the one on disk now,
    and nothing is written when nothing changed.

    A MERGE ALSO INVALIDATES THE OBSERVATIONS IT CONTRADICTS — see
    :func:`_clear_refusals_the_merge_contradicts`, which is the half of a re-share
    that used to be shadowed by the refusal cache's TTL.
    """
    root = _config_root(root)
    path = placement_path(network_id, root)
    with _document_lock(path, root=root):
        document = PlacementDocument.load(network_id, root, self_device=self_device)
        changed = document.merge(incoming, from_device=from_device, self_device=self_device)
        if changed:
            document.save()
    if changed:
        _clear_refusals_the_merge_contradicts(
            network_id, changed, self_device=self_device, root=root
        )
    return changed


def revoke_device_everywhere(
    network_id: str,
    device: str,
    *,
    root: Path | None = None,
    by: str = "",
    only_owner: str = "",
) -> list[str]:
    """Remove ``device`` from EVERY placement row it appears in. Returns the keys.

    THE MEMBER-REMOVAL PRUNE (design §4). ``remove_member`` already tombstones the
    row and rotates the epoch, which ends authority at the next handshake — but
    the placement document is a separate file and would otherwise keep naming the
    removed device as a holder, so every status surface would keep offering a copy
    that a removed device can no longer take. The prune is best-effort: a failure
    here must never block the removal (the caller reports it), which is why the
    write happens under the SAME lock discipline as every other placement write
    rather than in a bespoke path.

    AN ENTRY OWNED BY ``device`` IS DELETED ENTIRELY, not just stripped: its
    owner is gone from the network, so leaving the row would keep a share alive
    that nobody can serve. Everything else is a holder-list edit, and an entry that
    did not name the device is left byte-identical (no ``doc_rev`` bump, so no
    merge churn).

    ``by`` rides the audit row the caller writes; it is not used in the edit.

    ``only_owner`` LIMITS THE HOLDER EDITS TO ROWS THAT DEVICE OWNS (#2991 review
    round 1, R1). A row owned by a third device is that owner's to revise: a local
    strip bumps ``doc_rev`` on a copy the owner never saw, so the owner's next real
    revision arrives at an equal ``doc_rev`` and ``merge`` drops it as a replay,
    and the one after that brings the removed holder straight back. Rows owned by
    ``device`` itself are still deleted with the filter on: their owner is removed,
    so no authenticated revision of them can ever arrive to collide with.
    """
    root = _config_root(root)
    path = placement_path(network_id, root)
    if not device or not path.exists():
        return []
    changed: list[str] = []
    with _document_lock(path, root=root):
        document = PlacementDocument.load(network_id, root, self_device=by)
        for key, entry in sorted(document.entries.items()):
            if str(entry.owner_device) == device:
                del document.entries[key]
                changed.append(key)
                continue
            if only_owner and str(entry.owner_device) != only_owner:
                continue
            rows = [row for row in entry.holders if row.device != device]
            if len(rows) == len(entry.holders):
                continue
            entry.holders = rows
            entry.doc_rev += 1
            changed.append(key)
        if changed:
            document.save()
    return changed


def withdraw_rows_lent_by(
    network_id: str,
    owner_device: str,
    *,
    holder_device: str,
    root: Path | None = None,
) -> list[str]:
    """Delete every row ``owner_device`` owns that names ``holder_device``. Returns the keys.

    THE BORROWER'S HALF OF A CONNECTED REVOKE (#3922 QA round 1, Q2). ``credential
    revoke`` takes ``broker_credential`` off the borrower's member row on the owner
    when it holds nothing else, so the owner's authoriser refuses the borrower's
    placement pull before the document that carries the revoke can be served. The
    borrower therefore never merged the revoke: an idle node kept its holder row
    and served its held grant through the offline hold after the owner slept. That
    refusal is itself the owner's authenticated statement that this device may
    borrow nothing from it, so the caller (``MeshCredentialClient.pull_placement``)
    applies it here.

    WHY DELETE, NOT STRIP THE HOLDER. A local strip has to bump ``doc_rev`` on a
    copy the owner never saw, and the owner's next real revision of that row then
    arrives at an equal ``doc_rev`` and ``merge`` drops it as a replay (the hazard
    ``revoke_device_everywhere``'s ``only_owner`` documents). An absent row is
    admitted by the next merge at any ``doc_rev``, so a later re-share — or a
    ``broker_credential`` re-grant with no share change — converges on its own.

    It can only reduce access: rows of other owners, and rows of this owner that do
    not name ``holder_device``, are left byte-identical.
    """
    root = _config_root(root)
    path = placement_path(network_id, root)
    if not owner_device or not holder_device or owner_device == holder_device:
        return []
    if not path.exists():
        return []
    withdrawn: list[str] = []
    with _document_lock(path, root=root):
        document = PlacementDocument.load(network_id, root, self_device=holder_device)
        for key, entry in sorted(document.entries.items()):
            if str(entry.owner_device) == owner_device and entry.is_holder(holder_device):
                del document.entries[key]
                withdrawn.append(key)
        if withdrawn:
            document.save()
    return withdrawn


def grant_key_set(
    document: PlacementDocument,
    *,
    device: str,
    keys: Sequence[str],
    config: Path,
    self_device: str,
    owner_name: str = "",
    provenance: str = "",
) -> tuple[list[str], list[dict[str, str]]]:
    """Grant ``device`` a holder row for each of ``keys``, through :meth:`grant`.

    THE TRANSACTION'S BULK WRITE (``mesh-consent-provisioning.md`` §1.2 row 1):
    the same per-key discipline ``relay._grant_pair_shares`` walks at a pairing
    admission, called with the DEFAULT share set instead of a both-ends decision
    — a run-only approval has no offer/decision to intersect with, and the
    approval gesture itself is the authorisation (§1.1).

    * A key with no local credential is DROPPED with ``no_local_credential``:
      the document would refuse it anyway, and the drop names the reason.
    * The entry is ``declare``d only when absent — never re-declared, so a
      re-run does not rewrite ownership.
    * The grant scope is the share verb's per-kind default (``device`` for the
      GitHub App key, which the document refuses at session scope by name;
      ``session`` for everything else).
    * One key's refusal never costs the others: it is collected as a
      ``{"key", "reason"}`` row and the loop continues — the caller decides how
      loud a skipped key is.

    THE CALLER HOLDS THE LOCK: wrap this in :func:`mutate` so all keys land
    under one read-modify-write. Returns ``(granted, skipped)``.
    """
    from local_operator.network.credentials import consent
    from local_operator.network.credentials import offers as offers_mod
    from local_operator.network.credentials.types import is_device_scoped_key
    from local_operator.network.types import MeshRefusal

    granted: list[str] = []
    skipped: list[dict[str, str]] = []
    for key in keys:
        try:
            # This caller already holds placement's lock: read the atomically
            # published negative snapshot ONLY, never acquire consent in reverse
            # order. A concurrent newer deny still wins at the owner serve guard;
            # finite projection writes cannot erase that authority/tombstone.
            consent.check_borrow(document.network_id, self_device, device, key, {}, config)
            if not offers_mod.credential_here(key, config):
                skipped.append({"key": key, "reason": "no_local_credential"})
                continue
            kind, provider, label = offers_mod.shape_for_key(key, config)
            if document.entry(key) is None:
                document.declare(
                    key,
                    owner_device=self_device,
                    owner_device_name=owner_name,
                    provider=provider,
                    kind=kind,
                    identity_label=label,
                    by=self_device,
                )
            scope = "device" if is_device_scoped_key(key) else "session"
            document.grant(key, device, scope=scope, by=self_device, provenance=provenance)
            granted.append(key)
        except MeshRefusal as refusal:
            skipped.append({"key": key, "reason": refusal.code or "refused"})
    return granted, skipped


def _clear_refusals_the_merge_contradicts(
    network_id: str, changed: list[str], *, self_device: str, root: Path | None
) -> None:
    """Clear refusal observations for keys the merge just made borrowable here.

    WHY A MERGE INVALIDATES THE CACHE (audit caveat B). A refusal is cached in
    ``placement.state.json`` for up to its TTL (``not_a_holder``: 60 s), and until
    now nothing invalidated it when the sharing list changed — so after the operator
    re-shared a credential, this device's own document said it MAY borrow while the
    cache still answered "does not share" without dialling, and the operator read
    that as the share not having taken effect. The merge is fresh evidence on both
    counts the commonest refusals name: the owner's document arrived over a live
    link (it is reachable), and it lists this device as a holder (it does share).

    ONLY REFUSALS ARE CLEARED. A positive (``active``) observation is kept: the
    merge says nothing about whether the token itself works, and clearing it would
    throw away the ``last_grant_at`` sighting the owner-offline sentence reads. The
    cost of over-clearing (an ``interactive_required`` that the merge does not
    actually fix) is one re-ask, which is the honest price of not reasoning about
    which refusal codes a document change could contradict.

    BEST EFFORT: this runs after the merge has already committed, so a cache that
    cannot be written (a read-only config dir, a missing one) must not fail the
    merge or the pull it belongs to.

    NOT TRANSACTIONAL, AND BOUNDED ON PURPOSE (review round 1, M1). The clear is a
    cross-process read-modify-write — this function loads and saves the state file
    while a session may ``_remember`` into it — and ``PlacementState.save``'s lock
    serialises THREADS WITHIN ONE PROCESS, so last-writer-wins is the residual: a
    refusal written between the load below and the save at the end loses that ROW
    and is re-observed on the next dial, while a refusal written after the save
    survives for at most its own TTL (60 s for ``not_a_holder``) — the same shadow
    this clearing removes, bounded to one dial in flight around a pull and
    self-healing on the next expiry. Closing it would need the state module's
    writers to reload under a cross-process lock; that is a change to its contract,
    not to this function.
    """
    from local_operator.network.credentials.state import PlacementState

    document = PlacementDocument.load(network_id, root, self_device=self_device)
    state = PlacementState.load(network_id, root)
    cleared = False
    for key in changed:
        entry = document.entry(key)
        if entry is None or entry.owner_device == self_device:
            continue
        if not entry.is_holder(self_device):
            continue
        status = state.status(key)
        if status and status != "active":
            state.clear(key)
            cleared = True
    if cleared:
        with suppress(OSError):
            state.save()
