"""Blanket computer-use access with user block list and companion self-protection.

Enforces the Python-side layers before any desktop observation or input action
reaches the companion host:

1. **Companion self-protection:** the companion's own app and helper controls
   are ALWAYS refused (no self-driving) — they can never be unblocked or
   bypassed via ``app_ids`` filters or auto modes.
2. **Secure Input / secure fields:** typing is refused while Secure Input is
   active, and secure/password fields and redacted values are never surfaced.
3. **Blanket access + optional user app block list:** Once the user has granted
   OS permissions to Local Operator Computer, all non-restricted desktop apps
   are allowed without per-app approvals unless listed in
   ``<config_dir>/computer-use-policy.json`` (mode ``0600``). Corrupt or
   symlinked policy files fail closed (``policy_denied``) so disk corruption
   can never silently bypass a user's block list.
4. **Narrowing-only ``app_ids`` & V7 voice-never-modifies-policy:** Passing
   ``app_ids`` to a worker or tool call can only NARROW the set of targetable
   apps — it never overrides the user block list or companion self-protection.
   Any attempt to modify computer-use policy from ``voice`` authority is
   unconditionally refused (V7 invariant).

OS consent and security surfaces, credential apps and Settings panes are
enforced once, in the native engine, which refuses them at the boundary.
This module deliberately keeps no app-name, role or window-title keyword
lists: window titles are locale-dependent and never decide policy (design
§4.1 principle 9, §4.6).
"""

from __future__ import annotations

import errno
import json
import os
import stat
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from local_operator.atomic_files import is_link, set_descriptor_mode, stat_is_link
from local_operator.computer_use.protocol import (
    ErrorCode,
    Node,
    Target,
    has_forbidden_app_id_chars,
)
from local_operator.paths import config_dir

POLICY_FILENAME = "computer-use-policy.json"

#: Maximum allowed length for a normalized application identifier.
MAX_APP_ID_LENGTH = 256

#: Bundle / process identifiers of Local Operator Computer's own controls (the
#: main app, its hotkey helper and permission/approval prompts). This is pure
#: self-protection — the companion can never drive its own controls — and is
#: the only app-name list Python still enforces. OS consent/security surfaces,
#: credential apps and Settings panes are refused by the native engine, not
#: guessed here by name or title.
COMPANION_OWN_APP_IDS: frozenset[str] = frozenset(
    {
        "com.local-operator.computer",
        "com.local-operator.computer.hotkey-helper",
        "local-operator-computer",
        "local-operator-computer.exe",
        "localoperatorcomputer",
        "local operator computer",
    }
)

#: Namespaced prefixes covering helpers bundled under the companion's own
#: reverse-DNS namespace.
COMPANION_OWN_APP_PREFIXES: tuple[str, ...] = ("com.local-operator.computer.",)

#: AX / UIA / AT-SPI2 structural roles that identify a password / secure entry
#: field. These are platform role identifiers (not English app or window
#: names), kept because secure-field refusal and secure-value redaction stay
#: in Python (§4.6).
SECURE_FIELD_ROLES: frozenset[str] = frozenset(
    {
        "axsecuretextfield",
        "securetextfield",
        "password",
        "passwordtext",
        "password_text",
        "passwordbox",
    }
)


class PolicyError(RuntimeError):
    """Base error for computer-use policy violations."""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class VoicePolicyForbiddenError(PolicyError):
    """Raised whenever a voice surface attempts to modify computer-use policy (V7)."""

    def __init__(self) -> None:
        super().__init__(
            ErrorCode.POLICY_DENIED,
            "V7 invariant: voice input can never modify computer-use policy or grant "
            "permissions; update Computer settings on screen or via the CLI.",
        )


#: Backward-compatible alias for callers referring to the prior exception name.
VoiceApprovalForbiddenError = VoicePolicyForbiddenError


def normalize_app_id(app_id: str) -> str:
    """Normalize an application identifier for case-insensitive matching."""
    return app_id.strip().lower()


#: Suffix Windows appends to executable image names.
_WINDOWS_EXECUTABLE_SUFFIX = ".exe"

#: ``/`` and ``\`` both separate path components regardless of the host OS: the
#: backend may evaluate an id that came from (or is aimed at) a companion on a
#: different platform, and treating either as a separator only ever widens what
#: the deny/block lists catch.
_APP_ID_PATH_SEPARATORS = "/\\"


def _app_id_match_forms(app_id: str) -> tuple[str, ...]:
    """Return the distinct spellings under which ``app_id`` is deny/block matched.

    The same application reaches policy under different names depending on who
    reports it: ``<name>.exe`` (Windows image name), ``<name>`` (Linux
    ``WM_CLASS``), or a full executable path. Comparing only the normalized
    string would let any of those spellings bypass an entry written in another,
    so every id is tested in up to three forms:

    1. the normalized id, exactly as before;
    2. its basename after splitting on ``/`` and ``\\``;
    3. that basename with ONE trailing ``.exe`` removed.

    Forms are compared for equality (or against the namespaced prefixes) only --
    never as substrings -- so ``notslack.exe`` does not match ``slack`` and
    ``com.apple.finder`` does not match ``finder``. A macOS bundle id has no
    separator and no ``.exe`` suffix, so its three forms collapse to one and
    macOS matching is unchanged. Empty forms are dropped so a degenerate id
    (``.exe``, ``/``) can never match an entry by reducing to ``""``.
    """
    norm = normalize_app_id(app_id)
    # Ignore trailing separators (and whitespace between them) before taking the
    # basename, as ``pathlib`` does, so ``slack/`` cannot reduce to an empty
    # basename and slip past a stored block-list entry. Plain index scans keep
    # this linear on any input; callers do not all bound the length first.
    end = len(norm)
    while end and (norm[end - 1] in _APP_ID_PATH_SEPARATORS or norm[end - 1].isspace()):
        end -= 1
    start = max(norm.rfind(sep, 0, end) for sep in _APP_ID_PATH_SEPARATORS) + 1
    basename = norm[start:end]
    stem = basename.removesuffix(_WINDOWS_EXECUTABLE_SUFFIX)
    forms: list[str] = []
    for form in (norm, basename, stem):
        if form and form not in forms:
            forms.append(form)
    return tuple(forms)


#: Every spelling of every companion self-protection entry. Entries are
#: expanded with the same forms as the ids tested against them so matching is
#: symmetric: an entry written ``local-operator-computer.exe`` also refuses an
#: id reported as ``local-operator-computer``, and the set cannot be bypassed
#: by whichever spelling it happens not to carry.
_COMPANION_OWN_MATCH_IDS: frozenset[str] = frozenset(
    form for entry in COMPANION_OWN_APP_IDS for form in _app_id_match_forms(entry)
)


def _find_blocking_entry(app_id: str, blocked_apps: Collection[str]) -> str | None:
    """Return the user block-list entry that covers ``app_id``, or ``None``.

    Both sides are compared in all of their :func:`_app_id_match_forms`, so a
    user who blocked ``slack.exe`` is also protected from ``slack``,
    ``Slack.EXE`` and ``C:\\Program Files\\Slack\\slack.exe`` -- without that,
    blocking an app on Windows/Linux would hold only for the one spelling typed.
    The exact entry wins when present so denial messages name the id the user
    actually stored (``unblock_app`` removes by exact entry).
    """
    forms = _app_id_match_forms(app_id)
    if not forms:
        return None
    if forms[0] in blocked_apps:
        return forms[0]
    wanted = frozenset(forms)
    for entry in blocked_apps:
        if not wanted.isdisjoint(_app_id_match_forms(entry)):
            return entry
    return None


def _validate_operator_authority(authority: str) -> None:
    """Enforce V7 and explicit operator authority for policy mutations."""
    norm_authority = str(authority).strip().lower()
    if norm_authority == "voice" or norm_authority.startswith("voice"):
        raise VoicePolicyForbiddenError()
    if authority not in ("operator_ui", "operator_cli"):
        raise PolicyError(
            ErrorCode.POLICY_DENIED,
            f"invalid policy authority {authority!r}; must be 'operator_ui' or 'operator_cli'",
        )


def validate_app_id(app_id: str) -> str:
    """Validate and normalize an application identifier."""
    if not isinstance(app_id, str):
        raise PolicyError(
            ErrorCode.INVALID_REQUEST,
            "app_id must be a non-empty string",
        )
    if has_forbidden_app_id_chars(app_id):
        raise PolicyError(
            ErrorCode.INVALID_REQUEST,
            "app_id must not contain control characters, NUL bytes, or invisible format characters",
        )
    if len(app_id) > MAX_APP_ID_LENGTH:
        raise PolicyError(
            ErrorCode.INVALID_REQUEST,
            f"app_id exceeds maximum length of {MAX_APP_ID_LENGTH} characters",
        )
    norm = normalize_app_id(app_id)
    if not norm:
        raise PolicyError(
            ErrorCode.INVALID_REQUEST,
            "app_id must be non-empty",
        )
    if len(norm) > MAX_APP_ID_LENGTH:
        raise PolicyError(
            ErrorCode.INVALID_REQUEST,
            f"app_id exceeds maximum length of {MAX_APP_ID_LENGTH} characters",
        )
    return norm


_validate_app_id = validate_app_id


def is_hard_denied_app(app_id: str) -> bool:
    """Return True if ``app_id`` is the companion's own controls (self-protection).

    Fails closed (returns ``True``) for non-strings, empty/oversized IDs, or
    identifiers containing control characters, NUL bytes, or invisible format
    characters so malformed inputs can never bypass the check.

    The id is matched in every :func:`_app_id_match_forms` spelling, so
    ``local-operator-computer.exe``, ``local-operator-computer`` and a full
    executable path are all refused by the same entry.

    Credential apps, OS security agents and Settings panes are NOT matched
    here: the native engine refuses those surfaces at the boundary, and Python
    keeps no name-based deny list for them.
    """
    if (
        not isinstance(app_id, str)
        or has_forbidden_app_id_chars(app_id)
        or len(app_id) > MAX_APP_ID_LENGTH
    ):
        return True
    forms = _app_id_match_forms(app_id)
    if not forms:
        return True
    # Test every spelling (normalized id, path basename, basename without
    # ``.exe``) so a process name or executable path cannot dodge an entry.
    return any(
        form in _COMPANION_OWN_MATCH_IDS or form.startswith(COMPANION_OWN_APP_PREFIXES)
        for form in forms
    )


def is_hard_denied_node(node: Node | Mapping[str, Any] | None) -> bool:
    """Return True if an AX/UIA/AT-SPI2 node represents a secure/password field.

    Secure values are redacted and secure fields refused (§4.6); ``redacted``
    is the host's own secure-value marker and the roles are structural
    platform identifiers.
    """
    if node is None:
        return False
    if isinstance(node, Node):
        role = node.role
        redacted = node.redacted
    else:
        role = str(node.get("role", ""))
        redacted = bool(node.get("redacted", False))
    if redacted:
        return True
    return role.strip().lower() in SECURE_FIELD_ROLES


class PolicyFile(BaseModel):
    """On-disk representation of ``<config_dir>/computer-use-policy.json``.

    Accepts v2 ``blocked_apps`` as well as legacy v1 ``denied_apps`` (merged on
    read), while ignoring removed v1 fields (``grants``, ``allowed_apps``,
    ``mode``).
    """

    model_config = ConfigDict(extra="ignore")

    version: Literal[1, 2] = 2
    blocked_apps: list[str] = Field(default_factory=list)
    denied_apps: list[str] = Field(default_factory=list)

    @field_validator("version", mode="before")
    @classmethod
    def _validate_strict_version(cls, value: Any) -> Any:
        # Reject booleans (True/False coerce to 1/0 under non-strict Literal)
        # and non-integer representations so corrupt policy files fail closed.
        if isinstance(value, bool) or not isinstance(value, int) or value not in (1, 2):
            raise ValueError(f"policy version must be integer 1 or 2, got {value!r}")
        return value

    @field_validator("blocked_apps", "denied_apps")
    @classmethod
    def _reject_malformed_app_entries(cls, entries: list[str]) -> list[str]:
        for item in entries:
            if has_forbidden_app_id_chars(item) or len(item) > MAX_APP_ID_LENGTH:
                raise ValueError(
                    f"policy entry {item!r} contains forbidden characters "
                    f"or exceeds {MAX_APP_ID_LENGTH} characters"
                )
        return entries


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating a target/action against :class:`ComputerPolicyStore`."""

    allowed: bool
    code: ErrorCode | None
    reason: str
    app_id: str
    blocked_by_user: bool = False


def _atomic_write_0600(path: Path, data: bytes) -> None:
    """Write ``data`` atomically to ``path`` with ``0600`` under a ``0700`` parent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        set_descriptor_mode(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class ComputerPolicyStore:
    """User-managed app block list and hard security policy backed by ``config_dir``."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root if self._root is not None else config_dir()

    @property
    def policy_path(self) -> Path:
        return self.root / POLICY_FILENAME

    def _read_raw(self) -> PolicyFile:
        """Read ``computer-use-policy.json`` fail-closed on corruption or symlinks.

        A missing policy file yields an empty v2 policy (blanket allow for all
        non-restricted apps). Any symlink, non-regular file, unreadable file,
        or unparseable/invalid JSON raises :class:`PolicyError` with
        ``ErrorCode.POLICY_DENIED`` so corruption can never silently drop a
        user-configured block list.
        """
        path = self.policy_path
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return PolicyFile()
        except OSError as exc:
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"cannot inspect computer-use policy file {path}: {exc}",
            ) from exc

        if stat_is_link(st):
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"refusing symlinked computer-use policy file: {path}",
            )
        if not stat.S_ISREG(st.st_mode):
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"computer-use policy path is not a regular file: {path}",
            )

        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            return PolicyFile()
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PolicyError(
                    ErrorCode.POLICY_DENIED,
                    f"refusing symlinked computer-use policy file: {path}",
                ) from exc
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"computer-use policy file {path} is unreadable: {exc}",
            ) from exc

        fd_owned = True
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise PolicyError(
                    ErrorCode.POLICY_DENIED,
                    f"computer-use policy path is not a regular file: {path}",
                )
            with os.fdopen(fd, "rb") as handle:
                fd_owned = False
                raw_bytes = handle.read()
        except PolicyError:
            raise
        except OSError as exc:
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"computer-use policy file {path} could not be read: {exc}",
            ) from exc
        finally:
            if fd_owned:
                os.close(fd)

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("policy root must be a JSON object")
            return PolicyFile.model_validate(parsed)
        except (UnicodeDecodeError, ValueError, ValidationError) as exc:
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"computer-use policy file {path} is corrupt ({exc}); "
                "refusing computer access until the file is repaired.",
            ) from exc

    def _write_blocked_apps(self, blocked_apps: list[str]) -> None:
        path = self.policy_path
        if is_link(path):
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"refusing symlinked computer-use policy file: {path}",
            )
        payload = {
            "version": 2,
            "blocked_apps": blocked_apps,
        }
        encoded = json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        _atomic_write_0600(path, encoded + b"\n")

    def list_blocked_apps(self) -> list[str]:
        """Return sorted unique normalized app IDs from the user block list."""
        policy = self._read_raw()
        merged: set[str] = set()
        for item in (*policy.blocked_apps, *policy.denied_apps):
            norm = normalize_app_id(item)
            # Filter out companion self-protection entries (e.g. from legacy
            # v1 denied_apps) so they cannot stay trapped in the user-removable
            # block list; the companion's own controls stay unconditionally
            # refused.
            if norm and not is_hard_denied_app(norm):
                merged.add(norm)
        return sorted(merged)

    def is_user_blocked_app(self, app_id: str) -> bool:
        """Return True if ``app_id`` is covered by the user-configured block list.

        Matches every spelling of the same process (see
        :func:`_find_blocking_entry`), not just the literal stored entry.
        """
        if not normalize_app_id(app_id):
            return False
        return _find_blocking_entry(app_id, self.list_blocked_apps()) is not None

    def block_app(self, app_id: str, *, authority: str = "operator_ui") -> list[str]:
        """Add ``app_id`` to the user-configured block list and persist v2 policy."""
        _validate_operator_authority(authority)
        norm = validate_app_id(app_id)
        if is_hard_denied_app(norm):
            raise PolicyError(
                ErrorCode.HARD_DENIED_SURFACE,
                f"application {app_id!r} is Local Operator Computer's own control "
                "surface and cannot be added to the block list.",
            )
        current = self.list_blocked_apps()
        updated = sorted(set(current) | {norm})
        self._write_blocked_apps(updated)
        return updated

    def unblock_app(self, app_id: str, *, authority: str = "operator_ui") -> bool:
        """Remove ``app_id`` from the user-configured block list.

        Raises :class:`PolicyError` with ``ErrorCode.HARD_DENIED_SURFACE`` if
        ``app_id`` is the companion's own control surface.
        Returns ``True`` if an entry was removed, else ``False``.
        """
        _validate_operator_authority(authority)
        norm = validate_app_id(app_id)
        if is_hard_denied_app(norm):
            raise PolicyError(
                ErrorCode.HARD_DENIED_SURFACE,
                f"application {app_id!r} is Local Operator Computer's own control "
                "surface and cannot be unblocked.",
            )
        current = self.list_blocked_apps()
        if norm not in current:
            return False
        updated = [item for item in current if item != norm]
        self._write_blocked_apps(updated)
        return True

    def evaluate_target(
        self,
        target: Target | str,
        *,
        session_id: str = "",
        allowed_app_ids: Collection[str] | None = None,
        node: Node | Mapping[str, Any] | None = None,
        is_secure_input: bool = False,
        window_title: str | None = None,
        now: float | None = None,
    ) -> PolicyDecision:
        """Evaluate whether ``target`` may be observed or automated.

        Evaluation order (fail-closed at every security layer):
        1. Active Secure Input -> ``SECURE_INPUT_ACTIVE``
        2. Malformed target ``app_id`` (control/NUL/invisible chars, empty,
           oversized) -> ``POLICY_DENIED``
        3. Companion's own controls -> ``HARD_DENIED_SURFACE``
        4. Password / redacted AX node -> ``HARD_DENIED_SURFACE``
        5. Corrupt or symlinked policy file -> ``POLICY_DENIED``
        6. User-configured block list -> ``POLICY_DENIED`` (``blocked_by_user=True``)
        7. Narrowing ``allowed_app_ids`` scope -> ``POLICY_DENIED``
        8. Otherwise -> allowed (blanket access once OS permissions are granted)

        ``window_title`` is accepted for call-site compatibility and ignored:
        titles are locale-dependent and never a policy input in Python. OS
        consent/security surfaces and credential apps are refused by the native
        engine, and Secure Input / secure fields by steps 1 and 4 above.
        """
        del session_id, now, window_title
        raw_app_id = target.app_id if isinstance(target, Target) else str(target)
        norm_app = normalize_app_id(raw_app_id)

        if is_secure_input:
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.SECURE_INPUT_ACTIVE,
                reason=(
                    "Secure Input is active (password or sensitive field); "
                    "desktop input refused."
                ),
                app_id=norm_app,
            )

        try:
            norm_app = validate_app_id(raw_app_id)
        except PolicyError as exc:
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.POLICY_DENIED,
                reason=f"invalid target application identifier: {exc.message}",
                app_id=norm_app,
            )

        if is_hard_denied_app(norm_app):
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.HARD_DENIED_SURFACE,
                reason=(
                    f"target application {raw_app_id!r} is Local Operator Computer's own "
                    "control surface and cannot be self-driven."
                ),
                app_id=norm_app,
            )

        if is_hard_denied_node(node):
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.HARD_DENIED_SURFACE,
                reason="target UI element is a password or redacted secure field.",
                app_id=norm_app,
            )

        try:
            blocked_apps = self.list_blocked_apps()
        except PolicyError as exc:
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.POLICY_DENIED,
                reason=exc.message,
                app_id=norm_app,
            )

        blocking_entry = _find_blocking_entry(norm_app, blocked_apps)
        if blocking_entry is not None:
            # Name the STORED entry in the removal hint: when the target matched
            # through another spelling (``slack`` vs a stored ``slack.exe``),
            # removing the requested id would report "not on the block list".
            blocked_as = "" if blocking_entry == norm_app else f" (blocked as {blocking_entry!r})"
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.POLICY_DENIED,
                reason=(
                    f"application {raw_app_id!r} is on your Computer block list{blocked_as}. "
                    f"Remove it in Settings -> Computer or via "
                    f"'lop computer blocklist remove {blocking_entry}'."
                ),
                app_id=norm_app,
                blocked_by_user=True,
            )

        # Narrowing filter: `app_ids` can only restrict, NEVER override denials.
        if allowed_app_ids is not None:
            narrowed = {
                normalize_app_id(item)
                for item in allowed_app_ids
                if isinstance(item, str)
                and not has_forbidden_app_id_chars(item)
                and len(item) <= MAX_APP_ID_LENGTH
                and item.strip()
            }
            if norm_app not in narrowed:
                return PolicyDecision(
                    allowed=False,
                    code=ErrorCode.POLICY_DENIED,
                    reason=(
                        f"target application {raw_app_id!r} is outside the narrowed app_ids "
                        "scope for this call/worker."
                    ),
                    app_id=norm_app,
                )

        return PolicyDecision(
            allowed=True,
            code=None,
            reason="allowed",
            app_id=norm_app,
        )

    # Concise aliases shared across CLI, Desktop API routes, and tool callers.
    evaluate = evaluate_target
    check_target = evaluate_target
    evaluate_observation = evaluate_target
    evaluate_input = evaluate_target


__all__ = [
    "COMPANION_OWN_APP_IDS",
    "COMPANION_OWN_APP_PREFIXES",
    "MAX_APP_ID_LENGTH",
    "POLICY_FILENAME",
    "SECURE_FIELD_ROLES",
    "ComputerPolicyStore",
    "PolicyDecision",
    "PolicyError",
    "PolicyFile",
    "VoiceApprovalForbiddenError",
    "VoicePolicyForbiddenError",
    "is_hard_denied_app",
    "is_hard_denied_node",
    "normalize_app_id",
    "validate_app_id",
]
