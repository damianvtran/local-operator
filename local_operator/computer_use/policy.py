"""Blanket computer-use access with user block list and hard security deny-list.

Enforces three security layers before any desktop observation or input action
reaches the companion host:

1. **Hard non-overridable deny-list:** System security prompts, credential
   stores, OS consent sheets, password managers, the companion's own controls,
   and password/secure input fields are ALWAYS refused — they can never be
   unblocked or bypassed via ``app_ids`` filters or auto modes.
2. **Blanket access + optional user app block list:** Once the user has granted
   OS permissions to Local Operator Computer, all non-restricted desktop apps
   are allowed without per-app approvals unless listed in
   ``<config_dir>/computer-use-policy.json`` (mode ``0600``). Corrupt or
   symlinked policy files fail closed (``policy_denied``) so disk corruption
   can never silently bypass a user's block list.
3. **Narrowing-only ``app_ids`` & V7 voice-never-modifies-policy:** Passing
   ``app_ids`` to a worker or tool call can only NARROW the set of targetable
   apps — it never overrides the user block list or hard deny-list. Any attempt
   to modify computer-use policy from ``voice`` authority is unconditionally
   refused (V7 invariant).
"""

from __future__ import annotations

import errno
import json
import os
import re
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

#: Hard non-overridable exact bundle/process identifiers (lowercased).
#:
#: Each desktop companion names an app differently, so every credential surface
#: needs an entry in the vocabulary of every platform it ships on: macOS reports
#: a bundle id (``com.1password.1password``), Windows the executable image name
#: (``1password.exe``, from ``GetModuleBaseNameW``) and Linux the X11
#: ``WM_CLASS`` (``1password``). Blanket access makes anything missing here
#: reachable by default, so a bundle-id-only entry protects macOS alone.
#: Matching is spelling-tolerant (see :func:`_app_id_match_forms`); entries stay
#: literal so this list can be diffed against the companions' own deny-lists.
HARD_DENIED_APP_IDS: frozenset[str] = frozenset(
    {
        # --- macOS (bundle ids) ---
        # Security / TCC / Keychain / LocalAuthentication / Passwords
        "com.apple.securityagent",
        "com.apple.keychainaccess",
        "com.apple.authorizationhost",
        "com.apple.ctkahp",  # CryptoTokenKit "Smartcard Agent" (token PIN prompt)
        "com.apple.tcc",
        "com.apple.usernotificationcenter",
        "com.apple.localauthentication.uiagent",
        "com.apple.localauthenticationremoteservice",
        "com.apple.coreauthui",
        "com.apple.passwords",
        # Password & credential managers (non-overridable secret vaults); the
        # vendor prefixes in HARD_DENIED_APP_PREFIXES cover their helper apps.
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.agilebits.onepassword-osx",
        "com.bitwarden.desktop",
        "com.lastpass.lastpass",
        "com.dashlane.dashlane",
        "com.dashlane.dashlanephonefinal",
        "org.keepassxc.keepassxc",
        "com.nordpass.macos",
        "ch.protonmail.pass",
        "me.proton.pass",
        # --- All platforms: the companion's own permission/approval controls ---
        "com.local-operator.computer",
        "com.local-operator.computer.hotkey-helper",
        "local-operator-computer",
        "local-operator-computer.exe",
        "localoperatorcomputer",
        "local operator computer",
        # --- Windows + Linux (process / executable names) ---
        # Password managers and authenticators. The macOS bundle ids above never
        # match here: Windows reports ``<name>.exe`` and Linux ``<name>``, so
        # both spellings are listed for each vault.
        "1password",
        "1password.exe",
        "bitwarden",
        "bitwarden.exe",
        "keepassxc",
        "keepassxc.exe",
        "keepass",
        "keepass.exe",
        "keepass2",
        "keepass2.exe",
        "lastpass",
        "lastpass.exe",
        "dashlane",
        "dashlane.exe",
        "nordpass",
        "nordpass.exe",
        "protonpass",
        "protonpass.exe",
        "proton pass",
        "proton pass.exe",
        "authy",
        "authy.exe",
        "yubico authenticator",
        "yubico authenticator.exe",
        "yubioath-desktop",
        "yubioath-desktop.exe",
        # Image names these two actually ship under, which their product names
        # above do not match: Authy Desktop installs ``Authy Desktop.exe`` and
        # Yubico Authenticator installs ``authenticator.exe`` (per the Yubico
        # Authenticator User Guide).
        "authy desktop",
        "authy desktop.exe",
        "authenticator",
        "authenticator.exe",
        # --- Windows: UAC / Secure Desktop / Credential UI / lock screen ---
        "consent.exe",
        "credentialuibroker.exe",
        "winlogon.exe",
        "logonui.exe",
        "lockapp.exe",
        "securesystem",
        "microsoft.windows.secureassessmentbrowser",
        "microsoft.windows.sechealthui",  # Windows Security (Defender) app
        # --- Linux: polkit / pinentry / keyrings / secret prompters ---
        "polkit-gnome-authentication-agent-1",
        "polkit-mate-authentication-agent-1",
        "polkit-kde-authentication-agent-1",
        "cinnamon-polkit-agent",
        "xfce-polkit",
        "lxpolkit",
        "org.freedesktop.policykit",
        "pinentry",
        "pinentry-gtk",
        "pinentry-gtk-2",
        "pinentry-gnome3",
        "pinentry-qt",
        "pinentry-curses",
        "gcr-prompter",
        "ssh-askpass",
        "gnome-keyring-daemon",
        "seahorse",  # GNOME "Passwords and Keys"
        "kwalletmanager5",
        "kwalletd5",
        "kwalletd6",
    }
)

#: Hard non-overridable app-ID prefixes (lowercased).
#:
#: Prefixes are reserved for namespaced identifiers (reverse-DNS bundle ids and
#: the ``pinentry-<toolkit>`` family). Bare process names such as ``keepassxc``
#: are deliberately exact-only above: a ``keepass`` prefix would also swallow
#: unrelated apps that merely share the leading letters.
HARD_DENIED_APP_PREFIXES: tuple[str, ...] = (
    # macOS system security surfaces
    "com.apple.localauthentication.",
    "com.apple.security.",
    "com.apple.tcc.",
    # macOS password managers / authenticators (main app plus helpers, browser
    # bridges and per-channel variants published under the vendor namespace)
    "com.1password.",
    "com.agilebits.onepassword",
    "com.bitwarden.",
    "org.keepassxc.",
    "com.lastpass.",
    "com.dashlane.",
    "com.nordpass.",
    "ch.protonmail.pass.",
    "me.proton.pass.",
    "com.authy.",
    "com.yubico.",
    # Companion self-protection (main app plus any bundled helpers)
    "com.local-operator.computer.",
    # Linux polkit / pinentry
    "org.freedesktop.policykit.",
    "pinentry-",
)

#: AX / UIA / AT-SPI2 roles representing password / secure entry controls.
HARD_DENIED_ROLES: frozenset[str] = frozenset(
    {
        "axsecuretextfield",
        "securetextfield",
        "password",
        "passwordtext",
        "password_text",
        "passwordbox",
    }
)

#: macOS System Settings / System Preferences bundle identifiers (lowercased).
#:
#: Ordinary System Settings panes (Appearance, Displays, Desktop & Dock, Sound,
#: Wi-Fi, Bluetooth, Keyboard, Trackpad, Notifications, Wallpaper, Battery,
#: Focus, General, Date & Time, Language & Region, etc.) are allowed through
#: normal computer control. Only security/TCC/credential panes listed in
#: :data:`SENSITIVE_SYSTEM_SETTINGS_PANES` remain hard-denied, and operators
#: can still voluntarily block System Settings via the user block list.
SYSTEM_SETTINGS_APP_IDS: frozenset[str] = frozenset(
    {
        "com.apple.systempreferences",
        "com.apple.systemsettings",
    }
)

#: Case-insensitive window/pane title substrings for security, TCC, and
#: credential panes inside macOS System Settings that remain non-overridable.
SENSITIVE_SYSTEM_SETTINGS_PANES: tuple[str, ...] = (
    "privacy & security",
    "privacy and security",
    "security & privacy",
    "security and privacy",
    "accessibility",
    "screen & system audio recording",
    "screen and system audio recording",
    "screen recording",
    "input monitoring",
    "full disk access",
    "touch id & password",
    "touch id and password",
    "touch id",
    "passwords",
    "filevault",
    "lock screen",
    "login password",
    "users & groups",
    "users and groups",
)

#: Window titles indicating OS consent / credential sheets that must never be
#: automated even when hosted inside another process.
_HARD_DENIED_TITLE_RE = re.compile(
    r"(?i)\b("
    r"keychain\s+access|"
    r"wants\s+to\s+use\s+your\s+confidential\s+information|"
    r"would\s+like\s+to\s+(control\s+this\s+computer|"
    r"record\s+this\s+computer|access\s+the\s+microphone)|"
    r"user\s+account\s+control|"
    r"authentication\s+required|"
    r"enter\s+your\s+password\s+to\s+allow"
    r")\b"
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
    reports it: ``1password.exe`` (Windows image name), ``1password`` (Linux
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
    # basename, as ``pathlib`` does, so ``keepassxc/`` cannot reduce to an empty
    # basename and slip past the process-name entries. Plain index scans keep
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


#: Every spelling of every exact hard-deny entry. Entries are expanded with the
#: same forms as the ids tested against them so matching is symmetric: an entry
#: written ``consent.exe`` also refuses an id reported as ``consent``, and the
#: list cannot be bypassed by whichever spelling it happens not to carry.
_HARD_DENIED_MATCH_IDS: frozenset[str] = frozenset(
    form for entry in HARD_DENIED_APP_IDS for form in _app_id_match_forms(entry)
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
    """Return True if ``app_id`` is on the non-overridable security deny-list.

    Fails closed (returns ``True``) for non-strings, empty/oversized IDs, or
    identifiers containing control characters, NUL bytes, or invisible format
    characters so malformed inputs can never bypass deny-list matching.

    The id is matched in every :func:`_app_id_match_forms` spelling, so
    ``1Password.exe``, ``1password`` and
    ``C:\\Program Files\\1Password\\1Password.exe`` are all refused by the same
    entry.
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
        form in _HARD_DENIED_MATCH_IDS or form.startswith(HARD_DENIED_APP_PREFIXES)
        for form in forms
    )


def is_hard_denied_node(node: Node | Mapping[str, Any] | None) -> bool:
    """Return True if an AX/UIA/AT-SPI2 node represents a secure/password field."""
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
    return role.strip().lower() in HARD_DENIED_ROLES


def is_hard_denied_window_title(window_title: str | None) -> bool:
    """Return True if a window title indicates an OS security/consent sheet."""
    if not window_title:
        return False
    return _HARD_DENIED_TITLE_RE.search(window_title) is not None


def is_sensitive_system_settings_pane(app_id: str, window_title: str | None) -> bool:
    """Return True if ``app_id`` is System Settings showing a security/TCC/credential pane.

    Ordinary panes (Desktop & Dock, Appearance, Displays, Sound, Wi-Fi,
    Bluetooth, Keyboard, Trackpad, Notifications, Wallpaper, Battery, Focus,
    General, Date & Time, Language & Region, etc.) return ``False`` so models
    can automate them normally without task-specific overrides.
    """
    if not isinstance(app_id, str) or not window_title:
        return False
    if has_forbidden_app_id_chars(app_id) or len(app_id) > MAX_APP_ID_LENGTH:
        return False
    forms = _app_id_match_forms(app_id)
    if not any(form in SYSTEM_SETTINGS_APP_IDS for form in forms):
        return False
    normalized_title = " ".join(window_title.strip().lower().split())
    if not normalized_title:
        return False
    return any(pane in normalized_title for pane in SENSITIVE_SYSTEM_SETTINGS_PANES)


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
        non-hard-denied apps). Any symlink, non-regular file, unreadable file,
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
            # Filter out built-in hard-denied entries (e.g. from legacy v1
            # denied_apps) so they cannot stay trapped in the user-removable
            # block list; hard-denied apps remain unconditionally enforced.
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
                f"application {app_id!r} is already blocked by the non-overridable "
                "security deny-list.",
            )
        current = self.list_blocked_apps()
        updated = sorted(set(current) | {norm})
        self._write_blocked_apps(updated)
        return updated

    def unblock_app(self, app_id: str, *, authority: str = "operator_ui") -> bool:
        """Remove ``app_id`` from the user-configured block list.

        Raises :class:`PolicyError` with ``ErrorCode.HARD_DENIED_SURFACE`` if
        ``app_id`` is on the built-in non-overridable security deny-list.
        Returns ``True`` if an entry was removed, else ``False``.
        """
        _validate_operator_authority(authority)
        norm = validate_app_id(app_id)
        if is_hard_denied_app(norm):
            raise PolicyError(
                ErrorCode.HARD_DENIED_SURFACE,
                f"application {app_id!r} is on the non-overridable security deny-list "
                "and cannot be unblocked.",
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
        3. Built-in hard security deny-list app -> ``HARD_DENIED_SURFACE``
        4. Protected OS security/consent window title -> ``HARD_DENIED_SURFACE``
        5. Password / redacted AX node -> ``HARD_DENIED_SURFACE``
        6. Corrupt or symlinked policy file -> ``POLICY_DENIED``
        7. User-configured block list -> ``POLICY_DENIED`` (``blocked_by_user=True``)
        8. Narrowing ``allowed_app_ids`` scope -> ``POLICY_DENIED``
        9. Otherwise -> allowed (blanket access once OS permissions are granted)
        """
        del session_id, now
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
                    f"target application {raw_app_id!r} is on the non-overridable security "
                    "deny-list and cannot be automated."
                ),
                app_id=norm_app,
            )

        if is_hard_denied_window_title(window_title):
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.HARD_DENIED_SURFACE,
                reason="target window is a protected OS security or consent dialog.",
                app_id=norm_app,
            )

        if is_sensitive_system_settings_pane(norm_app, window_title):
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.HARD_DENIED_SURFACE,
                reason=(
                    f"target System Settings pane {window_title!r} is a protected "
                    "security, privacy, or credential surface and cannot be automated."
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
    "HARD_DENIED_APP_IDS",
    "HARD_DENIED_APP_PREFIXES",
    "HARD_DENIED_ROLES",
    "MAX_APP_ID_LENGTH",
    "POLICY_FILENAME",
    "SENSITIVE_SYSTEM_SETTINGS_PANES",
    "SYSTEM_SETTINGS_APP_IDS",
    "ComputerPolicyStore",
    "PolicyDecision",
    "PolicyError",
    "PolicyFile",
    "VoiceApprovalForbiddenError",
    "VoicePolicyForbiddenError",
    "is_hard_denied_app",
    "is_hard_denied_node",
    "is_hard_denied_window_title",
    "is_sensitive_system_settings_pane",
    "normalize_app_id",
    "validate_app_id",
]
