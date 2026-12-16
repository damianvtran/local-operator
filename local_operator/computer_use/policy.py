"""Default-deny per-app approval store and hard safety policy for Computer Use.

Enforces three non-negotiable security layers before any desktop observation or
input action reaches the companion host:

1. **Hard non-overridable deny-list:** System security prompts, credential
   stores, OS consent sheets, the companion's own approval/permission controls,
   and password/secure input fields are ALWAYS refused — they cannot be granted
   via approvals, ``app_ids`` filters, or yolo/auto modes.
2. **Signed default-deny per-app approvals:** Unapproved applications are
   refused by default. Operators grant session-scoped or persistent per-app
   approvals through authenticated UI/CLI/signed paths; every grant is bound
   with domain-separated length-prefixed framing (mirroring
   :mod:`local_operator.browser_bridge.site_approval` and
   :mod:`local_operator.operator.verify`) and verified via either an operator
   ES256 signature or the local ``0600`` HMAC signing key so tampered JSON
   records fail closed.
3. **Narrowing-only ``app_ids`` & V7 voice-never-approves:** Passing ``app_ids``
   to a worker or tool call can only NARROW the set of approved apps — it never
   grants access to an unapproved app. Any attempt to record an approval from
   ``voice`` authority is unconditionally refused (V7 invariant).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import struct
import tempfile
import time
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from local_operator.computer_use.protocol import ErrorCode, Node, Target
from local_operator.paths import config_dir

POLICY_FILENAME = "computer-use-policy.json"
POLICY_KEY_RELPATH = Path("run") / "computer-use" / "policy.key"

#: Versioned domain separator for computer-use app approvals. Kept distinct
#: from ``operator.verify`` domains so signatures/MACs cannot cross protocols.
COMPUTER_APPROVAL_DOMAIN = b"lop-computer-approval-v1\x00"

ApprovalScope = Literal["session", "persistent"]
ApprovalAuthority = Literal["operator_ui", "operator_cli", "operator_signed"]
ApprovalDecision = Literal["allow", "deny"]

#: Hard non-overridable exact bundle/process identifiers (lowercased).
HARD_DENIED_APP_IDS: frozenset[str] = frozenset(
    {
        # macOS security / TCC / Keychain / LocalAuthentication / Passwords
        "com.apple.securityagent",
        "com.apple.keychainaccess",
        "com.apple.authorizationhost",
        "com.apple.tcc",
        "com.apple.usernotificationcenter",
        "com.apple.systempreferences",
        "com.apple.systemsettings",
        "com.apple.localauthentication.uiagent",
        "com.apple.localauthenticationremoteservice",
        "com.apple.coreauthui",
        "com.apple.passwords",
        # Password & credential managers (non-overridable secret vaults)
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.agilebits.onepassword-osx",
        "com.bitwarden.desktop",
        "com.lastpass.lastpass",
        "com.dashlane.dashlane",
        "com.dashlane.dashlanephonefinal",
        "org.keepassxc.keepassxc",
        # Companion's own permission/approval controls
        "com.local-operator.computer",
        "local-operator-computer",
        "local-operator-computer.exe",
        "localoperatorcomputer",
        "local operator computer",
        # Windows UAC / Secure Desktop / Credential UI
        "consent.exe",
        "credentialuibroker.exe",
        "winlogon.exe",
        "logonui.exe",
        "securesystem",
        "microsoft.windows.secureassessmentbrowser",
        # Linux polkit / pinentry / secret prompters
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
    }
)

#: Hard non-overridable app-ID prefixes (lowercased).
HARD_DENIED_APP_PREFIXES: tuple[str, ...] = (
    "com.1password.",
    "com.agilebits.onepassword",
    "com.apple.localauthentication.",
    "com.apple.security.",
    "com.apple.tcc.",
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


class VoiceApprovalForbiddenError(PolicyError):
    """Raised whenever a voice surface attempts to grant a computer approval (V7)."""

    def __init__(self) -> None:
        super().__init__(
            ErrorCode.POLICY_DENIED,
            "V7 invariant: voice input can never grant or modify computer-use app approvals; "
            "approve explicitly on screen or via the CLI.",
        )


def _lp(value: str) -> bytes:
    """4-byte big-endian length-prefixed UTF-8 framing (mirrors ``operator.verify``)."""
    raw = value.encode("utf-8", "surrogatepass")
    return struct.pack(">I", len(raw)) + raw


def normalize_app_id(app_id: str) -> str:
    """Normalize an application identifier for case-insensitive matching."""
    return app_id.strip().lower()


def is_hard_denied_app(app_id: str) -> bool:
    """Return True if ``app_id`` is on the non-overridable security deny-list."""
    norm = normalize_app_id(app_id)
    if not norm:
        return True
    if norm in HARD_DENIED_APP_IDS:
        return True
    return any(norm.startswith(prefix) for prefix in HARD_DENIED_APP_PREFIXES)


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


def approval_signed_payload(
    *,
    app_id: str,
    scope: ApprovalScope,
    session_id: str,
    decision: ApprovalDecision,
    granted_at: int,
    expires_at: int,
    authority: str,
) -> bytes:
    """Build the canonical domain-separated bytes covered by a grant signature/MAC."""
    return b"".join(
        (
            COMPUTER_APPROVAL_DOMAIN,
            _lp(normalize_app_id(app_id)),
            _lp(scope),
            _lp(session_id),
            _lp(decision),
            _lp(str(granted_at)),
            _lp(str(expires_at)),
            _lp(authority),
        )
    )


class AppApprovalGrant(BaseModel):
    """One signed/authenticated per-app approval record."""

    model_config = ConfigDict(extra="forbid")

    grant_id: str = Field(min_length=1, max_length=128)
    app_id: str = Field(min_length=1, max_length=256)
    scope: ApprovalScope
    session_id: str = ""
    decision: ApprovalDecision = "allow"
    authority: ApprovalAuthority
    granted_at: int = Field(ge=0)
    expires_at: int = Field(default=0, ge=0)
    sig_alg: Literal["hmac-sha256", "es256"] = "hmac-sha256"
    signature: str = Field(min_length=16, max_length=512)
    key_id: str = ""
    note: str = Field(default="", max_length=512)

    def canonical_payload(self) -> bytes:
        return approval_signed_payload(
            app_id=self.app_id,
            scope=self.scope,
            session_id=self.session_id,
            decision=self.decision,
            granted_at=self.granted_at,
            expires_at=self.expires_at,
            authority=self.authority,
        )

    def is_expired(self, *, now: float | None = None) -> bool:
        if self.expires_at <= 0:
            return False
        current = time.time() if now is None else now
        return current >= float(self.expires_at)


class PolicyFile(BaseModel):
    """On-disk representation of ``<config_dir>/computer-use-policy.json``."""

    model_config = ConfigDict(extra="ignore")

    version: Literal[1] = 1
    grants: list[AppApprovalGrant] = Field(default_factory=list)


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating a target/action against :class:`ComputerPolicyStore`."""

    allowed: bool
    code: ErrorCode | None
    reason: str
    app_id: str
    requires_approval: bool = False
    grant_id: str | None = None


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
        os.fchmod(fd, 0o600)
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
    """Signed default-deny per-app approval store backed by ``config_dir``."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        hmac_secret: bytes | None = None,
        operator_public_key_pem: bytes | None = None,
    ) -> None:
        self._root = root
        self._explicit_hmac_secret = hmac_secret
        self._operator_public_key_pem = operator_public_key_pem

    @property
    def root(self) -> Path:
        return self._root if self._root is not None else config_dir()

    @property
    def policy_path(self) -> Path:
        return self.root / POLICY_FILENAME

    @property
    def key_path(self) -> Path:
        return self.root / POLICY_KEY_RELPATH

    def _load_or_create_hmac_secret(self, *, create: bool) -> bytes | None:
        if self._explicit_hmac_secret is not None:
            return self._explicit_hmac_secret
        key_file = self.key_path
        if key_file.is_symlink():
            if create:
                raise PolicyError(
                    ErrorCode.POLICY_DENIED,
                    f"refusing symlinked computer-use policy signing key: {key_file}",
                )
            return None
        if key_file.exists():
            if not key_file.is_file():
                if create:
                    raise PolicyError(
                        ErrorCode.INTERNAL_ERROR,
                        f"computer-use policy signing key is not a regular file: {key_file}",
                    )
                return None
            try:
                raw = key_file.read_bytes().strip()
                if len(raw) >= 32:
                    return bytes.fromhex(raw.decode("ascii"))
            except (OSError, ValueError, UnicodeDecodeError):
                pass
            # Corrupt or truncated key file: never silently overwrite (which would
            # invalidate existing grants without operator awareness) and never assert.
            if create:
                raise PolicyError(
                    ErrorCode.INTERNAL_ERROR,
                    f"computer-use policy signing key is corrupt or unreadable: {key_file}",
                )
            return None
        if not create:
            return None
        key_bytes = secrets.token_bytes(32)
        _atomic_write_0600(key_file, key_bytes.hex().encode("ascii"))
        return key_bytes

    def _compute_hmac(self, payload: bytes, secret_bytes: bytes) -> str:
        return hmac.new(secret_bytes, payload, hashlib.sha256).hexdigest()

    def _verify_grant_signature(self, grant: AppApprovalGrant) -> bool:
        # Defense-in-depth: operator_signed grants MUST carry a verified ES256
        # signature and can never downgrade to local HMAC verification.
        if grant.authority == "operator_signed" and grant.sig_alg != "es256":
            return False
        payload = grant.canonical_payload()
        if grant.sig_alg == "hmac-sha256":
            secret_bytes = self._load_or_create_hmac_secret(create=False)
            if secret_bytes is None:
                return False
            expected = self._compute_hmac(payload, secret_bytes)
            return hmac.compare_digest(expected, grant.signature)
        if grant.sig_alg == "es256":
            return self._verify_es256(payload, grant.signature)
        return False

    def _verify_es256(self, payload: bytes, signature_b64: str) -> bool:
        """Verify an ES256/DER operator signature when a public key/anchor is present.

        Supports the operator trust anchor's 65-byte uncompressed P-256 point
        (``OperatorAnchor.spki``), DER SubjectPublicKeyInfo bytes, and explicit
        PEM-encoded public keys.
        """
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import ec
        except Exception:  # noqa: BLE001
            return False

        key_bytes: bytes | None = self._operator_public_key_pem
        if key_bytes is None:
            try:
                from local_operator.operator import trust as op_trust

                loaded = op_trust.load_anchor()
                if not loaded.usable or loaded.anchor is None:
                    return False
                key_bytes = loaded.anchor.spki
            except Exception:  # noqa: BLE001
                return False

        try:
            sig_bytes = base64.b64decode(signature_b64.encode("ascii"), validate=True)
            if len(key_bytes) == 65 and key_bytes[0] == 0x04:
                pub: Any = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), key_bytes)
            elif key_bytes.lstrip().startswith(b"-----BEGIN "):
                pub = serialization.load_pem_public_key(key_bytes)
            else:
                pub = serialization.load_der_public_key(key_bytes)
            if not isinstance(pub, ec.EllipticCurvePublicKey):
                return False
            pub.verify(sig_bytes, payload, ec.ECDSA(hashes.SHA256()))
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False

    def _read_raw(self) -> PolicyFile:
        path = self.policy_path
        if not path.is_file():
            return PolicyFile()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return PolicyFile.model_validate(raw)
        except Exception:  # noqa: BLE001 - corrupt policy fails closed (empty grants)
            return PolicyFile()

    def _write_raw(self, policy: PolicyFile) -> None:
        encoded = json.dumps(
            policy.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        _atomic_write_0600(self.policy_path, encoded + b"\n")

    def list_grants(
        self,
        *,
        session_id: str | None = None,
        include_expired: bool = False,
        now: float | None = None,
    ) -> list[AppApprovalGrant]:
        """Return verified grants (tampered or hard-denied records are dropped)."""
        policy = self._read_raw()
        verified: list[AppApprovalGrant] = []
        for grant in policy.grants:
            if is_hard_denied_app(grant.app_id):
                continue
            if not self._verify_grant_signature(grant):
                continue
            if not include_expired and grant.is_expired(now=now):
                continue
            if (
                session_id is not None
                and grant.scope == "session"
                and grant.session_id != session_id
            ):
                continue
            verified.append(grant)
        return verified

    def grant_app(
        self,
        app_id: str,
        *,
        scope: ApprovalScope = "session",
        session_id: str | None = "",
        authority: str = "operator_ui",
        ttl_s: int | None = None,
        expires_at: float | None = None,
        note: str = "",
        es256_signature: str | None = None,
        key_id: str = "",
        now: float | None = None,
    ) -> AppApprovalGrant:
        """Record a signed per-app approval grant.

        Enforces:
        - V7: ``authority == "voice"`` is unconditionally rejected.
        - Hard deny-list: system security apps and companion controls can NEVER
          be granted.
        - Session scope requires a non-empty ``session_id``.
        """
        if authority == "voice" or str(authority).strip().lower().startswith("voice"):
            raise VoiceApprovalForbiddenError()
        if authority not in ("operator_ui", "operator_cli", "operator_signed"):
            raise PolicyError(
                ErrorCode.POLICY_DENIED,
                f"invalid approval authority {authority!r}; must be explicit operator authority",
            )
        norm_app = normalize_app_id(app_id)
        if is_hard_denied_app(norm_app):
            raise PolicyError(
                ErrorCode.HARD_DENIED_SURFACE,
                f"application {app_id!r} is on the hard non-overridable security deny-list",
            )
        raw_session = (session_id or "").strip()
        if scope == "session" and not raw_session:
            raise PolicyError(
                ErrorCode.INVALID_REQUEST,
                "session-scoped computer approval requires a non-empty session_id",
            )
        bound_session = raw_session if scope == "session" else ""
        granted_at = int(time.time() if now is None else now)
        if expires_at is not None and expires_at > 0:
            computed_expires_at = int(expires_at)
        elif ttl_s is not None and ttl_s > 0:
            computed_expires_at = granted_at + int(ttl_s)
        else:
            computed_expires_at = 0

        payload = approval_signed_payload(
            app_id=norm_app,
            scope=scope,
            session_id=bound_session,
            decision="allow",
            granted_at=granted_at,
            expires_at=computed_expires_at,
            authority=authority,
        )
        if authority == "operator_signed" and not es256_signature:
            raise PolicyError(
                ErrorCode.UNAUTHORIZED,
                "authority='operator_signed' requires a valid es256_signature "
                "(HMAC downgrade forbidden)",
            )
        if es256_signature is not None:
            if not self._verify_es256(payload, es256_signature):
                raise PolicyError(
                    ErrorCode.UNAUTHORIZED,
                    "operator ES256 signature verification failed for computer approval",
                )
            sig_alg: Literal["hmac-sha256", "es256"] = "es256"
            signature = es256_signature
        else:
            secret_bytes = self._load_or_create_hmac_secret(create=True)
            if secret_bytes is None:
                raise PolicyError(
                    ErrorCode.INTERNAL_ERROR,
                    "could not load or initialize computer-use policy signing key",
                )
            sig_alg = "hmac-sha256"
            signature = self._compute_hmac(payload, secret_bytes)

        grant = AppApprovalGrant(
            grant_id=f"cgrant_{secrets.token_hex(8)}",
            app_id=norm_app,
            scope=scope,
            session_id=bound_session,
            decision="allow",
            authority=authority,  # type: ignore[arg-type]
            granted_at=granted_at,
            expires_at=computed_expires_at,
            sig_alg=sig_alg,
            signature=signature,
            key_id=key_id,
            note=note[:512],
        )
        policy = self._read_raw()
        # Replace any prior grant for the same (app_id, scope, session_id).
        retained = [
            existing
            for existing in policy.grants
            if not (
                normalize_app_id(existing.app_id) == norm_app
                and existing.scope == scope
                and existing.session_id == bound_session
            )
        ]
        retained.append(grant)
        self._write_raw(PolicyFile(grants=retained))
        return grant

    def revoke_app(
        self,
        app_id: str,
        *,
        scope: ApprovalScope | None = None,
        session_id: str | None = None,
    ) -> int:
        """Revoke matching grants for ``app_id``; returns number of removed grants."""
        norm_app = normalize_app_id(app_id)
        policy = self._read_raw()
        retained: list[AppApprovalGrant] = []
        removed = 0
        for existing in policy.grants:
            same_app = normalize_app_id(existing.app_id) == norm_app
            same_scope = scope is None or existing.scope == scope
            same_session = session_id is None or existing.session_id == session_id
            if same_app and same_scope and same_session:
                removed += 1
            else:
                retained.append(existing)
        if removed:
            self._write_raw(PolicyFile(grants=retained))
        return removed

    def revoke_session_grants(self, session_id: str) -> int:
        """Remove all session-scoped grants belonging to ``session_id``."""
        if not session_id:
            return 0
        policy = self._read_raw()
        retained = [
            g for g in policy.grants if not (g.scope == "session" and g.session_id == session_id)
        ]
        removed = len(policy.grants) - len(retained)
        if removed:
            self._write_raw(PolicyFile(grants=retained))
        return removed

    def evaluate_target(
        self,
        target: Target | str,
        *,
        session_id: str,
        allowed_app_ids: Collection[str] | None = None,
        node: Node | Mapping[str, Any] | None = None,
        is_secure_input: bool = False,
        window_title: str | None = None,
        now: float | None = None,
    ) -> PolicyDecision:
        """Evaluate whether ``session_id`` may observe/act on ``target``.

        ``allowed_app_ids`` strictly NARROWS authority: a target must be BOTH
        inside ``allowed_app_ids`` (when provided) AND backed by a valid signed
        grant in the policy store, and NEVER on the hard deny-list.
        """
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

        if is_hard_denied_node(node):
            return PolicyDecision(
                allowed=False,
                code=ErrorCode.HARD_DENIED_SURFACE,
                reason="target UI element is a password or redacted secure field.",
                app_id=norm_app,
            )

        # Narrowing filter: `app_ids` can only restrict, NEVER grant.
        if allowed_app_ids is not None:
            narrowed = {normalize_app_id(item) for item in allowed_app_ids if item.strip()}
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

        # Check verified grants (session-scoped for this session OR persistent).
        for grant in self.list_grants(session_id=session_id, now=now):
            if normalize_app_id(grant.app_id) == norm_app and grant.decision == "allow":
                return PolicyDecision(
                    allowed=True,
                    code=None,
                    reason="approved",
                    app_id=norm_app,
                    grant_id=grant.grant_id,
                )

        return PolicyDecision(
            allowed=False,
            code=ErrorCode.POLICY_DENIED,
            reason=(
                f"application {raw_app_id!r} is not approved for computer use "
                "(default-deny policy). Approve it in Settings -> Computer or via "
                "'lop computer' / desktop approval controls."
            ),
            app_id=norm_app,
            requires_approval=True,
        )

    # Concise aliases shared across CLI, Desktop API routes, and tool callers.
    grant = grant_app
    revoke = revoke_app
    evaluate = evaluate_target
    check_target = evaluate_target


__all__ = [
    "COMPUTER_APPROVAL_DOMAIN",
    "HARD_DENIED_APP_IDS",
    "HARD_DENIED_APP_PREFIXES",
    "HARD_DENIED_ROLES",
    "POLICY_FILENAME",
    "POLICY_KEY_RELPATH",
    "AppApprovalGrant",
    "ApprovalAuthority",
    "ApprovalDecision",
    "ApprovalScope",
    "ComputerPolicyStore",
    "PolicyDecision",
    "PolicyError",
    "PolicyFile",
    "VoiceApprovalForbiddenError",
    "approval_signed_payload",
    "is_hard_denied_app",
    "is_hard_denied_node",
    "is_hard_denied_window_title",
    "normalize_app_id",
]
