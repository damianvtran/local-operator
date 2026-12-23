"""Agent Delegate v2.1 device enrolment (``lop vault enroll``).

SECURITY & INTEROP CONTRACT (Spec §1.3 #1, §4.3, §5.1, §5.4):
* Native-app RFC 8252 loopback (``127.0.0.1:<ephemeral>`` ONLY) + RFC 7636 PKCE
  (``S256``), requesting ``scope=openid`` ONLY (never ``email``, ``profile``, or
  ``offline_access``).
* Refuses headless / non-browser environments explicitly. ZERO CLI flags,
  environment variables, or file bypasses exist for ``code``, ``id_token``,
  ``--yes``, or ``root_pk``.
* Verifies the root-signed bootstrap bundle (KRL, Floor GF, purpose certs, and
  enrolment beacon) against the release-pinned ``TrustAnchor`` (or test DI
  constructor override) BEFORE opening the browser.
* Binds ``ch_id`` and OIDC ``nonce`` to the verified beacon digest, device
  Ed25519 public key, and 16-byte fresh ``lop_nonce16``.
* Redeems the OAuth authorization code directly at Google or tenant-pinned
  Microsoft (strictly forbidding ``common``, ``organizations``, ``consumers``).
  Radient supplies only Google's installed-app client secret, before sign-in; it
  never receives the code or PKCE verifier, and the id_token only sealed.
* Seals ``{id_token, pk32, label, claimed_bridge_hint, beacon_seq, beacon_digest,
  lop_nonce16, profile_id}`` to the certified ``enrol-recipient`` P-256 key via
  RFC 9180 HPKE, signs outer ``enrol_submit`` with Ed25519, verifies the
  Authority-signed ``intake_receipt``, and polls device-signed ``enrol_status``
  until an Authority-signed ``endpoint_receipt{eid, row_rev, ae, state="active"}``
  confirms activation.
* Keys the local secret store and ``enrollment.json`` by Authority ``eid``
  (``vep_<32 hex>``); Team Bridge ``bep_...`` is demoted strictly to an
  unverified ``claimed_bridge_hint``.
* Keeps an unfinished enrolment (device key in the encrypted store, ids in
  ``enroll_pending.json``) until the intake expires, so a stopped command picks up
  the SAME device instead of leaving one activated in Console that nothing holds.
"""

from __future__ import annotations

import contextlib
import hmac
import http.server
import json
import os
import re
import secrets
import socket
import socketserver
import sys
import threading
import time
import unicodedata
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from local_operator.agent_shell import in_agent_shell
from local_operator.providers.oauth.pkce import create_pkce_pair
from local_operator.secrets.errors import SecretExists
from local_operator.vault_agent import crypto, eligibility, keys, trust, wire
from local_operator.vault_agent.client import VaultClient

#: Provider native desktop client registrations (provisioned under B-2).
GOOGLE_ENROL_PROFILE_ID = "google-enrol-v1"
MICROSOFT_ENROL_PROFILE_ID = "microsoft-enrol-v1"

GOOGLE_AUTHORIZE_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_ISSUERS = ("https://accounts.google.com", "accounts.google.com")

#: Production native desktop OAuth 2.0 public client IDs (B-2, 2026-12-06; zero secrets
#: in this source: see ``_fetch_google_client_secret``).
#: Google: ``Radient Vault CLI Enrol (lop)``, Desktop app, GCP project ``778402241192``
#: (distinct from web login and approval clients).
DEFAULT_GOOGLE_CLIENT_ID = (
    "778402241192-b3hj7611pah7icu2q94grn8hu8k8si2n.apps.googleusercontent.com"
)
#: Microsoft Entra: ``Radient Vault CLI Enrol (lop)``, multitenant public native desktop
#: app with zero client secrets (distinct from ``ce6f7818-fa68-4063-ae88-5c4888bc4f9f``).
DEFAULT_MICROSOFT_CLIENT_ID = "3e145baf-714f-40bd-af80-1b537331d7e0"

#: RFC 6749 §5.2 token-endpoint error codes: the only text from a failed exchange that
#: is ever repeated to the user. Anything else in the response could echo the request.
_TOKEN_ERROR_CODES = frozenset(
    {
        "invalid_request",
        "invalid_client",
        "invalid_grant",
        "unauthorized_client",
        "unsupported_grant_type",
        "invalid_scope",
    }
)

FORBIDDEN_MICROSOFT_TENANTS = frozenset({"common", "organizations", "consumers"})
MICROSOFT_TENANT_GUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_FORBIDDEN_MS_PATH_RE = re.compile(r"(?:^|/)(common|organizations|consumers)(?:/|$)", re.IGNORECASE)

LOOPBACK_HOST = "127.0.0.1"
CALLBACK_PATH = "/callback"
DEFAULT_OAUTH_TIMEOUT_SECONDS = 300
DEFAULT_ACTIVATION_TIMEOUT_SECONDS = 600
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
MAX_POLL_ERRORS = 3


class EnrolError(Exception):
    """Explicit failure during ``lop vault enroll``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class EnrolRefused(EnrolError):
    """The Authority refused this intake's status check; asking again may not change that."""


@dataclass(frozen=True)
class ProviderProfile:
    """Typed OIDC provider configuration (injected directly in tests; never env/CLI bypass)."""

    profile_id: str
    provider: str  # "google" | "microsoft"
    client_id: str
    authorize_url: str
    token_url: str
    expected_issuers: tuple[str, ...]
    microsoft_tenant: str | None = None


@dataclass(frozen=True)
class EnrolResult:
    """Verified completed Gen 2 device enrolment."""

    enrollment: eligibility.Enrollment
    intake_id: str
    receipt: trust.VerifiedEndpointReceipt


@dataclass(frozen=True)
class GuidedEnrollmentAttempt:
    """Binding frozen at authorization, never reconstructed from the final receipt."""

    selected_tenant: str
    access_revision: int
    pk32: bytes
    issued_at: int
    expires_at: int


#: The unfinished enrolment beside the other Vault records. Never holds the key itself.
PENDING_NAME = "enroll_pending.json"


@dataclass(frozen=True)
class PendingEnrollment:
    """An intake the Authority accepted and this device has not finished. Not secret."""

    intake_id: str
    key_fingerprint: str
    ch_id: str
    label: str
    hint: str
    expires_at: int


def read_pending(config_dir: Path) -> PendingEnrollment | None:
    """The unfinished enrolment whose key this device still holds, expired or not."""

    data = eligibility._read_json(eligibility.vault_dir(config_dir) / PENDING_NAME)
    if data is None:
        return None
    intake_id, fingerprint = data.get("intake_id"), data.get("key_fingerprint")
    ch_id = data.get("ch_id")
    label, hint, expires_at = data.get("label"), data.get("hint"), data.get("expires_at")
    if (
        not isinstance(intake_id, str)
        or not wire.INTAKE_ID_RE.fullmatch(intake_id)
        or not isinstance(fingerprint, str)
        or not isinstance(ch_id, str)
        or not isinstance(label, str)
        or not isinstance(hint, str)
        or type(expires_at) is not int
    ):
        return None
    try:
        seed = keys.load_seed(intake_id, config_dir)
    except Exception:  # noqa: BLE001 - an unreadable key cannot finish this enrolment
        return None
    if seed is None or keys.fingerprint_for_seed(seed) != fingerprint:
        return None  # `lop vault disconnect` removed the key: start over.
    return PendingEnrollment(intake_id, fingerprint, ch_id, label, hint, expires_at)


def _remember_pending(config_dir: Path, pending: PendingEnrollment, seed: bytes) -> None:
    # Key first: a record without its key reads as "nothing to continue".
    keys.store_seed(pending.intake_id, seed, config_dir)
    with eligibility._grant_lock(config_dir):
        eligibility._write_json(eligibility.vault_dir(config_dir) / PENDING_NAME, asdict(pending))


def forget_pending(config_dir: Path, pending: PendingEnrollment) -> None:
    """Drop a finished or dead intake and its key. Never touches an activated device's key."""

    path = eligibility.vault_dir(config_dir) / PENDING_NAME
    with contextlib.suppress(OSError), eligibility._grant_lock(config_dir):
        # Another run may have recorded its own intake since; that one is not ours to drop.
        if (eligibility._read_json(path) or {}).get("intake_id") == pending.intake_id:
            path.unlink(missing_ok=True)
    with contextlib.suppress(Exception):
        keys.delete_seed(pending.intake_id, config_dir)


def _require_empty_guided_target(config_dir: Path) -> None:
    # Even unreadable records and dangling links occupy their target. Guided
    # setup is not a repair, replacement, or local resume path.
    directory = eligibility.vault_dir(config_dir)
    for name in (eligibility.ENROLLMENT_NAME, eligibility.GRANT_NAME, eligibility.LOCAL_STOP_NAME):
        try:
            (directory / name).lstat()
        except FileNotFoundError:
            continue
        raise EnrolError("guided_local_state_exists", "Guided enrolment needs empty local state.")


def install_guided_enrollment(
    config_dir: Path,
    *,
    attempt: GuidedEnrollmentAttempt,
    seed: bytes,
    raw_receipt: Mapping[str, Any],
    anchor: trust.TrustAnchor,
    bootstrap_bundle: Mapping[str, Any],
    label: str = "",
    claimed_bridge_hint: str = "",
    clock: Callable[[], float] = time.time,
) -> eligibility.Enrollment:
    """Complete the local half of a guided enrolment, without creating any grant.

    Deliberately unwired. Before remote activation the caller must bind the
    authorized Team and a fresh device key to the original attempt window.
    Neither the bootstrap nor the signed receipt can extend that authorization.
    """
    if (
        not isinstance(attempt.selected_tenant, str)
        or not attempt.selected_tenant
        or type(attempt.access_revision) is not int
        or attempt.access_revision < 0
        or type(attempt.issued_at) is not int
        or type(attempt.expires_at) is not int
        or not 0 <= attempt.issued_at < attempt.expires_at
    ):
        raise EnrolError("guided_attempt_invalid", "Invalid guided enrolment context.")
    if (
        not isinstance(seed, bytes)
        or len(seed) != 32
        or not isinstance(attempt.pk32, bytes)
        or not hmac.compare_digest(keys.public_key_from_seed(seed), attempt.pk32)
    ):
        raise EnrolError("guided_seed_mismatch", "The device key does not match the attempt.")

    def require_window(now: float) -> None:
        if not attempt.issued_at <= now < attempt.expires_at:
            raise EnrolError("guided_attempt_stale", "The guided enrolment attempt is not current.")

    now = clock()
    require_window(now)
    try:
        # No config_dir here: even a valid bootstrap cannot pin the trust floor
        # before the device and its minima can be published together.
        bootstrap = anchor.verify_bootstrap(
            bootstrap_bundle, now=now, required_purposes=("endpoint-receipt",), persist_hwm=False
        )
        if not isinstance(raw_receipt, Mapping):
            raise EnrolError("trust_invalid_object", "Invalid guided enrolment receipt.")
        receipt = anchor.verify_endpoint_receipt(
            raw_receipt,
            bootstrap=bootstrap,
            expected_pk32=attempt.pk32,
            expected_tenant=attempt.selected_tenant,
            now=now,
        )
        # A valid future-generation receipt may advance trust elsewhere, but
        # guided enrolment must not commit a device the native reader cannot use.
        if (
            receipt.state != "active"
            or receipt.generation != eligibility._NATIVE_ENROLLMENT_GENERATION
        ):
            raise EnrolError(
                "guided_endpoint_inactive", "Guided enrolment needs an active Gen 2 device."
            )
        if not attempt.issued_at <= receipt.authority_time < attempt.expires_at:
            raise EnrolError("guided_receipt_stale", "The receipt is outside the attempt window.")
        # The verifier rejects epochs newer than the signed bootstrap. Refuse
        # older ones too; we did not pre-pin the bootstrap's minima on disk.
        if (
            receipt.krl_epoch < bootstrap.krl.krl_epoch
            or receipt.floor_serial < bootstrap.floor.serial
        ):
            raise trust.TrustError(
                "trust_hwm_rollback", "The receipt predates the verified bootstrap."
            )
        cert = bootstrap.cert_for("endpoint-receipt", receipt.kid)

        def require_current() -> None:
            checked_at = clock()
            require_window(checked_at)
            bootstrap.check_valid_at(checked_at, cert=cert)

        enrollment = eligibility.Enrollment(
            eid=receipt.eid,
            tenant_id=receipt.tenant,
            ae=receipt.ae,
            row_rev=receipt.row_rev,
            tm_inc=receipt.tm_inc,
            generation=receipt.generation,
            key_fingerprint=wire.key_fingerprint(receipt.pk32),
            state=receipt.state,
            label=sanitize_device_label(label) if label else "",
            claimed_bridge_hint=claimed_bridge_hint,
            authority_time=receipt.authority_time,
            krl_epoch=receipt.krl_epoch,
            floor_serial=receipt.floor_serial,
        )
        _publish_guided_enrollment(
            config_dir, enrollment, seed, attempt.access_revision, require_current
        )
    except SecretExists:
        raise EnrolError("guided_seed_exists", "The Vault endpoint key already exists.") from None
    except trust.TrustError as exc:
        raise EnrolError(exc.code, "Cannot verify the guided enrolment receipt.") from None
    return enrollment


def _publish_guided_enrollment(
    config_dir: Path,
    enrollment: eligibility.Enrollment,
    seed: bytes,
    revision: int,
    require_current: Callable[[], None],
) -> None:
    # Keep the signer and its publication in the same lifecycle as disconnect,
    # including rollback. Access state still takes grant before HWM.
    with (
        eligibility._signer_lifecycle_lock(config_dir),
        eligibility._grant_lock(config_dir),
        trust._hwm_lock(config_dir),
    ):
        if eligibility._read_grant_revision(config_dir) != revision:
            raise EnrolError(
                "guided_local_state_changed", "Local Vault access changed during enrolment."
            )
        _require_empty_guided_target(config_dir)
        prior = trust._read_hwm_snapshot(config_dir)
        if prior.enrollment is not None:
            raise EnrolError(
                "guided_local_state_exists", "Guided enrolment needs empty local state."
            )
        hwm = trust._check_and_advance_hwm_unlocked(
            config_dir,
            krl_epoch=enrollment.krl_epoch,
            floor_serial=enrollment.floor_serial,
            generation=enrollment.generation,
            eid=enrollment.eid,
            row_rev=enrollment.row_rev,
            ae=enrollment.ae,
            persist=False,
        )
        target = trust._HwmSnapshot(hwm, trust._HWM_ENVELOPE_SCHEMA, enrollment)
        # Do not stage against floors that cannot be represented in schema 2.
        trust._parse_hwm_snapshot(config_dir, trust._hwm_payload(target))
        require_current()
        retain_seed = False

        def authorize_replace() -> None:
            nonlocal retain_seed
            if (
                eligibility._read_grant_revision(config_dir) != revision + 1
                or trust._read_hwm_snapshot(config_dir) != prior
            ):
                raise EnrolError(
                    "guided_local_state_changed", "Local Vault access changed during enrolment."
                )
            _require_empty_guided_target(config_dir)
            # For an accepted publish, this last clock sample after temp fsync
            # is its authorization linearization point. The kernel can expose
            # the rename later; neither a post-rename expiry check nor a reverse
            # rename can undo that decision.
            require_current()
            retain_seed = True

        with keys._staged_seed(
            enrollment.eid,
            seed,
            config_dir,
            reserve_revision=lambda: eligibility._advance_grant_revision(config_dir, revision),
            retain_on_error=lambda: retain_seed,
        ):
            try:
                trust._write_hwm(config_dir, target, before_replace=authorize_replace)
            except BaseException as exc:
                if not retain_seed:
                    raise  # Never authorized replacement; the staged row is not referenced.
                try:
                    observed = trust._read_hwm_snapshot(config_dir)
                except (trust.TrustError, OSError):
                    observed = None
                if observed == prior:
                    retain_seed = False  # Definitive nonpublication under both locks.
                    raise
                if not isinstance(exc, Exception):
                    raise  # Keep the signer, but don't turn an interruption into success.
                if observed != target:
                    raise EnrolError(
                        "guided_publication_uncertain",
                        "Cannot confirm guided enrolment publication.",
                    ) from exc
                # Exact target is already committed. Keep the signer and finish
                # normally even though the atomic writer reported an error.
        eligibility.clear_eligibility(config_dir)


def build_google_profile(*, client_id: str = DEFAULT_GOOGLE_CLIENT_ID) -> ProviderProfile:
    return ProviderProfile(
        profile_id=GOOGLE_ENROL_PROFILE_ID,
        provider="google",
        client_id=client_id,
        authorize_url=GOOGLE_AUTHORIZE_URL,
        token_url=GOOGLE_TOKEN_URL,
        expected_issuers=GOOGLE_ISSUERS,
    )


def build_microsoft_profile(
    *,
    tenant_id: str,
    client_id: str = DEFAULT_MICROSOFT_CLIENT_ID,
) -> ProviderProfile:
    """Build a tenant-pinned Microsoft Entra OIDC profile.

    Strictly forbids ``common``, ``organizations``, and ``consumers`` endpoints
    and requires an exact Entra tenant GUID (Spec §5.4).
    """

    cleaned = (tenant_id or "").strip()
    if cleaned.lower() in FORBIDDEN_MICROSOFT_TENANTS:
        raise EnrolError(
            "invalid_microsoft_tenant",
            f"Microsoft tenant {cleaned!r} is forbidden; "
            "an explicit Entra tenant GUID is required.",
        )
    if not MICROSOFT_TENANT_GUID_RE.fullmatch(cleaned):
        raise EnrolError(
            "invalid_microsoft_tenant",
            "Microsoft enrolment requires an explicit Entra tenant GUID "
            "(not common/organizations/consumers).",
        )
    normalized = cleaned.lower()
    return ProviderProfile(
        profile_id=MICROSOFT_ENROL_PROFILE_ID,
        provider="microsoft",
        client_id=client_id,
        authorize_url=f"https://login.microsoftonline.com/{normalized}/oauth2/v2.0/authorize",
        token_url=f"https://login.microsoftonline.com/{normalized}/oauth2/v2.0/token",
        expected_issuers=(f"https://login.microsoftonline.com/{normalized}/v2.0",),
        microsoft_tenant=normalized,
    )


def validate_provider_profile(profile: ProviderProfile) -> None:
    if profile.provider not in ("google", "microsoft"):
        raise EnrolError("invalid_provider", f"Unsupported OIDC provider {profile.provider!r}.")
    if not profile.client_id or not profile.profile_id:
        raise EnrolError("invalid_provider", "Provider profile is missing client_id or profile_id.")
    if len(profile.profile_id.encode("utf-8")) > wire.MAX_PROFILE_ID_BYTES:
        raise EnrolError("invalid_provider", "Provider profile_id exceeds 32 bytes.")
    if not profile.expected_issuers:
        raise EnrolError("invalid_provider", "Provider profile must pin expected_issuers.")
    if profile.provider == "microsoft":
        tenant = (profile.microsoft_tenant or "").strip().lower()
        if tenant in FORBIDDEN_MICROSOFT_TENANTS or not MICROSOFT_TENANT_GUID_RE.fullmatch(tenant):
            raise EnrolError(
                "invalid_microsoft_tenant",
                "Microsoft enrolment requires an exact Entra tenant GUID; "
                "common/organizations/consumers are forbidden.",
            )
        for url in (profile.authorize_url, profile.token_url, *profile.expected_issuers):
            parsed = urllib.parse.urlsplit(url)
            if _FORBIDDEN_MS_PATH_RE.search(parsed.path):
                raise EnrolError(
                    "invalid_microsoft_tenant",
                    f"Forbidden multi-tenant Microsoft endpoint or issuer: {url!r}.",
                )
            if tenant not in parsed.path.lower():
                raise EnrolError(
                    "invalid_microsoft_tenant",
                    "Microsoft authorize/token URLs and issuer must pin the exact tenant GUID.",
                )


def is_headless_environment(
    *,
    env: Mapping[str, str] | None = None,
    platform_name: str | None = None,
) -> bool:
    """Detect headless / non-browser environments where ``lop vault enroll`` MUST refuse."""

    environ = os.environ if env is None else env
    plat = sys.platform if platform_name is None else platform_name

    # The agent ``bash`` tool sets ``CI=1`` on every command to keep CLIs non-interactive,
    # so under its marker CI says nothing about this machine. The other checks still apply,
    # and the device still has to be activated in Console whoever started the command.
    if str(environ.get("CI", "")).strip().lower() in ("1", "true", "yes") and not in_agent_shell(
        environ
    ):
        return True
    browser_var = environ.get("BROWSER")
    if browser_var is not None and browser_var.strip().lower() in (
        "",
        "false",
        "/bin/false",
        "none",
    ):
        return True
    if (
        plat.startswith("linux")
        and not environ.get("DISPLAY")
        and not environ.get("WAYLAND_DISPLAY")
    ):
        return True
    return bool(
        (environ.get("SSH_CONNECTION") or environ.get("SSH_TTY"))
        and not (environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY"))
    )


def sanitize_device_label(raw: str | None) -> str:
    """Normalize and validate a device label (UTF-8 NFC, 1..160 B, ≤40 runes, no Cc/Cf/Zl/Zp)."""

    candidate = raw if raw is not None and raw.strip() else socket.gethostname()
    text = unicodedata.normalize("NFC", (candidate or "").strip())
    # Strip forbidden characters only when auto-defaulting from hostname; reject explicit bad input.
    if raw is None:
        text = "".join(
            ch for ch in text if unicodedata.category(ch) not in ("Cc", "Cf", "Zl", "Zp")
        ).strip()
        text = text[: wire.MAX_LABEL_RUNES]
        while len(text.encode("utf-8")) > wire.MAX_LABEL_BYTES:
            text = text[:-1]
        if not text:
            text = "Local Operator Device"
    if not text or len(text) > wire.MAX_LABEL_RUNES:
        raise EnrolError(
            "invalid_label",
            f"Device label must be between 1 and {wire.MAX_LABEL_RUNES} characters.",
        )
    if wire.has_forbidden_display_chars(text):
        raise EnrolError(
            "invalid_label",
            "Device label must not contain control or invisible format characters.",
        )
    if len(text.encode("utf-8")) > wire.MAX_LABEL_BYTES:
        raise EnrolError(
            "invalid_label",
            f"Device label exceeds maximum length ({wire.MAX_LABEL_BYTES} UTF-8 bytes).",
        )
    return text


def _inspect_id_token_claims(
    id_token: str,
    *,
    expected_nonce: str,
    profile: ProviderProfile,
) -> dict[str, Any]:
    """Client-side sanity check on OIDC ``id_token`` claims before HPKE sealing.

    The Unseal Authority performs full cryptographic JWKS signature verification
    after unsealing; this check catches provider misconfiguration, nonce
    mismatch, or forbidden Microsoft multi-tenant issuers before submitting.
    """

    token_bytes = id_token.encode("utf-8")
    if not 1 <= len(token_bytes) <= wire.MAX_ID_TOKEN_BYTES:
        raise EnrolError("invalid_id_token", "OIDC id_token length is outside permitted bounds.")
    parts = id_token.split(".")
    if len(parts) != 3 or not all(parts):
        raise EnrolError("invalid_id_token", "OIDC id_token is not a valid 3-segment JWS.")
    try:
        payload_bytes = crypto.b64url_decode_strict(parts[1])
        claims = json.loads(payload_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise EnrolError("invalid_id_token", "OIDC id_token payload could not be decoded.") from exc
    if not isinstance(claims, dict):
        raise EnrolError("invalid_id_token", "OIDC id_token payload must be a JSON object.")

    nonce = claims.get("nonce")
    if not isinstance(nonce, str) or not hmac.compare_digest(nonce, expected_nonce):
        raise EnrolError(
            "nonce_mismatch",
            "OIDC id_token nonce did not match the bound enrolment challenge.",
        )
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub.strip():
        raise EnrolError("invalid_id_token", "OIDC id_token is missing a non-empty sub claim.")
    aud = claims.get("aud")
    aud_ok = (isinstance(aud, str) and hmac.compare_digest(aud, profile.client_id)) or (
        isinstance(aud, list)
        and any(isinstance(a, str) and hmac.compare_digest(a, profile.client_id) for a in aud)
    )
    if not aud_ok:
        raise EnrolError(
            "audience_mismatch",
            "OIDC id_token aud claim did not match the expected native client_id.",
        )
    issuer = claims.get("iss")
    if not isinstance(issuer, str) or issuer not in profile.expected_issuers:
        raise EnrolError(
            "issuer_mismatch",
            "OIDC id_token issuer did not match the pinned provider profile.",
        )
    if profile.provider == "microsoft":
        parsed_iss = urllib.parse.urlsplit(issuer)
        if _FORBIDDEN_MS_PATH_RE.search(parsed_iss.path):
            raise EnrolError(
                "invalid_microsoft_tenant",
                "OIDC id_token came from a forbidden Microsoft multi-tenant issuer.",
            )
        tid = claims.get("tid")
        if (
            not profile.microsoft_tenant
            or not isinstance(tid, str)
            or not tid.strip()
            or not hmac.compare_digest(tid.strip().lower(), profile.microsoft_tenant.lower())
        ):
            raise EnrolError(
                "issuer_mismatch",
                "OIDC id_token tid claim is missing or does not match the pinned Microsoft tenant.",
            )
    return claims


class _LoopbackHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer bound to 127.0.0.1 without reverse-DNS ``socket.getfqdn()``."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


class _LoopbackOAuthServer:
    """Ephemeral RFC 8252 loopback server bound strictly to ``127.0.0.1:0``."""

    def __init__(self, *, expected_state: str) -> None:
        self._expected_state = expected_state
        self._lock = threading.Lock()
        self._event = threading.Event()
        self.code: str | None = None
        self.error: str | None = None
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def _reply(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True

            def do_GET(self) -> None:
                expected_host = f"{LOOPBACK_HOST}:{parent.port}"
                host_header = (self.headers.get("Host") or "").strip()
                if not hmac.compare_digest(host_header, expected_host):
                    self._reply(
                        400,
                        b"<html><body>Enrolment callback rejected (invalid Host).</body></html>",
                    )
                    return

                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path != CALLBACK_PATH:
                    self._reply(404, b"<html><body>Not found.</body></html>")
                    return

                query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                if any(len(vals) != 1 for vals in query.values()):
                    # Reject duplicate query parameters without aborting an active login (S-6).
                    self._reply(
                        400,
                        b"<html><body>Enrolment callback rejected "
                        b"(duplicate params).</body></html>",
                    )
                    return

                state_param = query.get("state", [None])[0]
                if not isinstance(state_param, str) or not hmac.compare_digest(
                    state_param, parent._expected_state
                ):
                    # Ignore stray/spoofed probes: reply 400 without setting error or waking waiter.
                    self._reply(
                        400,
                        b"<html><body>Enrolment callback rejected (state mismatch).</body></html>",
                    )
                    return

                err_param = query.get("error", [None])[0]
                code_param = query.get("code", [None])[0]
                should_signal = False
                with parent._lock:
                    if parent.code is not None or parent.error is not None:
                        status = 409
                        body = b"<html><body>Enrolment callback already completed.</body></html>"
                    elif err_param:
                        parent.error = f"oauth_error:{err_param}"
                        should_signal = True
                        status = 400
                        body = (
                            b"<html><body>Sign-in was cancelled or denied. "
                            b"You may close this tab.</body></html>"
                        )
                    elif not isinstance(code_param, str) or not code_param:
                        parent.error = "missing_code"
                        should_signal = True
                        status = 400
                        body = (
                            b"<html><body>Enrolment callback missing authorization code."
                            b"</body></html>"
                        )
                    else:
                        parent.code = code_param
                        should_signal = True
                        status = 200
                        body = (
                            b"<html><body>Sign-in received. "
                            b"Return to your terminal to finish Vault enrolment.</body></html>"
                        )
                self._reply(status, body)
                if should_signal:
                    parent._event.set()

            def log_message(self, format: str, *args: Any) -> None:
                # Never log query parameters (contains authorization code & state).
                return

        try:
            self._server = _LoopbackHTTPServer((LOOPBACK_HOST, 0), _Handler)
        except OSError as exc:
            raise EnrolError(
                "headless_unsupported",
                f"lop vault enroll could not bind loopback listener on {LOOPBACK_HOST}: {exc}",
            ) from exc
        self._server.block_on_close = True
        self._server.daemon_threads = False
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        self._thread.start()
        return f"http://{LOOPBACK_HOST}:{self.port}{CALLBACK_PATH}"

    def wait_for_code(self, *, timeout: float) -> str:
        if not self._event.wait(timeout=max(0.1, timeout)):
            raise EnrolError(
                "oauth_timeout", "Timed out waiting for OIDC browser sign-in callback."
            )
        with self._lock:
            err = self.error
            code = self.code
        if err is not None:
            raise EnrolError("oauth_callback_failed", f"OIDC browser sign-in failed ({err}).")
        if not code:
            raise EnrolError(
                "oauth_callback_failed", "OIDC callback did not return an authorization code."
            )
        return code

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def _fetch_google_client_secret(client: VaultClient, *, client_id: str) -> str:
    """Google's installed-app client secret, from Radient, for this process's memory only.

    Google refuses a Desktop client's code exchange without it, even with PKCE. It is not
    an authority (a code still needs the PKCE verifier, and the nonce binds the token to
    this device's key), but it is kept out of the source, errors, logs and disk. The
    client id stays pinned here: an answer for another client is refused, so the server
    cannot redirect the sign-in.
    """

    from local_operator.clients._http import APIError

    remedy = "Try again later."
    try:
        served_id, secret = client.agent_enrol_google_config()
    except APIError as exc:
        if exc.status_code == 404:
            reason = "Radient does not offer Google sign-in for Vault devices yet."
        elif exc.status_code == 401:
            reason = "Radient did not accept your sign-in."
            remedy = "Run `lop login radient`, then try again."
        elif exc.status_code == 200:
            reason = "Radient returned Google sign-in settings that lop cannot use."
        else:
            reason = "Could not get the Google sign-in settings from Radient."
    else:
        if hmac.compare_digest(served_id.encode("utf-8"), client_id.encode("utf-8")):
            return secret
        reason = "Radient returned Google sign-in settings that lop cannot use."
    raise EnrolError("enrol_config_unavailable", f"{reason} No browser was opened. {remedy}")


def _token_error_code(resp: Any) -> str | None:
    """The RFC 6749 §5.2 ``error`` code of a failed exchange, or ``None`` if not one."""

    try:
        payload = resp.json()
    except ValueError:
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    return error if isinstance(error, str) and error in _TOKEN_ERROR_CODES else None


def _exchange_code_for_id_token(
    *,
    profile: ProviderProfile,
    code: str,
    redirect_uri: str,
    code_verifier: str,
    client_secret: str | None = None,
    http_request: Callable[..., Any] | None = None,
) -> str:
    """Redeem RFC 7636 PKCE authorization code directly at the OIDC provider token endpoint."""

    import requests

    form = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "client_id": profile.client_id,
        "code_verifier": code_verifier,
    }
    # Google only: Entra rejects a secret from a public native client.
    if profile.provider == "google" and client_secret is not None:
        form["client_secret"] = client_secret

    req_fn = http_request or requests.request
    try:
        resp = req_fn(
            "POST",
            profile.token_url,
            data=form,
            headers={"Accept": "application/json"},
            allow_redirects=False,
            timeout=30.0,
        )
    except Exception:  # noqa: BLE001 - never chain code/verifier in tracebacks
        raise EnrolError(
            "token_exchange_failed",
            f"Could not reach {profile.provider} OIDC token endpoint.",
        ) from None

    status = int(getattr(resp, "status_code", 0) or 0)
    if 300 <= status < 400:
        raise EnrolError(
            "token_exchange_failed",
            f"{profile.provider} OIDC token endpoint returned an unexpected redirect.",
        )
    if status != 200:
        error = _token_error_code(resp)
        detail = f"HTTP {status}, {error}" if error else f"HTTP {status}"
        raise EnrolError(
            "token_exchange_failed",
            f"{profile.provider} OIDC token exchange failed ({detail}).",
        )
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise EnrolError("token_exchange_failed", "OIDC token endpoint returned non-JSON response.")
    id_token = payload.get("id_token")
    if not isinstance(id_token, str) or not id_token.strip():
        raise EnrolError(
            "token_exchange_failed", "OIDC token response did not contain an id_token."
        )
    return id_token


def enroll_device(
    config_dir: Path,
    *,
    client: VaultClient,
    provider_profile: ProviderProfile,
    label: str | None = None,
    trust_anchor: trust.TrustAnchor | None = None,
    browser_opener: Callable[[str], bool] | None = None,
    headless_check: Callable[[], bool] = is_headless_environment,
    oidc_http_request: Callable[..., Any] | None = None,
    clock: Callable[[], float] = time.time,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    oauth_timeout: float = DEFAULT_OAUTH_TIMEOUT_SECONDS,
    activation_timeout: float = DEFAULT_ACTIVATION_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    on_pending: Callable[[str, str, str, str], None] | None = None,
    seed_override: bytes | None = None,
    lop_nonce_override: bytes | None = None,
    pending: PendingEnrollment | None = None,
) -> EnrolResult:
    """Run the complete Agent Delegate v2.1 device enrolment ceremony.

    ``pending`` continues an earlier intake: no new key, sign-in or submission.

    Test/fixture DI parameters (``trust_anchor``, ``provider_profile``,
    ``browser_opener``, ``headless_check``, ``oidc_http_request``,
    ``seed_override``, ``lop_nonce_override``) are Python-only constructor/call
    injections and are NEVER exposed via CLI flags or environment variables.
    """

    config_dir = Path(config_dir)
    if headless_check():
        raise EnrolError(
            "headless_unsupported",
            "lop vault enroll requires a local browser and loopback listener (127.0.0.1) "
            "and cannot run in a headless or non-browser environment.",
        )

    validate_provider_profile(provider_profile)
    clean_label = sanitize_device_label(label)

    try:
        anchor = trust_anchor if trust_anchor is not None else trust.TrustAnchor.default()
    except trust.TrustError as exc:
        raise EnrolError(exc.code, str(exc)) from None

    # 1. Fetch and verify root-signed bootstrap bundle (including signed enrolment beacon)
    #    BEFORE generating keys or opening the browser.
    try:
        raw_bootstrap = client.agent_bootstrap()
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", None) or "bootstrap_unavailable"
        raise EnrolError(
            str(code), f"Could not fetch Vault v2.1 trust bootstrap ({code})."
        ) from None

    try:
        bootstrap = anchor.verify_bootstrap(
            raw_bootstrap,
            config_dir=config_dir,
            now=clock(),
            require_beacon=True,
            required_purposes=(
                "enrol-beacon",
                "enrol-recipient",
                "intake-receipt",
                "endpoint-receipt",
            ),
        )
    except trust.TrustError as exc:
        raise EnrolError(exc.code, str(exc)) from None

    resumed = pending is not None
    if pending is None:
        pending = _sign_in_and_submit(
            config_dir,
            client=client,
            provider_profile=provider_profile,
            anchor=anchor,
            bootstrap=bootstrap,
            clean_label=clean_label,
            browser_opener=browser_opener,
            oidc_http_request=oidc_http_request,
            clock=clock,
            oauth_timeout=oauth_timeout,
            seed_override=seed_override,
            lop_nonce_override=lop_nonce_override,
        )
    return _await_activation(
        config_dir,
        client=client,
        anchor=anchor,
        bootstrap=bootstrap,
        pending=pending,
        resumed=resumed,
        clock=clock,
        monotonic=monotonic,
        sleep=sleep,
        activation_timeout=activation_timeout,
        poll_interval=poll_interval,
        on_pending=on_pending,
    )


def _sign_in_and_submit(
    config_dir: Path,
    *,
    client: VaultClient,
    provider_profile: ProviderProfile,
    anchor: trust.TrustAnchor,
    bootstrap: trust.VerifiedBootstrap,
    clean_label: str,
    browser_opener: Callable[[str], bool] | None,
    oidc_http_request: Callable[..., Any] | None,
    clock: Callable[[], float],
    oauth_timeout: float,
    seed_override: bytes | None,
    lop_nonce_override: bytes | None,
) -> PendingEnrollment:
    """Steps 2-5: a fresh key, the person's sign-in, and one accepted intake kept on disk."""

    claimed_hint = eligibility.read_claimed_bridge_hint(config_dir)
    assert bootstrap.beacon is not None
    beacon = bootstrap.beacon
    if provider_profile.profile_id not in beacon.provider_profiles:
        raise EnrolError(
            "unsupported_profile",
            f"Provider profile {provider_profile.profile_id!r} is not permitted by the "
            "signed enrolment beacon.",
        )
    enrol_cert = bootstrap.cert_for("enrol-recipient")

    # Before the browser: without it Google refuses the exchange after a completed sign-in.
    client_secret: str | None = None
    if provider_profile.provider == "google":
        client_secret = _fetch_google_client_secret(client, client_id=provider_profile.client_id)

    # 2. Mint fresh Ed25519 keypair + 16-byte device nonce; derive ch_id & OIDC nonce.
    seed = bytes(seed_override) if seed_override is not None else os.urandom(32)
    if len(seed) != 32:
        raise EnrolError("invalid_seed", "Device Ed25519 seed must be 32 bytes.")
    lop_nonce16 = bytes(lop_nonce_override) if lop_nonce_override is not None else os.urandom(16)
    if len(lop_nonce16) != 16:
        raise EnrolError("invalid_nonce", "Enrolment nonce must be 16 bytes.")

    pk32 = keys.public_key_from_seed(seed)
    fingerprint = wire.key_fingerprint(pk32)
    ch_id = wire.enrol_challenge_id(
        beacon_digest=beacon.beacon_digest,
        pk32=pk32,
        lop_nonce16=lop_nonce16,
    )
    oidc_nonce = wire.enrol_oidc_nonce(ch_id=ch_id, pk32=pk32)

    # 3. Interactive RFC 8252 loopback (127.0.0.1:<ephemeral>) + RFC 7636 PKCE (S256),
    #    requesting scope=openid ONLY.
    verifier, challenge = create_pkce_pair()
    state = crypto.b64url_encode(secrets.token_bytes(32))
    loopback = _LoopbackOAuthServer(expected_state=state)
    redirect_uri = loopback.start()
    try:
        auth_query = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": provider_profile.client_id,
                "redirect_uri": redirect_uri,
                "scope": "openid",
                "state": state,
                "nonce": oidc_nonce,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        auth_url = f"{provider_profile.authorize_url}?{auth_query}"
        opener = browser_opener
        if opener is None:
            import webbrowser

            opener = webbrowser.open
        try:
            opened = bool(opener(auth_url))
        except Exception:  # noqa: BLE001
            opened = False
        if not opened:
            raise EnrolError(
                "headless_unsupported",
                "lop vault enroll could not open a local browser; headless or manual code "
                "entry is not supported.",
            )
        auth_code = loopback.wait_for_code(timeout=oauth_timeout)
    finally:
        loopback.close()

    # 4. Exchange code directly at OIDC provider and validate nonce/issuer locally.
    id_token = _exchange_code_for_id_token(
        profile=provider_profile,
        code=auth_code,
        redirect_uri=redirect_uri,
        code_verifier=verifier,
        client_secret=client_secret,
        http_request=oidc_http_request,
    )
    _inspect_id_token_claims(id_token, expected_nonce=oidc_nonce, profile=provider_profile)

    # 5. Re-verify bootstrap/cert/beacon validity at seal time (zero grace, MAJOR-1),
    #    then HPKE-seal enrol_inner to certified enrol-recipient + outer Ed25519 signature.
    ts_submit = int(clock())
    try:
        bootstrap.check_valid_at(ts_submit, cert=enrol_cert, check_beacon=True)
    except trust.TrustError as exc:
        raise EnrolError(exc.code, str(exc)) from None
    ctx = wire.ctx_enrol(
        beacon_digest=beacon.beacon_digest,
        ch_id=ch_id,
        pk32=pk32,
        recipient_kid=enrol_cert.kid,
        krl_epoch=bootstrap.krl.krl_epoch,
        floor_serial=bootstrap.floor.serial,
        generation=beacon.generation,
        beacon_not_after=beacon.valid_until,
    )
    info = wire.info_enrol(ctx)
    inner = wire.encode_enrol_inner(
        id_token=id_token,
        pk32=pk32,
        label=clean_label,
        hint=claimed_hint,
        beacon_seq=beacon.beacon_seq,
        beacon_digest=beacon.beacon_digest,
        lop_nonce16=lop_nonce16,
        profile_id=provider_profile.profile_id,
    )
    sealed = crypto.hpke_seal(inner, enrol_cert.pk_bytes, info=info)
    sig_msg = wire.enrol_submit_sig_message(ctx=ctx, sealed=sealed, ts_unix=ts_submit)
    sig = keys.sign_proof(seed, sig_msg)
    submit_payload = {
        "ch": crypto.b64url_encode(ch_id),
        "beacon_seq": beacon.beacon_seq,
        "pk": crypto.b64url_encode(pk32),
        "kid": enrol_cert.kid,
        "krl_epoch": bootstrap.krl.krl_epoch,
        "floor_serial": bootstrap.floor.serial,
        "ts": ts_submit,
        "sealed": crypto.b64url_encode(sealed),
        "sig": sig,
    }
    wire_bytes = len(json.dumps(submit_payload, separators=(",", ":")).encode("utf-8"))
    if wire_bytes > wire.MAX_ENROL_SUBMIT_REQUEST_BYTES:
        raise EnrolError(
            "payload_too_large",
            f"Enrolment request ({wire_bytes} B) exceeds "
            f"{wire.MAX_ENROL_SUBMIT_REQUEST_BYTES} B cap.",
        )

    try:
        raw_intake = client.agent_enrol_submit(submit_payload, extra_secrets=[id_token])
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", None) or "enrol_submit_failed"
        raise EnrolError(str(code), f"Vault rejected enrolment submission ({code}).") from None

    try:
        intake_receipt = anchor.verify_intake_receipt(
            raw_intake,
            bootstrap=bootstrap,
            expected_ch_id=ch_id,
            expected_pk32=pk32,
            config_dir=config_dir,
            now=clock(),
        )
    except trust.TrustError as exc:
        raise EnrolError(exc.code, str(exc)) from None

    if intake_receipt.state != "pending":
        raise EnrolError(
            "unexpected_intake_state",
            f"Expected pending intake state, got {intake_receipt.state!r}.",
        )

    pending = PendingEnrollment(
        intake_id=intake_receipt.intake_id,
        key_fingerprint=fingerprint,
        ch_id=crypto.b64url_encode(ch_id),
        label=clean_label,
        hint=claimed_hint,
        expires_at=intake_receipt.exp_unix,
    )
    _remember_pending(config_dir, pending, seed)
    return pending


def _await_activation(
    config_dir: Path,
    *,
    client: VaultClient,
    anchor: trust.TrustAnchor,
    bootstrap: trust.VerifiedBootstrap,
    pending: PendingEnrollment,
    resumed: bool,
    clock: Callable[[], float],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
    activation_timeout: float,
    poll_interval: float,
    on_pending: Callable[[str, str, str, str], None] | None,
) -> EnrolResult:
    """Wait for the person to activate ``pending``, then store the device.

    A timeout, an interrupt or an outage leaves ``pending`` in place: the person may
    still press Activate, and the next run must be able to collect that device.
    """

    seed = keys.load_seed(pending.intake_id, config_dir)
    if seed is None:
        raise EnrolError("invalid_seed", "The key for this enrolment is gone; run it again.")
    pk32 = keys.public_key_from_seed(seed)

    def announce() -> None:
        if on_pending is not None:
            on_pending(pending.intake_id, pending.key_fingerprint, pending.label, pending.hint)

    # A continued intake may be active already, and its link is dead once it is: ask first.
    announced = not resumed
    if announced:
        announce()

    active_bootstrap = bootstrap
    deadline = monotonic() + max(0.0, activation_timeout)
    poll_errors = 0

    while True:
        ts_poll = int(clock())
        poll_sig = keys.sign_proof(
            seed,
            wire.enrol_status_req_sig_message(
                intake_id=pending.intake_id,
                pk32=pk32,
                ts_unix=ts_poll,
            ),
        )
        poll_payload = {
            "intake_id": pending.intake_id,
            "pk": crypto.b64url_encode(pk32),
            "ts": ts_poll,
            "sig": poll_sig,
        }
        try:
            status_body = client.agent_enrol_status(poll_payload)
            poll_errors = 0
        except Exception as exc:  # noqa: BLE001
            http_status = getattr(exc, "status_code", None)
            err_code = getattr(exc, "code", None)
            if http_status in (401, 403, 404, 409) or err_code in (
                "endpoint_limit",
                "endpoint_revoked",
                "floor_unavailable",
            ):
                raise EnrolRefused(
                    str(err_code or f"http_{http_status}"),
                    f"Vault enrolment status refused ({err_code or http_status}).",
                ) from None
            poll_errors += 1
            if poll_errors >= MAX_POLL_ERRORS:
                raise EnrolError(
                    "enrol_status_unavailable",
                    "Could not poll Vault enrolment status; try again later.",
                ) from None
            if monotonic() >= deadline:
                raise EnrolError("enrol_timed_out", "Timed out waiting for Console activation.")
            sleep(poll_interval)
            continue

        if isinstance(status_body.get("bootstrap"), Mapping):
            try:
                active_bootstrap = anchor.verify_bootstrap(
                    status_body["bootstrap"],
                    config_dir=config_dir,
                    now=clock(),
                )
            except trust.TrustError as exc:
                raise EnrolError(exc.code, str(exc)) from None

        enrol_state = status_body.get("status")
        receipt_raw = status_body.get("receipt")

        if enrol_state == "active":
            if not isinstance(receipt_raw, Mapping):
                raise EnrolError(
                    "missing_endpoint_receipt",
                    "Active enrolment response missing Authority-signed endpoint_receipt.",
                )
            try:
                ep_receipt = anchor.verify_endpoint_receipt(
                    receipt_raw,
                    bootstrap=active_bootstrap,
                    expected_pk32=pk32,
                    config_dir=config_dir,
                    now=clock(),
                )
            except trust.TrustError as exc:
                raise EnrolError(exc.code, str(exc)) from None
            if ep_receipt.state != "active":
                raise EnrolError(
                    "unexpected_endpoint_state",
                    f"Expected active endpoint_receipt, got {ep_receipt.state!r}.",
                )
            # A run stopped between here and the enrolment record already stored it.
            if keys.load_seed(ep_receipt.eid, config_dir) != seed:
                keys.store_seed(ep_receipt.eid, seed, config_dir)
            eligibility.set_local_stop(config_dir, False)
            enrollment = eligibility.Enrollment(
                eid=ep_receipt.eid,
                tenant_id=ep_receipt.tenant,
                ae=ep_receipt.ae,
                row_rev=ep_receipt.row_rev,
                tm_inc=ep_receipt.tm_inc,
                generation=ep_receipt.generation,
                key_fingerprint=pending.key_fingerprint,
                state=ep_receipt.state,
                label=pending.label,
                claimed_bridge_hint=pending.hint,
                authority_time=ep_receipt.authority_time,
                krl_epoch=ep_receipt.krl_epoch,
                floor_serial=ep_receipt.floor_serial,
            )
            eligibility.write_enrollment(config_dir, enrollment)
            # Invalidate any pre-enrolment closed eligibility.json so the newly
            # enrolled Gen 2 endpoint is not masked for 6 hours (MAJOR-3).
            eligibility.clear_eligibility(config_dir)
            forget_pending(config_dir, pending)
            return EnrolResult(
                enrollment=enrollment,
                intake_id=pending.intake_id,
                receipt=ep_receipt,
            )

        if enrol_state in ("cancelled", "expired"):
            forget_pending(config_dir, pending)
            raise EnrolError(
                f"enrol_{enrol_state}",
                f"Device enrolment was {enrol_state} before activation.",
            )

        if enrol_state != "pending":
            raise EnrolError(
                "protocol_error",
                f"Unexpected enrolment status {enrol_state!r}.",
            )

        if isinstance(receipt_raw, Mapping):
            try:
                anchor.verify_intake_receipt(
                    receipt_raw,
                    bootstrap=active_bootstrap,
                    expected_ch_id=crypto.b64url_decode_strict(pending.ch_id),
                    expected_pk32=pk32,
                    config_dir=config_dir,
                    now=clock(),
                )
            except trust.TrustError as exc:
                raise EnrolError(exc.code, str(exc)) from None

        if not announced:
            announced = True
            announce()
        if monotonic() >= deadline or int(clock()) >= pending.expires_at:
            raise EnrolError(
                "enrol_timed_out",
                "Timed out waiting for activation in the Radient Console.",
            )
        sleep(poll_interval)
