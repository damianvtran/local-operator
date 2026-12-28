"""The ONE signing entry point for operator authority (issue #1310, revision 2).

WHAT THIS IS FOR. A console that did not spawn the runtime behind a session — an
attached pane, the desktop app for a session its backend did not start, the CLI
for a background-started run, the phone's relay (stage D) — may still loosen that
session's gate. It does so by signing a per-action challenge with the operator
key, and the boundary is not the CALLER'S IDENTITY: it is that only a human can
answer the OS prompt the signature requires.

    lop operator sign --challenge <hex> --purpose loosen --session <id>

WHY ONE ENTRY POINT RATHER THAN A LIBRARY EACH SURFACE CALLS. The prompt-copy
rule ("name the session and the effect"), the single-use challenge rule and the
once-per-action rule all have to hold identically for the TUI's attached pane,
the desktop backend and the CLI — and each of those is a different process with
its own idea of what it is doing. One function, with the copy built from the
purpose it was given, is the only shape in which they cannot drift.

TOUCH ID PRESENCE WINDOW (macOS Secure Enclave anchors with `presence` enrolled).
`sign_challenge` for `approve`/`loosen`/non-site `decide` on a configured window
(`operator.presence_window_s`, default 900 s, hard ceiling 900 s, `0` disables)
signs an anchor-bound `WindowGrant` ONCE with the main `UserPresence` key (one
Touch ID sheet) and then signs each request's `(action, session_id, request_id,
challenge)` message with a dedicated NON-presence Secure Enclave window key
(`WINDOW_APPLICATION_TAG`). The window is FIXED per grant — use never slides it —
and a config change to `0` disables warm acceptance on the next check. Phone
pairing (`issue_device_cert`), credential/refresh signing, phone ask-answer
proofs and site-card `decide` proofs never touch this path; they stay on the
main presence-gated key every time. Held-message release — single Deliver/
Discard and bulk batches alike — opts in explicitly via `ensure_window_grant` /
`sign_windowed_message(purpose="decide")`, which also carries the `WindowGrant`
so connectors verify deferred consumption inside the grant's lifetime. Single
release keeps its unchanged main-key v1 row (plain `load_signer` +
`sign_message`) wherever no window exists (`window_s=0`, non-SE, `file-only`,
non-darwin) or an older live connector cannot read a `batch-v1:` proof yet.

IN-PROCESS USE IS ALLOWED, AND IS NOT A HOLE. The TUI and the desktop backend
call this directly instead of shelling out to the CLI. That is safe for exactly
one reason: the presence enforcement is in the OS call (``SecKeyCreateSignature``
on a ``kSecAccessControlUserPresence`` key, or CNG's ``NCRYPT_UI_POLICY``), so an
in-process caller gets the same prompt a subprocess would. What the subprocess
form adds is a process boundary that can be *observed*; it adds nothing to the
boundary itself. The residual — a model's tool child CAN invoke this and raise a
prompt — is recorded in the design document rather than papered over: a prompt
can be spammed and misread, only a human can answer it.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from local_operator.operator import trust
from local_operator.operator.keychain import (
    FILE_ONLY,
    SECURE_ENCLAVE,
    KeyBackendError,
    KeyHandle,
    SecureEnclaveBackend,
    Signer,
    choose_backend,
)
from local_operator.operator.trust import (
    OperatorAnchor,
    anchor_path,
    is_presence_backend,
)
from local_operator.operator.verify import (
    ACTIONS,
    MAX_WINDOW_CERT_BYTES,
    PRESENCE_WINDOW_S,
    WindowGrant,
    decode_point,
    key_id_for,
    read_window_grant,
    signed_message,
    verify_window_grant,
    window_action_allowed,
)
from local_operator.operator.window_config import effective_config_window_s

logger = logging.getLogger(__name__)

#: Seconds of remaining grant lifetime below which a cached window grant is
#: refreshed (under a new main-key Touch ID gesture) rather than used warm. A warm
#: approval signs in well under a second; 30 s absorbs slow round-trips without
#: ever extending the grant's own fixed `not_after`.
WINDOW_REFRESH_MARGIN_S = 30

#: Hard per-call timeout on the NON-presence window key, in seconds. The window
#: key carries no UserPresence ACL, so a sign must finish in milliseconds; capping
#: the wait at 5 s guarantees a window-key call can never hang on an unobserved
#: sheet or a wedged helper — and on failure we fall back to the main key path.
WINDOW_SIGN_TIMEOUT_S = 5.0

#: Serialises cold window minting WITHIN one process (several sessions in one
#: TUI/desktop process share a loop/threadpool). Cross-process exclusion is
#: `fcntl.flock` on `presence-window.lock`. Always acquired in this order
#: (process lock, then file lock) so the pair cannot deadlock.
_WINDOW_PROCESS_LOCK = threading.Lock()

_NO_KEY_MESSAGE = (
    "no operator key on this machine — ask Local Operator to set up operator "
    "authority (one approval and one admin password prompt)"
)


@dataclass(frozen=True)
class Signature:
    """What a surface gets back: the signature, and which key produced it.

    ``key_id`` travels with it so the runtime can refuse a signature whose key
    does not match the anchor BEFORE it spends a verification on it, and so a
    refusal can name the key it did not recognise. ``window_cert`` is present ONLY
    when a Secure Enclave presence window key produced ``sig``: ``key_id`` then
    names that window key and ``window_cert`` carries the anchor-signed
    `WindowGrant` admitting it. Non-window callers get the exact legacy JSON
    shape (`{"sig", "key_id"}`).
    """

    sig: str
    key_id: str
    window_cert: str = ""

    def as_json(self) -> dict[str, str]:
        body = {"sig": self.sig, "key_id": self.key_id}
        if self.window_cert:
            body["window_cert"] = self.window_cert
        return body


def effect_copy(*, purpose: str, session_id: str, request_id: str = "") -> str:
    """The ONE sentence naming what a signature is about to authorise.

    Built here rather than at each call site because the point of it is that a
    person can tell what they are approving: the design's residual risk is a
    prompt that gets spammed and misread, and a prompt that does not say which
    session it unlocks is exactly the prompt that gets misread. The CLI prints
    this before signing; the TUI and desktop show it in their own confirmation.
    """
    target = session_id or "this session"
    if purpose == "approve":
        card = f" card {request_id}" if request_id else " the parked approval"
        return f"Authorise the operator key to APPROVE{card} in {target}"
    return f"Authorise the operator key to LOOSEN the approval gate of {target}"


def sign_message(signer: Signer, message: bytes, *, timeout: float | None = None) -> Signature:
    """Sign one message and return the wire form.

    Split from :func:`sign_challenge` so the message construction is not
    duplicated by a caller that already has the bytes — and so a test can sign a
    message the runtime did not mint, which is how the replay tests build their
    forged frames.

    ``timeout`` bounds the wait for the human gesture on a presence-gated key. It is
    the CALLER's bound and not the backend's: the key agent blocks in the OS call for as
    long as the sheet is up, so the only thing that can end the wait is the process that
    started it (``--timeout`` on ``lop operator sign``; the default lives in
    ``keyagent.SIGN_TIMEOUT_SECONDS``).
    """
    signature = signer.sign(message, timeout=timeout)
    return Signature(sig=signature.hex(), key_id=signer.handle.key_id)


def load_signer(*, config_root: Path, backend_name: str | None = None) -> Signer | None:
    """The operator's private key, or ``None`` when there is none to load.

    ``backend_name`` comes from the anchor (so a host whose key was created as
    ``secure-enclave`` does not silently look in the file fallback); ``None``
    asks the presence ladder, which is what ``lop operator init`` does before an
    anchor exists.
    """
    backend = choose_backend(backend_name or "auto", config_root=config_root)
    loader: Any = getattr(backend, "load", None)
    if loader is None:  # pragma: no cover — every backend defines ``load``
        return None
    return loader()


def resolve_backend_name(config_root: Path) -> str:
    """Which backend holds the private half, in the order the facts allow.

    1. an INSTALLED, root-owned anchor names it — the authoritative answer;
    2. otherwise the STAGED anchor does — a hint that lets
       ``lop operator init --backend file-only && lop operator sign`` work before
       the privileged install step;
    3. otherwise the host's presence ladder.
    """
    from local_operator.operator.trust import load_anchor, load_staged_anchor

    installed = load_anchor()
    if installed.usable and installed.anchor is not None:
        return installed.anchor.backend
    staged = load_staged_anchor(config_root)
    if staged is not None:
        return staged.backend
    return "auto"


def _clamp_explicit_window_s(window_s: object) -> int:
    """Clamp a caller-negotiated `window_s` (from an `operator_challenge` ack).

    Non-int / `bool` / negative values fail safe to `0` (main key per signature).
    The runtime's ack already applied its own anchor/config policy; a client that
    gets no `presence_window_s` from an older runtime passes `0` here and never
    mints a window grant against it.
    """
    if isinstance(window_s, bool) or not isinstance(window_s, int) or window_s < 0:
        return 0
    return min(window_s, PRESENCE_WINDOW_S)


def _window_se_anchor(
    *, config_root: Path, backend_name: str | None
) -> tuple[OperatorAnchor, str] | None:
    """`(anchor, resolved_backend)` when this host can run an SE presence window.

    Strictly `secure-enclave` with `anchor.presence is True` and a usable
    installed anchor on macOS. `file-only`, `cng-presence`, unusable/absent
    anchors, non-macOS hosts and any non-SE resolved backend all return `None`
    so the caller takes the unchanged main-key path.
    """
    if sys.platform != "darwin":
        return None
    loaded = trust.load_anchor()
    anchor = loaded.anchor if loaded.usable else None
    if anchor is None or anchor.backend != SECURE_ENCLAVE or anchor.presence is not True:
        return None
    resolved = backend_name or resolve_backend_name(config_root)
    if resolved != SECURE_ENCLAVE:
        return None
    return anchor, resolved


def _ensure_window_key() -> KeyHandle:
    """Ensure the SE non-presence window key exists (injection seam for tests/QA)."""
    return SecureEnclaveBackend().ensure_window_key()


def _window_signer(spki: bytes) -> Signer:
    """A signer for the SE non-presence window key (injection seam for tests/QA)."""
    return SecureEnclaveBackend().window_signer(spki, timeout=WINDOW_SIGN_TIMEOUT_S)


def _read_cached_window_token(cache_path: Path) -> str:
    """Read the cached `window_cert` string, or `""` on any read/shape problem."""
    try:
        with open(cache_path, "rb") as handle:
            raw = handle.read(MAX_WINDOW_CERT_BYTES + 256)
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return ""
    if not isinstance(doc, dict):
        return ""
    token = doc.get("window_cert")
    return token if isinstance(token, str) else ""


def _valid_warm_token(*, cache_path: Path, anchor_spki: bytes, effective_window_s: int) -> str:
    """A verified, unexpired cached grant with >= margin left, or `""`."""
    token = _read_cached_window_token(cache_path)
    if not token:
        return ""
    now = int(time.time())
    if (
        verify_window_grant(token, anchor_spki=anchor_spki, now=now, window_s=effective_window_s)
        is None
    ):
        return ""
    parsed = read_window_grant(token)
    if parsed is None or parsed[0].not_after - now < WINDOW_REFRESH_MARGIN_S:
        return ""
    return token


def _sign_with_window_key(wspki: bytes, message: bytes, token: str) -> Signature:
    signer = _window_signer(wspki)
    try:
        raw = signer.sign(message, timeout=WINDOW_SIGN_TIMEOUT_S)
    finally:
        signer.close()
    return Signature(sig=raw.hex(), key_id=key_id_for(wspki), window_cert=token)


def _try_warm_window(
    *,
    cache_path: Path,
    message: bytes,
    anchor: OperatorAnchor,
    effective_window_s: int,
) -> Signature | None:
    """Warm fast path: no lock, NO main-key touch. `None` falls through to cold."""
    token = _valid_warm_token(
        cache_path=cache_path, anchor_spki=anchor.spki, effective_window_s=effective_window_s
    )
    if not token:
        return None
    wspki = verify_window_grant(
        token, anchor_spki=anchor.spki, now=int(time.time()), window_s=effective_window_s
    )
    if wspki is None:
        return None
    try:
        return _sign_with_window_key(wspki, message, token)
    except KeyBackendError as exc:
        # A purged/lost window key (or a wedged helper) must never cost the user
        # their approval: fall through to a fresh main-key-gated cold mint.
        logger.debug("operator: warm window key could not sign, re-minting: %s", exc)
        return None


def window_prompt_notice(
    *,
    purpose: str,
    config_root: Path,
    request_id: str = "",
    window_s: int | None = None,
    backend_name: str | None = None,
) -> str:
    """Pre-gesture notice for a COLD window mint, or `""` when none is needed.

    `effect_copy` keeps its exact legacy format (callers and tests pin it); this
    companion line is emitted only when this call will ask for Touch ID AND mint
    a shared window grant, so the human knows one gesture covers other sessions'
    approvals on this Mac for up to the configured window — and never pairing.
    """
    effective_window_s = (
        effective_config_window_s(config_root)
        if window_s is None
        else _clamp_explicit_window_s(window_s)
    )
    if (
        effective_window_s <= 0
        or purpose not in ACTIONS
        or not window_action_allowed(purpose, request_id)
    ):
        return ""
    info = _window_se_anchor(config_root=config_root, backend_name=backend_name)
    if info is None:
        return ""
    anchor = info[0]
    cache_path = Path(config_root) / "operator" / "presence-window.json"
    if _valid_warm_token(
        cache_path=cache_path, anchor_spki=anchor.spki, effective_window_s=effective_window_s
    ):
        return ""
    span = (
        f"{effective_window_s // 60} minutes"
        if effective_window_s % 60 == 0
        else f"{effective_window_s} seconds"
    )
    subject = "Team Bridge decisions" if purpose == "decide" else "approvals"
    return (
        f"Effect: this Touch ID also authorises {subject} on this Mac for the next {span} "
        "(no further Touch ID prompts for these until then; phone pairing and headless site "
        "approvals still ask every time)."
    )


def _resolve_window_token(
    *,
    config_root: Path,
    anchor: OperatorAnchor,
    resolved_backend: str,
    effective_window_s: int,
    timeout: float | None,
    message: bytes | None,
) -> tuple[str, Signature | None]:
    """Shared warm/cold window token resolution behind both challenge and raw signing.

    Cold mint is single-flight across processes (`fcntl.flock`) and threads
    (`_WINDOW_PROCESS_LOCK`): only ONE process pays the main-key gesture and
    everyone else re-checks the cache INSIDE the lock and reuses its grant.

    When ``message`` is provided, warm hits sign it via ``_try_warm_window`` (so a
    purged/wedged non-presence window key falls through to cold mint inside the
    lock) and ``(token, Signature)`` is returned. When ``message`` is ``None``
    (``ensure_window_grant`` callers that read ``decided_at`` before signing),
    returns ``(token, None)`` on a validated warm token; caller signs later via
    ``sign_window_grant_message``.
    """
    # Windows/macOS POSIX ratchet scans ASTs without following caller guards:
    # refuse non-darwin explicitly before `import fcntl` (SE windows are macOS-only).
    if sys.platform != "darwin":
        raise KeyBackendError("operator approval presence window requires macOS Secure Enclave")
    import fcntl

    from local_operator.atomic_files import atomic_write_text

    operator_dir = Path(config_root) / "operator"
    cache_path = operator_dir / "presence-window.json"
    lock_path = operator_dir / "presence-window.lock"

    def warm_hit() -> tuple[str, Signature | None] | None:
        if message is not None:
            signed = _try_warm_window(
                cache_path=cache_path,
                message=message,
                anchor=anchor,
                effective_window_s=effective_window_s,
            )
            return (signed.window_cert, signed) if signed is not None else None
        token = _valid_warm_token(
            cache_path=cache_path,
            anchor_spki=anchor.spki,
            effective_window_s=effective_window_s,
        )
        return (token, None) if token else None

    hit = warm_hit()
    if hit is not None:
        return hit

    operator_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _WINDOW_PROCESS_LOCK:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            # Re-check INSIDE the lock before touching the main key: whichever
            # racer won the gesture wrote a grant we can use immediately.
            hit = warm_hit()
            if hit is not None:
                return hit

            w_handle = _ensure_window_key()
            wspki = w_handle.spki
            if not wspki or decode_point(wspki) is None:
                raise KeyBackendError("window key agent returned an invalid public point")
            now = int(time.time())
            grant = WindowGrant(
                # Derived from `anchor.spki` to match verify_window_grant's exact check.
                anchor_key_id=key_id_for(anchor.spki),
                spki=wspki,
                issued_at=now,
                not_after=now + effective_window_s,
            )
            # THE ONE TOUCH ID PROMPT: main UserPresence key signs ONLY the grant.
            # `_KeyagentSigner.sign` maps helper refusals/cancels/timeouts to
            # `KeyBackendError` with `.status`, identical to the legacy path.
            main_signer = load_signer(config_root=config_root, backend_name=resolved_backend)
            if main_signer is None:
                raise KeyBackendError(_NO_KEY_MESSAGE)
            try:
                grant_sig = main_signer.sign(grant.payload(), timeout=timeout)
            finally:
                main_signer.close()
            token = grant.encode(signature=grant_sig)

            envelope = json.dumps({"v": 1, "window_cert": token}, separators=(",", ":")) + "\n"
            try:
                atomic_write_text(cache_path, envelope, mode=0o600, fsync=True)
            except OSError as exc:
                # Cache persistence is best-effort across processes: we already
                # hold a valid freshly signed grant and must still authorise THIS
                # approval rather than discarding the gesture we just collected.
                logger.debug("operator: could not persist window grant cache: %s", exc)

            if message is not None:
                return token, _sign_with_window_key(wspki, message, token)
            return token, None
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _window_challenge_signature(
    *,
    message: bytes,
    config_root: Path,
    anchor: OperatorAnchor,
    resolved_backend: str,
    effective_window_s: int,
    timeout: float | None,
) -> Signature:
    """Sign `message` inside a fixed Touch ID window, minting it cold if needed."""

    _token, signed = _resolve_window_token(
        config_root=config_root,
        anchor=anchor,
        resolved_backend=resolved_backend,
        effective_window_s=effective_window_s,
        timeout=timeout,
        message=message,
    )
    if signed is None:
        raise KeyBackendError("window token resolution produced no signature")
    return signed


def sign_challenge(
    *,
    challenge: str,
    purpose: str,
    config_root: Path,
    session_id: str = "",
    request_id: str = "",
    backend_name: str | None = None,
    timeout: float | None = None,
    window_s: int | None = None,
) -> Signature:
    """Sign the runtime's challenge for one action. Prompts once per window.

    On a Secure Enclave `presence` anchor with a positive effective window
    (``window_s`` argument when negotiated via `operator_challenge` ack, else
    ``operator.presence_window_s`` from config), `approve`/`loosen`/non-site
    `decide` calls ride a fixed window up to `PRESENCE_WINDOW_S` (900 s) after one
    Touch ID gesture. Everything else (`window_s=0`, `file-only`, `cng-presence`,
    disallowed action) takes the unchanged main-key path, which prompts per call.

    Raises :class:`KeyBackendError` when there is no usable key or when the OS
    refuses the gesture — never a silent ``None``, because the surfaces that call
    it must be able to tell "the operator said no" from "there is no key here",
    and only the second one has a remedy the copy can name.

    ``timeout`` is how long the human gesture may take; on expiry the key agent is killed
    and the failure says nothing was signed, which is a different outcome from a
    dismissed sheet and is reported as such.
    """
    if purpose not in ACTIONS:
        raise KeyBackendError(f"unknown signing purpose {purpose!r}")
    if not challenge:
        raise KeyBackendError("no challenge to sign")
    effective_window_s = (
        effective_config_window_s(config_root)
        if window_s is None
        else _clamp_explicit_window_s(window_s)
    )
    message = signed_message(
        action=purpose,
        session_id=session_id,
        request_id=request_id,
        challenge=challenge,
    )
    if effective_window_s > 0 and window_action_allowed(purpose, request_id):
        info = _window_se_anchor(config_root=config_root, backend_name=backend_name)
        if info is not None:
            anchor, resolved_backend = info
            return _window_challenge_signature(
                message=message,
                config_root=config_root,
                anchor=anchor,
                resolved_backend=resolved_backend,
                effective_window_s=effective_window_s,
                timeout=timeout,
            )
    signer = load_signer(
        config_root=config_root,
        backend_name=backend_name or resolve_backend_name(config_root),
    )
    if signer is None:
        raise KeyBackendError(_NO_KEY_MESSAGE)
    try:
        return sign_message(signer, message, timeout=timeout)
    finally:
        signer.close()


def sign_windowed_message(
    *,
    message: bytes,
    config_root: Path,
    purpose: str = "decide",
    request_id: str = "",
    backend_name: str | None = None,
    timeout: float | None = None,
    window_s: int | None = None,
) -> Signature:
    """Sign arbitrary pre-framed ``message`` bytes inside the shared presence window.

    Unlike ``sign_challenge`` (which builds a runtime ``(action, session, request,
    challenge)`` frame), this signs caller-built domain-separated bytes — such as
    a Team Bridge batch release manifest — with the SAME non-presence window key
    and ``presence-window.json`` grant cache as session approvals, so one Touch ID
    gesture covers approvals and bulk hold decisions for up to 15 minutes.

    Only window-eligible purposes may ride the window: ``purpose`` must be in
    ``ACTIONS`` and pass ``window_action_allowed(purpose, request_id)`` (so site
    targets and unknown purposes are refused outright rather than silently
    falling back or smuggling a window signature). Outside a window (window_s=0,
    non-SE anchor, non-darwin, or ``file-only``), falls back to the exact main-key
    ``load_signer`` + ``sign_message`` path returning ``window_cert == ""``.
    Callers that choose a row format by window availability (single held-message
    release) probe :func:`window_signing_available` first so the fallback keeps
    its legacy format.

    ``Signature.window_cert`` non-empty tells the caller the returned ``sig`` is
    under ``key_id`` (the window key's id), delegated by the main anchor key via
    ``window_cert`` — a verifier MUST check the grant chain, not ``anchor.spki``
    directly, against ``key_id``.
    """
    if not message:
        raise KeyBackendError("no message to sign")
    if purpose not in ACTIONS or not window_action_allowed(purpose, request_id):
        raise KeyBackendError("message or purpose is not eligible for windowed signing")
    effective_window_s = (
        effective_config_window_s(config_root)
        if window_s is None
        else _clamp_explicit_window_s(window_s)
    )
    if effective_window_s > 0:
        info = _window_se_anchor(config_root=config_root, backend_name=backend_name)
        if info is not None:
            anchor, resolved_backend = info
            return _window_challenge_signature(
                message=message,
                config_root=config_root,
                anchor=anchor,
                resolved_backend=resolved_backend,
                effective_window_s=effective_window_s,
                timeout=timeout,
            )
    signer = load_signer(
        config_root=config_root,
        backend_name=backend_name or resolve_backend_name(config_root),
    )
    if signer is None:
        raise KeyBackendError(_NO_KEY_MESSAGE)
    try:
        return sign_message(signer, message, timeout=timeout)
    finally:
        signer.close()


def window_signing_available(*, config_root: Path, backend_name: str | None = None) -> bool:
    """Whether this host/config rides the shared presence window at all.

    A pure capability probe: never mints a grant, never loads a key backend and
    never prompts. True only where :func:`ensure_window_grant` /
    :func:`sign_windowed_message` would use the non-presence window key — macOS,
    a usable installed Secure Enclave ``presence`` anchor, and a positive
    effective ``operator.presence_window_s``. Callers whose output format depends
    on window availability (single held-message release) use this to keep their
    unchanged legacy main-key path and row format everywhere else.
    """
    if effective_config_window_s(config_root) <= 0:
        return False
    return _window_se_anchor(config_root=config_root, backend_name=backend_name) is not None


def ensure_window_grant(
    *,
    config_root: Path,
    purpose: str = "decide",
    request_id: str = "",
    backend_name: str | None = None,
    timeout: float | None = None,
    window_s: int | None = None,
) -> tuple[str, WindowGrant] | None:
    """Resolve (minting cold once if needed) the shared window grant WITHOUT signing caller data.

    Returns ``(window_cert_token, grant)`` on a Secure Enclave presence window,
    or ``None`` when this config/host signs each call with the main key directly
    (`window_s=0`, non-SE anchor, non-darwin, `file-only`) so the caller takes its
    main-key path with `window_cert=""`.

    Callers that embed a timestamp (`decided_at`) in the payload they are about to
    sign MUST call this BEFORE reading that timestamp: afterwards the grant is
    already fixed, so `grant.issued_at <= now <= grant.not_after` holds with zero
    clock-truncation slack and a concurrently warmed window from ANY surface
    (approvals, `bridge_decide`, Dismiss-all) is ridden instead of duplicated.

    Raises `KeyBackendError` for non-window-eligible purposes/targets (never
    falls back silently on disallowed purposes) or when cold mint's Touch ID
    gesture fails.
    """
    if purpose not in ACTIONS or not window_action_allowed(purpose, request_id):
        raise KeyBackendError("purpose is not eligible for windowed signing")
    effective_window_s = (
        effective_config_window_s(config_root)
        if window_s is None
        else _clamp_explicit_window_s(window_s)
    )
    if effective_window_s <= 0:
        return None
    info = _window_se_anchor(config_root=config_root, backend_name=backend_name)
    if info is None:
        return None
    anchor, resolved_backend = info
    token, _ = _resolve_window_token(
        config_root=config_root,
        anchor=anchor,
        resolved_backend=resolved_backend,
        effective_window_s=effective_window_s,
        timeout=timeout,
        message=None,
    )
    parsed = read_window_grant(token)
    if (
        parsed is None
        or verify_window_grant(
            token,
            anchor_spki=anchor.spki,
            now=int(time.time()),
            window_s=effective_window_s,
        )
        is None
    ):
        raise KeyBackendError("resolved window grant did not verify against the anchor")
    return token, parsed[0]


def sign_window_grant_message(*, message: bytes, token: str, grant: WindowGrant) -> Signature:
    """Sign ``message`` with the non-presence window key named by an already-resolved ``grant``.

    Never touches the main key and never raises a Touch ID prompt — callers that
    resolved ``(token, grant)`` via ``ensure_window_grant`` use this after reading
    ``decided_at`` so the timestamp is cryptographically inside the grant window.
    """
    if not message:
        raise KeyBackendError("no message to sign")
    return _sign_with_window_key(grant.spki, message, token)


def create_key(*, config_root: Path, preference: str = "auto") -> KeyHandle:
    """Create the operator's private key in the best store this host offers.

    Returns the handle so the caller can report the LEVEL it actually got: the
    difference between ``secure-enclave`` and ``file-only`` is the difference
    between a presence gate and none, and a setup step that did not say which one
    it achieved would be the exact overclaim the design forbids.
    """
    backend = choose_backend(preference, config_root=config_root)
    creator: Any = getattr(backend, "create", None)
    if creator is None:  # pragma: no cover — every backend defines ``create``
        raise KeyBackendError(f"backend {preference!r} cannot create a key")
    return creator()


def anchor_for_handle(handle: KeyHandle, *, label: str = "") -> OperatorAnchor:
    """The anchor a freshly created key warrants."""
    return OperatorAnchor(
        key_id=handle.key_id,
        spki=handle.spki,
        backend=handle.backend,
        presence=is_presence_backend(handle.backend),
        label=label,
        created_at=int(time.time()),
    )


def issue_device_cert(
    *,
    device_spki: bytes,
    device_id: str,
    label: str,
    signer: Signer,
    lifetime_s: int = 90 * 24 * 3600,
) -> str:
    """An operator-signed certificate for a device's public key (stage D's wire).

    Lives here rather than in the pairing code because the STATEMENT is the
    operator's and only the operator's key can make it: a device that could mint
    its own certificate would make the whole device tier decorative. The runtime
    side of the same format is :func:`local_operator.operator.verify.
    verify_device_cert`, so the two are pinned against each other by a test
    rather than by a reader's care.
    """
    from local_operator.operator.verify import DeviceCert

    now = int(time.time())
    if decode_point(device_spki) is None:
        raise KeyBackendError("a device certificate needs a P-256 device public key")
    cert = DeviceCert(
        device_id=device_id,
        spki=device_spki,
        label=label,
        issued_at=now,
        not_after=now + int(lifetime_s),
    )
    return cert.encode(signature=signer.sign(cert.payload()))


def describe_level(handle: KeyHandle, *, with_remedy: bool = True) -> str:
    """One line, for ``lop operator init``'s output, that does not overclaim.

    The presence branch names the protection class the ladder ACHIEVED (agent review
    round 1, R1-5). The ladder never settles for a weaker class, so which one it got is
    the difference between a key the OS will only use when the device has a passcode and
    one it will use whenever it is unlocked — a fact an operator deserves, and the one
    field of the helper's ``create`` reply that had no reader.

    ``with_remedy=False`` drops the file-only remedy for RECEIPT surfaces (remote
    onboarding slice (b), design round 1 D5): the darwin remedy names a terminal
    command, and §2.9's frozen rule bans one in a receipt row. The description half —
    the honest level itself — is exactly what those surfaces need.
    """
    if handle.presence:
        achieved = f" [{handle.rung}]" if handle.rung else ""
        return (
            f"{handle.backend}: every signature requires a human gesture "
            f"(the strong level){achieved}"
        )
    if handle.backend == FILE_ONLY:
        # WHERE THIS COPY USED TO MISDIRECT (design round 1, D2). "this host has no
        # presence store" and "use a host with a presence store" are false on the ONE
        # platform that prints them — macOS, whose presence store this PR exists to
        # reach. What is missing there is not the host's capability but THIS INSTALL's
        # ability to reach it, and the remedy is the reinstall the sibling copy already
        # names. "Pair a phone (stage D)" also leaked internal roadmap vocabulary into
        # user-facing output; "stage D" is how the design document numbers a milestone,
        # not something an operator can act on.
        #
        # AND WHERE THE REPLACEMENT MISDIRECTED EVERYWHERE ELSE (design round 2, D1).
        # "Run `lop operator init` after reinstalling for a presence-gated key" is true
        # on macOS and FALSE on the platform that prints this line most often: Linux has
        # no OS-mediated per-signature presence store and the Windows CNG tier is
        # unimplemented (§10), so there a reinstall installs the same file-only wheel and
        # `lop operator init` is the idempotent report that replaces nothing — the reader
        # is sent around a loop that cannot end. This is the failure class round 1 rated
        # MAJOR in D2 and D3 (copy that misstates what the HOST can do, and a named
        # remedy that cannot work); the platform split is what makes one line honest on
        # both, rather than trading one platform's falsehood for the other's.
        #
        # The cost sentence above is platform-independent and stays as it is. The remedy
        # is not: the reinstall route is named only where a presence store exists to
        # reach, and everywhere else the reader gets the one lever that works from a
        # file-only host — a paired phone authorises a session from another device, which
        # is the authority this readable file does not confer.
        remedy = (
            "Run `lop operator init` after reinstalling for a presence-gated key, "
            "or pair a phone."
            if sys.platform == "darwin"
            else "Pair a phone to authorise a session from another device."
        )
        description = (
            "file-only: the key is a 0600 file under your config dir, so ANY "
            "process running as you can sign for you. This is NOT a boundary — "
            "it is reported as a lower level rather than counted as protection."
        )
        return f"{description} {remedy}" if with_remedy else description
    return f"{handle.backend}: reported as-is; this build makes no claim about it"


def key_id_of(spki: bytes) -> str:
    """The identifier a frame's ``operator_key_id`` must carry for this key."""
    return key_id_for(spki)


def anchor_location() -> str:
    """Where the anchor must be installed for the runtime to trust it."""
    return str(anchor_path())
