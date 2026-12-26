"""Operator authority: the operator, or the operator's device, verified offline.

WHAT THIS PACKAGE REPLACES. The first revision of issue #1310 gave the loosening
authority to the process that SPAWNED the runtime. That closed the hole — a
same-uid tool child could read the session record, dial the loopback control
socket and set its own gate to ``auto`` — but it cost capability the operator will
not accept:

* the phone could never loosen in any session, because the relay's spawn path
  never passes ``--operator-fd``, so its capability was always ``None``;
* a pane attached to a runtime another process started could not loosen;
* the desktop app could loosen only for sessions its own backend spawned;
* a supervised ``lop exec --control`` run could be denied but not approved;
* a background-engaged run parked a card nobody could answer for up to 24 h.

The authority is therefore a fact about the OPERATOR or the OPERATOR'S DEVICE:

    an operator key (ES256) whose private half sits in the OS presence store, so
    every signature costs a human gesture, and whose public half is pinned in a
    ROOT-OWNED file the gated subject cannot substitute.

The seam, the class predicate, the op set, the typed refusal and the proof
machinery all stay exactly where they were; what changed is what "authorised"
means. See ``docs/design/approval-authority.md`` §2.1-§2.4.

    >>> operator_authority_level()          # 'operator-presence' | ...
    >>> load_anchor().usable                # is the pinned key readable?
    >>> sign_challenge(...)                 # the one signing entry point

HONESTY IS A FEATURE OF THIS PACKAGE. Nothing here claims a boundary it cannot
demonstrate: a host with no presence store reports ``file-only``, a host with no
anchor reports ``spawn-capability-only``, and a host whose anchor is not
root-owned reports that instead of trusting it. ``operator_authority_level()`` is
the single answer to "how strong is authority on this host", and it ABSORBS the
earlier per-host capability guarantee rather than sitting beside it — two
answers to one question is how one of them ends up stale.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from local_operator.harness.approval import operator_cap_guarantee
from local_operator.operator.keychain import (
    CNG_PRESENCE,
    FILE_ONLY,
    SECURE_ENCLAVE,
    KeyBackendError,
    KeyHandle,
    choose_backend,
    default_file_path,
)
from local_operator.operator.sign import (
    Signature,
    anchor_for_handle,
    create_key,
    sign_challenge,
)
from local_operator.operator.trust import (
    AnchorCache,
    AnchorLoad,
    OperatorAnchor,
    admission_enforced,
    anchor_bytes,
    anchor_dir,
    anchor_path,
    anchor_trio,
    format_install_commands,
    install_commands,
    is_presence_backend,
    load_anchor,
    load_local_anchor,
    load_staged_anchor,
    staging_path,
    statement_digest,
)
from local_operator.operator.verify import (
    ACTIONS,
    DeviceCert,
    key_id_for,
    signed_message,
    spki_fp,
    verify_device_cert,
    verify_signature,
)

logger = logging.getLogger(__name__)

#: The levels, as a closed set the seam and the copy both read.
#:
#: * ``operator-presence`` — a root-owned anchor whose private half costs a human
#:   gesture per signature. The level the design is arguing for.
#: * ``operator-file-only`` — a root-owned anchor whose private half is a 0600
#:   file: the anchor stands, but the PRESENCE claim does not, because any
#:   process running as the operator can sign without a gesture.
#: * ``anchor-unpinned`` — a file is installed where the anchor belongs and is
#:   not root-owned, so it is refused rather than trusted. Reported distinctly
#:   because it is either a mistake or an attack, and both need telling.
#: * ``spawn-capability-only`` — no anchor. The previous revision's model: only
#:   the process that spawned the runtime may loosen.
#: * ``unreported`` — the anchor could not be read at all.
LEVEL_OPERATOR_PRESENCE = "operator-presence"
LEVEL_OPERATOR_FILE_ONLY = "operator-file-only"
LEVEL_ANCHOR_UNPINNED = "anchor-unpinned"
LEVEL_SPAWN_ONLY = "spawn-capability-only"
LEVEL_UNREPORTED = "unreported"

#: Reported once per process, at the first runtime that asks (as the capability
#: guarantee was): the answer is a property of the host, and a daemon spawning
#: twenty runtimes must not write twenty identical lines into a bounded log.
_REPORTED = False


def authority_level_load(*, uid: int | str | None = None) -> tuple[str, AnchorLoad]:
    """The level plus the load that produced it, for callers that need the why."""
    loaded = load_anchor(uid)
    if loaded.exists and not loaded.root_owned:
        return LEVEL_ANCHOR_UNPINNED, loaded
    if not loaded.usable:
        return LEVEL_SPAWN_ONLY, loaded
    return (
        (
            LEVEL_OPERATOR_PRESENCE
            if loaded.anchor and loaded.anchor.presence
            else LEVEL_OPERATOR_FILE_ONLY
        ),
        loaded,
    )


def operator_authority_level(*, uid: int | str | None = None) -> str:
    """How strong THIS host's operator authority is. Absorbs the capability guarantee.

    The previous revision answered a narrower question — "does the OS stop a
    same-uid process from reading the spawn capability out of this process's
    memory?" (:func:`local_operator.harness.approval.operator_cap_guarantee`) —
    and the refusal copy and the record both quoted it. The question authority
    now turns on is bigger, because a loosening no longer requires that
    capability: it can also be a signature. This function is the ONE answer, and
    it folds the old one in rather than leaving a second, narrower level to be
    quoted out of context.

    Note what it does NOT do: it reads the anchor's own recorded backend rather
    than re-probing the OS. Probes drift from reality (a keychain that was
    available at init and is not at use time), and the anchor is the record of
    what was actually created — a mismatch surfaces as a failed signature and an
    honest refusal, not as an inflated level.
    """
    level, _ = authority_level_load(uid=uid)
    return level


def operator_authority_unusable() -> bool:
    """Whether THIS host has no usable anchor, for the copy that has to say so.

    The question is narrower than :func:`operator_authority_level` and exists for a
    different reader: the copy that names the remedies a refusal leaves has to know
    which of them can RUN here, and on a host whose anchor is absent, staged but not
    installed, or not root-owned, the answer is none of them — the one command that
    changes that is ``lop operator install`` (UX round 6, U1/U2).

    Read from the file rather than from a runtime's cached view on purpose: this is
    a property of the HOST, and the callers that need it (the report builders in
    ``session/runtime/serving`` and ``tui/app``) are not the runtime's admission
    seam and have no cached load of their own. It is called when a sentence is
    built — a typed command, never a frame — so the file read is not on any path a
    remote subject can make hot.
    """
    return not load_anchor().usable


def operator_authority_report(*, uid: int | str | None = None) -> dict[str, Any]:
    """The level with everything a report line needs, including the residual.

    ``capability_guarantee`` is the absorbed value: it answers the OLD question
    (same-uid memory reach), which still bounds how much the spawn path is worth
    on a host where its memory is readable. Keeping it visible here — rather than
    deleting it — is deliberate: a host can be ``operator-presence`` AND have a
    weak capability boundary, and a reader deserves both facts.

    ``device_admission`` REPORTS THE RULE rather than the level. Whether a paired
    phone counts only when the anchor LISTS it is independent of which key kind this
    machine has, and this field exists so the reporting surfaces state the rule
    rather than let the runtime's silence read as a boundary it does not have.
    ``False`` here means this anchor was written before the rule existed, so the
    migration guard is what admits its already-paired phones (see
    :func:`admission_enforced`) — the host's own truth, not an error, and not a
    switch an operator has to find.

    ``presence_enforced_by_os`` stays the MAIN operator key's OS backend fact
    (consumed by `authority_setup.py` for phone pairing reporting: pairing a
    phone always costs a main-key Touch ID gesture). ``presence_window_s`` and
    ``presence_window`` describe the APPROVAL Touch ID window separately: on a
    Secure Enclave `presence` anchor, how many seconds one Touch ID covers local
    approvals (`operator.presence_window_s`, default 900, `0` = per-signature).
    """
    level, loaded = authority_level_load(uid=uid)
    window_s = 0
    if (
        loaded.usable
        and loaded.anchor is not None
        and loaded.anchor.backend == SECURE_ENCLAVE
        and loaded.anchor.presence is True
    ):
        from local_operator.operator.window_config import effective_config_window_s

        window_s = effective_config_window_s()
    return {
        "level": level,
        "reason": loaded.reason,
        "anchor_path": str(loaded.path),
        "anchor_installed": loaded.exists,
        "anchor_root_owned": loaded.root_owned,
        "backend": loaded.anchor.backend if loaded.anchor else "",
        "presence": bool(loaded.anchor and loaded.anchor.presence),
        "key_id": loaded.anchor.key_id if loaded.anchor else "",
        "device_admission": bool(loaded.anchor and admission_enforced(loaded.anchor)),
        "capability_guarantee": operator_cap_guarantee(),
        "presence_enforced_by_os": bool(
            loaded.anchor and is_presence_backend(loaded.anchor.backend)
        ),
        "presence_window_s": window_s,
        "presence_window": window_s > 0,
    }


def report_operator_authority(*, uid: int | str | None = None) -> str:
    """Log the authority level once per process and return it."""
    global _REPORTED
    level = operator_authority_level(uid=uid)
    if not _REPORTED:
        _REPORTED = True
        report = operator_authority_report(uid=uid)
        logger.info(
            "operator authority: %s (anchor %s: %s; spawn-capability guarantee %s)",
            level,
            report["anchor_path"],
            report["reason"],
            report["capability_guarantee"],
        )
        if level == LEVEL_OPERATOR_FILE_ONLY:
            logger.warning(
                "operator authority: the anchor's private half is a 0600 FILE, so any "
                "process running as this user can sign for the operator — loosening is "
                "authorised but NOT presence-gated on this host"
            )
    return level


def reset_reported_for_tests() -> None:
    """Clear the once-per-process flag. Tests only."""
    global _REPORTED
    _REPORTED = False


def default_config_root() -> Path:
    """The operator's config root, for key material that is not the anchor."""
    from local_operator.paths import config_dir

    return config_dir()


def load_signer_for_anchor(anchor: OperatorAnchor, *, config_root: Path) -> Any:
    """Load the private half the ANCHOR names, not the one the ladder prefers.

    A host that installed a Secure Enclave key and later lost the enclave must
    fail to sign rather than quietly sign with a file key the anchor does not
    name: the signature would not verify, and the operator would be told "no key"
    at the moment when the true answer is "your key is not reachable".
    """
    backend = choose_backend(anchor.backend, config_root=config_root)
    signer = backend.load()
    if signer is None:
        raise KeyBackendError(
            f"the anchor names a {anchor.backend} key that is not reachable on this host"
        )
    return signer


__all__ = [
    "ACTIONS",
    "AnchorCache",
    "AnchorLoad",
    "CNG_PRESENCE",
    "DeviceCert",
    "FILE_ONLY",
    "KeyBackendError",
    "KeyHandle",
    "LEVEL_ANCHOR_UNPINNED",
    "LEVEL_OPERATOR_FILE_ONLY",
    "LEVEL_OPERATOR_PRESENCE",
    "LEVEL_SPAWN_ONLY",
    "LEVEL_UNREPORTED",
    "OperatorAnchor",
    "SECURE_ENCLAVE",
    "Signature",
    "anchor_bytes",
    "anchor_dir",
    "anchor_for_handle",
    "anchor_path",
    "anchor_trio",
    "authority_level_load",
    "create_key",
    "default_config_root",
    "default_file_path",
    "format_install_commands",
    "install_commands",
    "is_presence_backend",
    "key_id_for",
    "load_anchor",
    "load_local_anchor",
    "load_signer_for_anchor",
    "load_staged_anchor",
    "operator_authority_level",
    "operator_authority_report",
    "report_operator_authority",
    "reset_reported_for_tests",
    "sign_challenge",
    "signed_message",
    "spki_fp",
    "staging_path",
    "statement_digest",
    "verify_device_cert",
    "verify_signature",
]
