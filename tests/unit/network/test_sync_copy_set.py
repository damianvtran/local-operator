"""WHAT A SESSION DIRECTORY MAY HOLD, enumerated from the modules that write it.

THE TEST THE LAST DATA-LOSS BUG ARGUED FOR (review round 1, B-M2). ``scratchpad/``
and ``created_at.json`` were in neither the copy set nor the exclusion list, so a
move did not carry them and then deleted the source directory they were in: on the
operator's workstation that is 3,017 scratchpads and 10,840 birth-time sidecars, and
neither was recoverable. A copy set written as a list of files cannot notice a file
type nobody told it about, so the two guards here invert the question:

* :func:`test_every_path_shaped_constant_is_classified_or_declared` DERIVES the
  candidate set from the source (every module-level path-shaped name constant under
  ``local_operator/``, as ``test_reason_surfaces.py`` derives its renderers), so a new
  sidecar lands in this test the moment its CONSTANT exists, wherever it is declared. The
  claim that the earlier version did this was false — it imported a hand-written list, and
  the reviewer's new constant in ``resume.py`` left it green (review round 2, MAJOR 1);
* :func:`test_every_entry_type_this_product_writes_is_copied_or_excluded` IMPORTS
  each name from the module that owns it, so a TYPO in a literal is caught, and the
  failure says "add it to one list or the other, with a reason";
* :func:`test_a_directory_of_every_entry_type_round_trips` builds a directory
  holding ONE of every such entry and copies it for real, then asserts every
  classified entry either arrived byte-identical or did NOT arrive and is named in
  ``EXCLUDED_ENTRIES`` — which is what makes ``scratchpad/`` (a tree) and
  ``created_at.json`` (a file) both covered by one property rather than by two
  hand-written assertions;
* and ``sync.assert_complete`` is what makes the answer FAIL CLOSED in the product
  when the copy set is behind: a move refuses rather than deleting what it did not
  copy, so the next unlisted entry type is a refusal with a sentence, not another
  silent loss.

NOTHING HERE IS A GUESS ABOUT THE MISSING NAMES: the list below is measured, and
the comment on each entry says where the measurement comes from.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from local_operator.network import sync
from local_operator.session import compression, subagent_ledger

# ---------------------------------------------------------------------------
# The entry types, imported from their owners
# ---------------------------------------------------------------------------


def _entry_owners() -> dict[str, str]:
    """``name -> the module that owns it`` for every entry a session may hold.

    Imported rather than spelled, deliberately: this is the list that has to grow
    when the product grows, and an import makes that automatic where a literal
    would not. The trees are included as directory names.
    """
    from local_operator.browser_bridge.resources import RESOURCE_NAME
    from local_operator.fork import FORK_BOUNDARY_NAME
    from local_operator.memory import SESSION_EXPORT_NAME
    from local_operator.monitors.arm import MONITOR_LOCK_NAME
    from local_operator.notifications.authority import GRANT_NAME
    from local_operator.profile_scope import PROFILE_BACKUPS_DIRNAME
    from local_operator.resume import (
        ATTACHMENT_SIDECAR_NAME,
        ORIGIN_CACHE_NAME,
        ORIGIN_NAME,
        TITLE_SIDECAR_NAME,
    )
    from local_operator.scratchpad import SCRATCHPAD_DIRNAME
    from local_operator.session.approval_policy import OVERRIDE_FILENAME
    from local_operator.session.auto_tag import AUTO_TAG_FILENAME
    from local_operator.session.channel_spend import PENDING_SIDECAR_NAME
    from local_operator.session.creation import CREATED_AT_NAME, CWD_RECORD_NAME
    from local_operator.session.cwd_move import MOVE_MARKER_NAME
    from local_operator.session.placement import MESH_STAMP_NAME
    from local_operator.session.retention import (
        ATTACHMENT_SIDECAR_FILENAME,
        DESKTOP_MARKER_NAME,
        LIVE_MARKER_NAME,
        TRANSCRIPT_FILENAME,
    )
    from local_operator.session.runtime.inbox import INBOX_NAME
    from local_operator.session.runtime.journal import (
        BIND_FAILURES_NAME,
        EXIT_RECORD_NAME,
        RUN_RECORD_NAME,
    )
    from local_operator.session.runtime.registry import (
        SIGNAL_RECEIPT_NAME,
        STOP_MARKER_NAME,
        TURN_JOURNAL_NAME,
    )
    from local_operator.session.temporary import MARK_NAME as TEMPORARY_MARK_NAME
    from local_operator.session_lease import LEASE_NAME, MIRROR_NAME, RECOVERY_LOCK_NAME
    from local_operator.team_bridge.card_projection import EXCERPT_MEMO_NAME
    from local_operator.tools.eval import KERNEL_MARKER_NAME
    from local_operator.wakes.lock import WAKE_LOCK_NAME

    return {
        PROFILE_BACKUPS_DIRNAME: "profile_scope",
        GRANT_NAME: "notifications.authority",
        TRANSCRIPT_FILENAME: "session.transcript",
        SESSION_EXPORT_NAME: "memory",
        TITLE_SIDECAR_NAME: "resume",
        ATTACHMENT_SIDECAR_NAME: "resume",
        ATTACHMENT_SIDECAR_FILENAME: "resume",
        ORIGIN_NAME: "resume",
        ORIGIN_CACHE_NAME: "resume",
        CREATED_AT_NAME: "session.creation",
        # The durable cwd record travels (``sync.COPY_SET_NAMES`` has the argument).
        CWD_RECORD_NAME: "session.creation",
        # A desktop fork's pending auto-tag intent: per-device tag state that
        # must not travel (see sync.EXCLUDED_ENTRIES). Listed here so the
        # round-trip test builds it and proves it does NOT arrive.
        AUTO_TAG_FILENAME: "session.auto_tag",
        # The conversation's own approval choice: excluded from the copy set on
        # purpose (a copy starts without it), so it must appear here for the
        # every-entry-type coverage test.
        OVERRIDE_FILENAME: "session.approval_policy",
        TURN_JOURNAL_NAME: "session.runtime.registry",
        STOP_MARKER_NAME: "session.runtime.registry",
        SIGNAL_RECEIPT_NAME: "session.runtime.registry",
        EXIT_RECORD_NAME: "session.runtime.journal",
        RUN_RECORD_NAME: "session.runtime.journal",
        BIND_FAILURES_NAME: "session.runtime.journal",
        INBOX_NAME: "session.runtime.inbox",
        FORK_BOUNDARY_NAME: "fork",
        # The temporary-chat mark travels: a moved temporary chat must still be
        # deleted on its new device, not silently retained there.
        TEMPORARY_MARK_NAME: "session.temporary",
        DESKTOP_MARKER_NAME: "session.retention",
        MESH_STAMP_NAME: "session.placement",
        LIVE_MARKER_NAME: "session.retention",
        LEASE_NAME: "session_lease",
        MIRROR_NAME: "session_lease",
        RECOVERY_LOCK_NAME: "session_lease",
        WAKE_LOCK_NAME: "wakes.lock",
        MONITOR_LOCK_NAME: "monitors.arm",
        RESOURCE_NAME: "browser_bridge.resources",
        # The eval kernel's restart marker (``tools.eval``): carried so a moved
        # session's first cell still learns its namespace was left behind.
        KERNEL_MARKER_NAME: "local_operator.tools.eval",
        # The Team Bridge excerpt memo: excluded (device-local digests into this
        # device's display-body store); listed so the round-trip test proves it
        # does NOT arrive.
        EXCERPT_MEMO_NAME: "team_bridge.card_projection",
        # The pending-voice markers (``session.channel_spend``): copied, so a
        # session moved while a voice charge is still unfoled arrives with the
        # fact the published object states (sync.COPY_SET_NAMES's comment has
        # the full argument).
        PENDING_SIDECAR_NAME: "session.channel_spend",
        # The session's own relocation intent (``session.cwd_move``): a request
        # naming THIS device's absolute path and the pid that asked, so it is
        # excluded from the copy set (``sync.EXCLUDED_ENTRIES`` has the argument —
        # a destination that adopted it would retire into a directory that need not
        # exist there). Listed here so the round-trip test builds it and proves it
        # does NOT arrive.
        MOVE_MARKER_NAME: "session.cwd_move",
        # The post-restore compression cooldown stamp (``session.compression``):
        # device-local hysteresis excluded from the copy set (``sync.EXCLUDED_ENTRIES``);
        # listed here so the round-trip test proves it does NOT arrive.
        compression.COOLDOWN_SIDECAR_NAME: "session.compression",
        # The copy machinery's own two: a replica's cursor (never inside a session)
        # and the move's boot marker, which lives in a staging directory and is
        # deleted by the promote (a crash can leave one inside a promoted session,
        # which is why it is classified rather than ignored).
        sync.REPLICA_CURSOR_NAME: "network.sync",
        "ready.json": "network.mobility",
        # THE TREES. A directory, so it is classified as one.
        SCRATCHPAD_DIRNAME: "scratchpad",
    }


#: The names MEASURED in the operator's live store on 2026-09-24 (10,841 session
#: directories, ``ls | sort | uniq -c``, counts in the report). Kept separate from
#: the imported list because it is the EVIDENCE that the imported list is complete:
#: a name here that no constant owns is a writer nobody has found yet, and the test
#: below fails rather than letting it be dropped.
MEASURED_IN_THE_STORE: tuple[str, ...] = (
    "created_at.json",
    "transcript.jsonl",
    "title-scan.json",
    "origin.json",
    "scratchpad",
    ".browser-resource.json",
    "origin-scan.json",
    "title.json",
    "subagent-roster.v1.json",
    "attachment.json",
    "desktop.json",
    ".session.pid",
    "turn-journal.json",
    "inbox.jsonl",
    ".execution-lease.recovery",
    ".execution-lease",
    "runtime-stop.json",
    ".wake-write.lock",
    "mesh.json",
)


def _classified(name: str) -> bool:
    return (
        name in sync.COPY_SET_NAMES
        or name in sync.COPY_SET_TREES
        or name in sync.NEVER_COPIED
        # A KEYED artifact's name cannot appear in an exact-name list, so its PREFIX and
        # SUFFIX are the classified spelling (``COPY_SET_FAMILIES``). Without this,
        # widening the derivation to see ``*_PREFIX``/``*_SUFFIX`` (below) would demand a
        # declaration for every family anchor instead of recognising it.
        or any(name in pair for pair in sync.COPY_SET_FAMILIES)
    )


# ---------------------------------------------------------------------------
# The two lists together have to cover everything
# ---------------------------------------------------------------------------


def test_every_entry_type_this_product_writes_is_copied_or_excluded() -> None:
    """Every entry type is copied, or excluded WITH ITS REASON. No third answer."""
    unclassified = sorted(name for name in _entry_owners() if not _classified(name))
    assert unclassified == [], (
        f"a session directory can hold {unclassified}, and the copy set neither "
        "carries it nor excludes it: a move would delete it. Add each name to "
        "sync.COPY_SET_NAMES (it travels), sync.COPY_SET_TREES (its files travel) "
        "or sync.EXCLUDED_ENTRIES (with the reason it must not)"
    )
    # Every excluded name states why, and the two exclusion views agree.
    assert set(sync.EXCLUDED_ENTRIES) == set(sync.NEVER_COPIED)
    for name in sorted(sync.NEVER_COPIED):
        assert sync.EXCLUDED_ENTRIES[name].strip(), f"{name} is excluded with no reason"
    # A name cannot be in two answers at once.
    assert not (set(sync.COPY_SET_NAMES) & set(sync.NEVER_COPIED))
    assert not (set(sync.COPY_SET_TREES) & set(sync.NEVER_COPIED))


def test_the_measured_store_entries_are_all_classified() -> None:
    """Every name the operator's real store holds is classified by this build.

    THE EVIDENCE HALF. The imported list above is only as complete as the constants
    it can find; this one is a census of the machine the feature runs on, so a
    writer that spells its name inline instead of exporting a constant still shows
    up instead of being lost in a move.
    """
    unclassified = sorted(name for name in MEASURED_IN_THE_STORE if not _classified(name))
    assert unclassified == [], (
        f"the live store holds {unclassified}, which this build's copy set does not "
        "classify; measure the writer and add it to sync.COPY_SET_NAMES, "
        "sync.COPY_SET_TREES or sync.EXCLUDED_ENTRIES"
    )


# ---------------------------------------------------------------------------
# The DERIVED half: every path-shaped name constant in the product
# ---------------------------------------------------------------------------
#
# WHY THIS EXISTS, AND WHY THE LIST ABOVE IS NOT ENOUGH. The guard this replaces
# imported a HAND-WRITTEN list of constants and asserted each was classified. It read as
# automatic ("a new sidecar lands in this test the moment its constant exists") and was
# not: the reviewer added ``REVIEW_PROBE_SIDECAR_NAME = "review-probe.json"`` to
# ``resume.py`` and the test stayed green, because a list of imports cannot see a
# constant nobody added to it. ``origin/main`` then did exactly that with
# ``GOAL_SIDECAR_NAME``, and every session with a judged goal became unmovable while the
# guard passed (review round 2, MAJOR 1).
#
# SO THE SET IS DERIVED FROM THE SOURCE, the way ``test_reason_surfaces.py`` derives the
# renderers it guards: every module-level string constant under ``local_operator/`` whose
# NAME ends in a path-shaped suffix (``NAME``, ``FILENAME``, ``DIRNAME``, ``FILE``,
# ``DIR``, ``SIDECAR``, ``MARKER``, ``RECORD``, ``STEM``, ``PATH``, ``BASENAME``) and whose
# VALUE is a relative path of one or more segments is a candidate. Each one must either be
# classified by the copy set or be DECLARED below, per module, WITH THE COUNT. A new
# constant anywhere in the product therefore fails this test until somebody classifies
# it or writes down why that module's paths can never be an entry of a session directory.
#
# WHAT THE DERIVATION CANNOT DO, STATED PLAINLY. It sees constants, not files: a name
# built at runtime (an f-string, a ``.with_suffix``, a concatenation) is invisible to it,
# and so is a name spelled inline at its write site. It also cannot tell a file from an
# identifier — ``ACTION_TOOL_NAME = "apply_actions"`` is a tool's name, not a path — which
# is why the declarations exist rather than a longer analysis. And it is a SPELLING
# rule: a constant it does not recognise by name, or whose value is not a relative path,
# is not a candidate at all. Review round 3 (MINOR 1) measured two spellings that escaped
# the round-2 lists — ``REVIEW_PROBE_MARKER = "judge.json"`` (a suffix the name list did
# not carry) and ``REVIEW_PROBE_NESTED_PATH = "judge/index.json"`` (a value with a
# separator in it) — and both are candidates now, with a cell each. A spelling OUTSIDE
# this list is still invisible, which is why the hand-written classification list and the
# store census stay BESIDE this derivation rather than being replaced by it. What it DOES
# cover is the exact failure that happened: a new constant with a literal value in a
# module that owns session state.
_PATH_SUFFIX = re.compile(
    r"(NAMES|NAME|FILENAMES|FILENAME|DIRNAME|FILE|DIR|SIDECAR|MARKER|RECORD|STEM|PATH|"
    r"BASENAME|PREFIX|SUFFIX)$"
)
_UPPER_NAME = re.compile(r"^_?[A-Z][A-Z0-9_]*$")
#: A path-shaped VALUE: one or more RELATIVE segments — no leading ``/``, and no segment
#: that is ``.`` or ``..``. One segment was the round-2 rule; widening it is what catches
#: ``judge/index.json``. The product fails closed on such a name anyway (an unknown entry
#: at a session root is refused before a byte is copied), so this was a gap in the guard's
#: COVERAGE rather than in behaviour — and a guard with a known spelling that escapes it is
#: a guard that will be trusted for exactly the case it misses.
_PATH_SHAPED = re.compile(r"^(?!\.\.?(?:/|$))[A-Za-z0-9._-]+(?:/(?!\.\.?(?:/|$))[A-Za-z0-9._-]+)*$")

#: ``module -> (how many of its constants are NOT classified, why none of them is an entry
#: of a session directory)``. The count is part of the declaration on purpose: a new
#: constant in a declared module changes it, so the module cannot become a blind surface
#: the way the import list was. Every module with at least one candidate appears here, so
#: "a module I did not think about" is itself a failing state.
_DERIVED_DECLARATIONS: dict[str, tuple[int, str]] = {
    "local_operator/remote_compute/credential_lease_custody.py": (
        1,
        "``CUSTODY_REGISTRY_NAME`` ('cloud_credential_custody.json') names the metadata-only "
        "custody registry FILE at the config root (<config_dir>/), the single-refresher state "
        "for Radient Cloud credential leases. It is never an entry of a session directory and "
        "never travels with session sync/move (the copy set is sessions-only).",
    ),
    "local_operator/session/search_store_index.py": (
        1,
        "``_SIDECAR_NAME`` ('store-index-v1.sqlite3') names the derived per-store FTS5 "
        "sidecar cache DB under <config_dir>/cache/chat-search/, never inside a session "
        "directory. It is rebuilt from transcripts and must never be copied with a session.",
    ),
    "local_operator/server/peer_check.py": (
        1,
        "``HINTS_STORE_FILENAME`` ('peer-check-hints.json') names the hint-pid cache "
        "FILE under <config_dir>/cache/ that a daemon writes for the next one to load "
        "(scan candidates only); it lives beside the other caches, never in a session "
        "directory.",
    ),
    "local_operator/tools/plugins_tool.py": (
        1,
        "``_NAME`` is the public tool identifier, not a session directory entry.",
    ),
    "local_operator/projects.py": (
        1,
        "``_PROJECT_SKIP_STATE_NAME`` ('.project-attachment-skip.json') lives inside "
        "<config_dir>/projects/attachments/ to cache incompressible project-attachment "
        "markers across sweeps; it is not a session directory entry.",
    ),
    "local_operator/session/attachment_gc.py": (
        2,
        "``LOCK_NAME`` ('.attachment-gc.lock') and ``STATE_NAME`` ('.attachment-gc-state.json') "
        "live at the config root (<config_dir>/) to coordinate cross-process attachment GC "
        "maintenance sweeps; neither is a session directory entry and neither travels with "
        "session sync/move.",
    ),
    "local_operator/session/inline_image_store.py": (
        1,
        "``INLINE_IMAGES_DIRNAME`` ('inline-images') names the global config-root "
        "pinned `image_grid` store (<config_dir>/inline-images/) that "
        "resolve_inline_image's pinned-store carve-out reads. It is never an entry "
        "of a session directory and is not copied by session sync: like the "
        "attachment store, the pinned store is host-global and content-addressed.",
    ),
    "local_operator/session/list_signal.py": (
        1,
        "``SESSION_LIST_EPOCH_NAME`` ('session_list_epoch') names the host-local cross-process "
        "list doorbell stamp under <config_dir>/run/, outside session directories. It is "
        "per-host runtime state, never an entry of a session directory, and must never be "
        "copied or synced with a session.",
    ),
    "local_operator/team_bridge/rename_audit.py": (
        2,
        "``RENAME_AUDIT_FILENAME`` ('conversation_renames.jsonl') and "
        "``MEMBER_AUDIT_FILENAME`` ('conversation_members.jsonl', room add/remove) are "
        "the owner's config-level audits under <config>/team_bridge/, not "
        "session-directory entries. They record this host's owner-acting attempts and "
        "must not travel as session data; session copying does not copy the owner's "
        "account audit.",
    ),
    "local_operator/network/nat64.py": (
        1,
        "``_DISCOVERY_NAME`` ('ipv4only.arpa') is the RFC 7050 DNS discovery hostname "
        "used to discover a network's NAT64 prefix, not a file or directory name. "
        "It is never an entry of a session directory, so nothing under this name "
        "belongs in the session copy set.",
    ),
    "local_operator/network/team_follow_publisher.py": (
        1,
        "``OUTBOX_FILE`` ('.follow-outbox.json') is the signed publication outbox in "
        "the owner's registry row under ``<config>/teams/<team-id>/``. The team row "
        "transaction commits it beside the team definition; it is not a session "
        "directory entry and does not travel with session transfer.",
    ),
    "local_operator/network/team_follow_adoption.py": (
        1,
        "``STATE_DIR`` ('team-follow') is the home's follow-chain store directly under "
        "the config root (``<config>/team-follow/<chain>.json`` and its single-use "
        "grant markers), never a session-directory entry. Follow state must NOT travel "
        "with a session: a moved or forked session carries only the rebind marker in "
        "its binding and is denied managed work until its own checked bind (#5060 R6).",
    ),
    "local_operator/network/pool_drain.py": (
        2,
        "``FLUSHED_DIRNAME`` ('pool-flushed') and ``FLUSHED_NAME`` ('flushed.json') name "
        "this device's own drain bookkeeping under <config>/network/pool-flushed/<id>/, "
        "never an entry of a session directory. The marker records what ANOTHER device "
        "has pulled from this one, so travelling with the session would carry a peer's "
        "claim about a copy this device is not the holder of.",
    ),
    "local_operator/team_bridge/responders/pinned_credentials.py": (
        2,
        "``RESPONDER_ROLE_NAME`` ('radient-responder-readonly') is an IAM role name and "
        "``SOURCE_PROFILE`` ('radient-prod-admin') an AWS CLI profile name: identifiers "
        "the pinned STS resolver passes to AWS, never files or session-directory entries.",
    ),
    "local_operator/team_bridge/responders/jail.py": (
        1,
        "``CA_BUNDLE_NAME`` ('ca-bundle.crt') names a file INSIDE a responder run's own "
        "home, never a direct entry of a session directory. The file is a per-run copy "
        "of the public system trust store, rewritten by ``prepare_home`` for every run, "
        "so it must not travel with a session.",
    ),
    "local_operator/providers/google_ai_ultra_credentials.py": (
        1,
        "``_REF_PREFIX`` is the namespace of opaque references in the device's encrypted "
        "provider credential store, not a file name. None of these keys travel with sessions.",
    ),
    "local_operator/plugins/token_seal.py": (
        1,
        "``_REF_PREFIX`` ('PLUGIN_OAUTH_TOKENS_') is the namespace prefix of opaque "
        "SecretStore keys for encrypted native plugin OAuth tokens, never a file or "
        "session-directory entry. None of these keys travel with sessions.",
    ),
    "local_operator/providers/clients.py": (
        2,
        "``_CONTINUATION_PREFIX`` ('continuation_prefix_sha256_v1') and "
        "``_CONTINUATION_PORTABLE_PREFIX`` ('continuation_portable_prefix_sha256_v1') are "
        "keys in native replay JSON embedded in the transcript, not session paths. "
        "Copying the transcript already carries both digests.",
    ),
    "local_operator/session/row_clip.py": (
        1,
        "``_REF_PREFIX`` ('r1') is the version tag of an opaque history-row ref "
        "(``row_ref``), a wire token, never a session-directory entry.",
    ),
    "local_operator/tools/integrations_tool.py": (
        1,
        "``TOOL_NAME`` ('integrations') identifies the registered provisioning tool, "
        "not a session-directory entry. Its consent records live in the existing "
        "ask queue, which already travels; credentials stay in the device secret store.",
    ),
    "local_operator/tools/guard_tool.py": (
        1,
        "``TOOL_NAME`` ('guard') identifies the registered Radient Guard tool, not a "
        "session-directory entry. Guard's state lives in the config root "
        "(``<config>/guard/``: the consent queue and report drafts), per install, and "
        "must never travel with a session.",
    ),
    "local_operator/tools/eval.py": (
        1,
        "``READONLY_EVAL_TOOL_NAME`` ('eval') identifies the registered read-only eval "
        "tool, not a session-directory entry. Read-only kernels never write restart "
        "markers into ``session_dir``; the normal eval kernel's ``KERNEL_MARKER_NAME`` "
        "('eval-kernel.json') is already classified in ``sync.COPY_SET_NAMES``.",
    ),
    "local_operator/session/temporary.py": (
        3,
        "``TOMBSTONES_NAME`` ('.temporary-tombstones.json'), ``STATE_NAME`` "
        "('.temporary-state.json') and ``CHANGES_NAME`` ('.temporary-changed', the "
        "empty change stamp a mark or Keep touches) are STORE-level records beside the "
        "session directories (sessions/<file>), written on this device, never an entry "
        "of a session directory. The per-session mark (``MARK_NAME``) is in "
        "sync.COPY_SET_NAMES and travels.",
    ),
    "local_operator/harness/bridge_egress.py": (
        1,
        "``BRIDGE_TOOL_NAME`` ('bridge') is the Team Bridge TOOL's registered name, "
        "matched against a journal row's ``tool_name`` to find a taint source -- not a "
        "file or directory name. The taint it detects is re-derived from the session's "
        "own journal (which already travels), so nothing under this name is a session "
        "entry to copy or exclude.",
    ),
    "local_operator/harness/verifier_evidence.py": (
        1,
        "``SUBMIT_VERDICT_TOOL_NAME`` ('submit_verdict') is a registered host tool "
        "identifier for the Critic v5 completion verifier, not a file or "
        "session-directory entry.",
    ),
    "local_operator/harness/contract_verifier.py": (
        2,
        "``BROWSER_INSPECT_TOOL_NAME`` ('browser_inspect') is a registered host tool "
        "identifier and ``CONTRACT_DIR_PREFIX`` ('lop-verify-') is the prefix of ephemeral "
        "OS temp directories created outside ``cwd`` and ``session_dir``, never a "
        "session-directory entry.",
    ),
    "local_operator/harness/finisher.py": (
        1,
        "``FINISH_QA_TOOL_NAME`` ('finish_qa') is a registered host tool "
        "identifier for the Gen 13 Independent Finisher, not a file or "
        "session-directory entry.",
    ),
    "local_operator/vault_agent/eligibility.py": (
        8,
        "``ELIGIBILITY_NAME`` ('eligibility.json'), ``GRANT_NAME`` ('agent_access.json'), "
        "``ENROLLMENT_NAME`` ('enrollment.json'), ``LOCAL_STOP_NAME`` ('local_stop.json'), "
        "``_DEVICE_REVISION_NAME`` ('device_lifecycle_revision.json', the stop/disconnect "
        "fence), ``_GRANT_LOCK_NAME`` ('agent_access.lock'), and ``_GRANT_REVISION_NAME`` "
        "('agent_access_revision.json') live in the per-MACHINE <config>/vault/ directory, "
        "never inside a session directory. The gate, enrollment, grant and stop records "
        "are specific to this device's Authority identity and state. The lock and revision "
        "serialize this device's grant writes; copying them cannot coordinate another device. "
        "``_SIGNER_LIFECYCLE_LOCK_NAME`` ('.signer_lifecycle.lock') lives alongside the "
        "per-machine encrypted store in <config>/secrets/ so signer erasure does not depend "
        "on writable Vault access state. It coordinates local store mutations and is not "
        "an entry in any session directory, so it must never travel with a session.",
    ),
    "local_operator/vault_agent/auto.py": (
        2,
        "``STATE_NAME`` ('auto_setup.json') and ``LOCK_NAME`` ('.auto_setup.lock') live in the "
        "per-MACHINE <config>/vault/ directory, never inside a session directory. The record "
        "says that THIS device was revoked or when its setup may be tried again, so a copy "
        "would stop or restart setup on another machine. It must never travel with a session.",
    ),
    "local_operator/vault_agent/trust.py": (
        2,
        "``HWM_NAME`` ('trust_hwm.json') and ``HWM_LOCK_NAME`` ('.trust_hwm.lock') live "
        "in the per-MACHINE <config>/vault/ directory, never inside a session directory "
        "-- and must NOT travel with one: the trust high-water mark records this "
        "device's monotone KRL epoch, Floor serial, generation, and per-endpoint "
        "revision pins against rollback, and the lock serializes local updates to it.",
    ),
    "local_operator/vault_agent/transfer_runtime.py": (
        1,
        "``TRANSFER_DEVICES_NAME`` ('transfer_devices.json') lives in the per-MACHINE "
        "<config>/vault/ directory, never inside a session directory -- and must NEVER "
        "sync across mesh devices: it binds this device's Transfer Inbox keys, local "
        "auth.db credential row, login incarnation, and device lifecycle revision.",
    ),
    "local_operator/tools/secret_tool.py": (
        1,
        "``RADIENT_VAULT_CREDENTIAL_PREFIX`` ('RADIENT_VAULT_') is an environment-variable "
        "name prefix for Vault-sourced session credentials, not a path. Those credentials "
        "are in-memory only and deliberately never persisted or copied (a teammate's "
        "rotation and revocation must hold), so nothing under it is a session entry.",
    ),
    "local_operator/tunnels/install.py": (
        1,
        "``HEAL_RECEIPT_NAME`` ('login-heal.json'): the audit receipt a same-account "
        "sign-in writes when it re-points the tunnel's pinned credential. It lives in "
        "the per-DEVICE tunnel directory (<config>/tunnel/, beside config.json), never "
        "inside a session directory -- so no session copy carries it. Device-local by "
        "design: the credential row ids it names are local to this device's auth.db.",
    ),
    "local_operator/tunnels/request_log.py": (
        2,
        "``REQUEST_LOG_NAME`` ('requests.log') is the per-DEVICE HTTP request log, "
        "written in the tunnel's config directory (<config>/tunnel/, beside service.log); "
        "the mobile daemon's counterpart is 'mobile-requests.log' in its log directory "
        "(mobile/install.py); neither is inside a session directory. ``PROBE_ID_PREFIX`` "
        "('lop-probe-') is an ``x-request-id`` value prefix marking the package's own "
        "loopback probe, not a path. None is a session entry to copy or exclude.",
    ),
    "local_operator/tunnels/stepup.py": (
        1,
        "``GRANT_COOKIE_NAME`` ('__Host-radient-grant') is the HTTP Cookie header name "
        "carrying the short-lived tunnel grant JWT on ``wss://`` dials, never a path or "
        "session-directory entry.",
    ),
    "local_operator/network/credentials/refresh.py": (
        2,
        "``DOC_FILENAME`` ('refresh.json') and ``LOCK_FILENAME`` ('.refresh.lock') sit in "
        "the per-NETWORK credentials directory (<config>/network/credentials/<network_id>/), "
        "beside the placement document — per-device mesh state, never an entry of a session "
        "directory, and explicitly not copyable: the delegation is this device's authority "
        "and a copy would hand another device a second refresher, which is the one thing "
        "the design's Fence 1 forbids.",
    ),
    "local_operator/remote_compute/records.py": (
        2,
        "``RECORD_FILENAME`` ('runs.jsonl') is this DEVICE's record of the remote runs "
        "it submitted, under <config>/remote-compute/ (the directory beside it, "
        "``RECORD_SUBDIRECTORY``) -- machine state outside the session "
        "directories, never an entry of one. It must not travel with a session: the "
        "file answers 'what did this device send, and where is it now', and a copy "
        "would let the destination report another machine's runs as its own. "
        "``LOCK_FILENAME`` ('.runs.lock') is the side file the record's cross-process "
        "flock is taken on -- beside that same file, machine-local by construction "
        "and meaningless on another device.",
    ),
    "local_operator/remote_compute/repo.py": (
        1,
        "``REMOTE_NAME`` ('origin') is a GIT REMOTE's name -- a key in .git/config, "
        "not a file or directory this product writes. Nothing under it is ever an "
        "entry of a session directory.",
    ),
    "local_operator/remote_compute/errors.py": (
        1,
        "``ATTESTATION_CODE_PREFIX`` ('attestation_') is the prefix the server's "
        "refusal CODES share, matched against a ``code`` field of a JSON answer -- a "
        "vocabulary, not a path. Nothing is written under it, here or anywhere.",
    ),
    "local_operator/remote_compute/results.py": (
        2,
        "``REASON_ABSOLUTE_PATH`` ('absolute_path') and ``REASON_SPECIAL_FILE`` "
        "('special_file') are REFUSAL REASON CODES: the ``reason`` an "
        "``errors.UnsafeArchive`` carries and the ``error.code`` a surface branches on "
        "when a results archive holds an entry this device will not extract. No code "
        "path opens either spelling as a path. They read as path-shaped only because "
        "the heuristic matches a name ending in ``_PATH``/``_FILE`` whose value is one "
        "segment, which a code is.",
    ),
    "local_operator/guardrails/provenance.py": (
        5,
        "LEDGER_DIRNAME ('guardrails'), LEDGER_FILENAME ('created.sqlite') and "
        "LINEAGE_FILENAME ('lineage.jsonl') name the delete guard's per-DEVICE records "
        "under <config>/guardrails/, never an entry of a session directory: the "
        "creation ledger pins this device's inodes and the lineage registry is written "
        "by this device's spawn sites, so neither may travel with a session copy. "
        "_TERRAFORM_DATA_DIR ('.terraform') and _HELM_CHARTS_DIR ('charts') name "
        "Terraform's data dir and unpacked Helm chart cache dirs INSIDE a worktree "
        "being removed, matched while judging ignored payload; nothing is written "
        "under either and neither is an entry of a session directory.",
    ),
    "local_operator/guardrails/removals.py": (
        1,
        "FILENAME ('removed.sqlite') is the per-device removal audit beside the creation "
        "ledger under <config>/guardrails/, not an entry of any copied session directory.",
    ),
    "local_operator/tools/diff_archive.py": (
        1,
        "``DIFF_ARCHIVE_DIRNAME`` ('diff-archive') is the per-DEVICE full-diff archive "
        "root, <config>/diff-archive (``config_dir() / DIFF_ARCHIVE_DIRNAME``), a bounded "
        "LRU spill store shared by every session on this device -- never an entry of a "
        "session directory, so no session copy carries it.",
    ),
    "local_operator/guard/diagnostics.py": (
        1,
        "``HARNESS_NAME`` ('local-operator') is a Guard wire harness slug emitted in "
        "``guard_trace_v2`` telemetry, not a session-directory path entry.",
    ),
    # Radient Guard's install key is a per-MACHINE secret (one install's enrolment
    # credential), like auth.db and the network identity keypair: a copy on another
    # device would let it sign as this install, so it must never travel.
    "local_operator/guard/install_key.py": (
        1,
        "``KEY_FILENAME`` ('install.key') is the per-DEVICE Radient Guard install-key "
        "fallback file at <config>/guard/install.key (``key_file``), a secret bound to "
        "this install's enrolment -- never an entry of a session directory, so no "
        "session copy carries it.",
    ),
    "local_operator/guardrails/check.py": (
        1,
        "``KEY_FILE_NAME`` ('install.key') is the guardrail's literal copy of "
        "``guard.install_key.KEY_FILENAME``, matched against command/path tokens under "
        "<config>/guard/ to refuse reads of the per-DEVICE install key -- a match "
        "pattern, never an entry of a session directory.",
    ),
    "local_operator/guardrails/classify.py": (
        7,
        "_CONFIG_FILE, _SECRETS_DIRNAME, _SESSIONS_DIRNAME, _STATE_DIRNAME, "
        "_LEDGER_DIRNAME, _LEDGER_FILENAME and _PROTECTED_STATE_FILENAMES "
        "name protected state-root paths used for static deletion classification, "
        "not entries to copy within an individual session directory. In particular "
        "sessions names the parent of session directories, not a session child.",
    ),
    "local_operator/providers/account_provenance.py": (
        2,
        "``ACCOUNT_FILE_NAME`` ('account.json') and ``_LOCK_FILE_NAME`` "
        "('.account-file.lock') both live at the CONFIG ROOT beside auth.db "
        "(<config dir>/account.json, <config dir>/.account-file.lock), never inside a "
        "session directory -- so no session copy carries them.",
    ),
    "local_operator/agent_avatar.py": (
        3,
        "``PNG_NAME``/``JPEG_NAME`` ('avatar.png', 'avatar.jpg'): an AGENT's picture, "
        "stored in the agent's own directory (<config>/agents/<id>/), never an entry of "
        "a session directory -- so no session copy carries it. The picture is also "
        "deliberately local-only on the mesh: the definitions mirror keeps the local "
        "row's own picture and a peer can neither set, replace nor clear it, and an "
        "agent EXPORT drops it (``AgentRegistry._is_skipped_from_archive``). "
        "``_DERIVATIVE_PREFIX`` ('.avatar.') names the picture's size-variant CACHE "
        "(``.avatar.<sha12>.<size>.<ext>``), which lives beside that picture in the "
        "agent directory, never in a session directory, and is skipped by clone, "
        "export and import through the same ``.avatar.`` prefix rule",
    ),
    "local_operator/divergence.py": (
        2,
        "``AUDIT_DIRNAME`` ('audit') and ``AUDIT_FILENAME`` ('divergence.jsonl'): the "
        "divergence-guard ledger an installation keeps at <config>/audit/divergence.jsonl "
        "(``DivergenceGuard.audit_path``), beside the config root's other machine-level "
        "state. It is never an entry of a session directory -- so no session copy carries "
        "it -- and it deliberately OUTLIVES the session that produced the rows, which is "
        "the whole reason a derailed turn is recorded there instead of inside the session",
    ),
    "local_operator/notifications/custom_sounds.py": (
        1,
        "``INDEX_FILE`` ('index.json'): the custom notification-sound index, which lives "
        "ONLY at <config>/sounds/custom/index.json (``custom_sounds.store_root()``) beside "
        "the user's <id>.wav files. It is never an entry of a session directory, so no "
        "session copy carries it. It is machine-level by design: the sounds are the user's "
        "own audio on this computer, selected by a machine-wide setting, and a moved or "
        "forked session neither owns nor needs them.",
    ),
    "local_operator/heavy_audit.py": (
        1,
        "``AUDIT_FILENAME`` ('heavy-lease.jsonl') is the heavy-job lease audit trail in "
        "the per-MACHINE <config>/run/heavy-jobs/ directory (``heavy_lease.lease_dir()``), "
        "beside the slot locks it records, never an entry of a session directory. It is "
        "this machine's serialization evidence: a copy on another device would describe "
        "slots that device never held.",
    ),
    "local_operator/heavy_scope.py": (
        1,
        "``UNIT_PREFIX`` ('lop-heavy-') is the systemd transient unit-name prefix of "
        "every heavy-job scope (``lop-heavy-<slot>-<pid>-<ms>.scope``) and what the "
        "nested-scope check matches in /proc/self/cgroup. It names a unit in the "
        "user's systemd manager, never a file, and is never an entry of a session "
        "directory, so no session copy carries it.",
    ),
    "local_operator/notifications/sound.py": (
        2,
        "``THROTTLE_FILE`` ('notification-sound.last') and ``RECEIPT_FILE`` "
        "('notification-sounds.jsonl'): the machine-wide notification-sound throttle "
        "stamp and the NULL-backend QA receipt, both under <config>/run/ "
        "(``sound.run_dir()``), never an entry of a session directory -- so no session "
        "copy carries them. Both are machine-local by design: the throttle bounds sounds "
        "on THIS computer's speakers",
    ),
    "local_operator/notifications/store.py": (
        1,
        "notifications.db is the machine-wide config-root inbox, not a session "
        "directory entry; session transfer must not copy every conversation's inbox.",
    ),
    "local_operator/owned_process.py": (
        3,
        "``_OWNER_DIR`` ('owner'): the run-root segment a managed owner's lease and "
        "status live under. The run root is the caller's own durable ``--run-root`` "
        "(refused when volatile) and never a session directory; the segment carries no "
        "translated text -- machine state about ONE managed process, not a session entry. "
        "``ENV_LEASE_PATH`` is the nonsecret environment-variable NAME for that exact "
        "lease path, not a pathname or a translated/copyable session entry. "
        "``JOB_LABEL_PREFIX`` ('com.local-operator.episode.'): the per-episode "
        "LaunchAgent label namespace in the user's launchd domain, never a session entry",
    ),
    "local_operator/session/runtime/session_host.py": (
        4,
        "``HOST_DIRNAME`` ('run/session-host'), ``SOCKET_NAME`` ('host.sock'), ``LOCK_NAME`` "
        "('host.lock'), ``INSTALL_LOCK_NAME`` ('install.lock'): the session host's rendezvous "
        "under the DEVICE-LEVEL run root (<config>/run/session-host/), beside run/mobile and "
        "run/host and never an entry of a session directory. A live unix socket and an flock "
        "election belong to THIS machine's launchd-owned process; ``install.lock`` serialises "
        "THIS machine's cold-start installer ladder (review R-4) and is meaningless anywhere "
        "else. A copy that carried any of them would hand a peer a path to a host that does "
        "not exist there.",
    ),
    "local_operator/session/runtime/control.py": (
        2,
        "``STOP_MARKER`` ('stopped_at') and ``PARK_MARKER`` ('parked_at') are JSON KEYS a "
        "stop or park stamps inside a wake/monitor INDEX entry (``write_entry``'s "
        "``preserve``), not file or directory names. The entry file is the session's own "
        "derived index and is classified by name in the copy set; the stamp is state "
        "INSIDE it, so nothing under either spelling is an entry of a session directory to "
        "copy or exclude -- a copy carries the entry, keys and all, and the session's own "
        "open-time rewrite clears the stamp.",
    ),
    # ---- this install's CONFIG, LOG and STORE surface (outside ``sessions/``) ----
    "local_operator/server/utils/settings_intents.py": (
        3,
        "``PEER_INTENTS_DIRNAME`` ('peer-session-intents'), ``INDEX_DIRNAME`` "
        "('settings-intents'), and ``ACTIVE_MARKER_SUFFIX`` ('.active'): CONFIG-ROOT "
        "siblings of sessions/ (<config>/peer-session-intents/<id>/ and the flat derived "
        "<config>/settings-intents/<id>.active active-intent index) -- never entries of a "
        "session directory, so no session copy carries them. Peer picks belong to this "
        "viewer's peer bridge, and the flat active-intent marker index is a derived local "
        "cache rebuilt from each session's ``INTENT_FILE`` (which IS a session entry and "
        "is classified in the copy set).",
    ),
    "local_operator/server/utils/answer_intents.py": (
        2,
        "``INTENTS_DIRNAME`` ('answer-intents') and ``INTENT_SUFFIX`` ('.json'): the "
        "durable answer queue lives at <config>/answer-intents/<id>.json -- a CONFIG-ROOT "
        "sibling of sessions/ (deliberately never inside a session directory: an answer "
        "can address a deleted conversation, and creating sessions/<id>/ would make a "
        "gone session look present to every is_dir() reader), so no session copy "
        "carries it.",
    ),
    "local_operator/disk_pressure.py": (
        1,
        "``RECEIPT_DIRNAME`` ('disk-reclaim-receipts'): lives at the DEVICE-level "
        "config root (<config>/disk-reclaim-receipts/), a sibling of sessions/ -- "
        "never an entry of a session directory, so no session copy carries it.",
    ),
    "local_operator/memory_maintenance.py": (
        3,
        "``LOCK_NAME``/``STAMP_NAME``/``ATTEMPT_NAME`` ('.compact.lock', '.compact.stamp', "
        "'.compact.attempt'): the memory store's unattended-maintenance lock and cadence "
        "stamps, inside the DEVICE-LEVEL store directory (<config>/memory/), never an entry "
        "of a session directory. They describe THIS host's compaction/expiry passes (a "
        "cross-process fcntl lock and wall-clock stamps), so no session copy may carry "
        "them: a peer inheriting them would skip or back off passes it never ran",
    ),
    "local_operator/network/mobility.py": (
        1,
        "``DROPPED_ROLES_DIRNAME`` ('dropped-session-roles'): the DEVICE-LEVEL stash a "
        "``--drop-session-roles`` move puts a conversation's role/team definitions in "
        "before the commit deletes the session directory. Deliberately a sibling of "
        "``sessions/``, never an entry inside one: the copy set must not carry it, no "
        "retention/cleanup path may walk it, and its only removal path is the user's",
    ),
    "local_operator/network/workset_transfer.py": (
        2,
        "``CLONE_MARKER`` ('lop-cloned.json') and ``ARRIVED_MARKER`` ('lop-arrived.json') "
        "are written inside a moved REPOSITORY's git dir (``<repo>/.git/`` or a linked "
        "worktree's admin dir) on the destination, to recognise a clone/restore this "
        "move made. They are classified here, and never WRITTEN into a session "
        "directory (the working-set staging trees live under ``<config>/network/`` "
        "beside ``sessions/``), but they may travel inside a session tree that holds a "
        "``.git/`` copy. That is inert: a marker is only ever READ at a primary vetted "
        "by ``primary_path_refusal`` or a linked worktree git registers for it.",
    ),
    "local_operator/network/routing_sync.py": (
        1,
        "``CHAIN_PREFIX`` ('fallbackChains.') prefixes a dotted settings KEY -- one "
        "routing unit per ``retry.fallbackChains`` key, mirrored between devices by the "
        "definitions sync -- never a path in a session directory, so nothing under it "
        "is a session entry to copy or exclude.",
    ),
    "local_operator/session/cold_metadata.py": (
        1,
        "``CACHE_DIRNAME`` ('cold_replay'): the segment under the DEVICE cache root "
        "(<config>/cache/) holding a session's deferred-open metadata record. A derived "
        "cache file, rebuilt from the journal on the next open, never an entry of a "
        "session directory and never part of what a sync copy carries.",
    ),
    "local_operator/session/index_prewarm.py": (
        1,
        "``SETTLED_DIRNAME`` ('prewarm_settled'): the segment under the DEVICE cache "
        "root (<config>/cache/) holding the boot prewarm's per-journal settlement "
        "record. It pins an inode, so it is meaningless on another device; a derived "
        "cache file, never an entry of a session directory or part of a sync copy.",
    ),
    "local_operator/role_provenance.py": (
        2,
        "``PROVENANCE_FILENAME``/``PROVENANCE_LOCKNAME`` ('role-provenance.jsonl' and "
        "its sidecar lock): the DEVICE-LEVEL promotion index at the config root, the "
        "same family as ``DROPPED_ROLES_DIRNAME``. It records where an account "
        "definition came from, keyed by definition id and not by conversation, so it "
        "is deliberately a sibling of ``sessions/`` rather than an entry inside one — "
        "no session copy may carry it, and a session travelling to another device "
        "neither needs nor may inherit it",
    ),
    "local_operator/voice/slot.py": (
        3,
        "``VOICE_DIRNAME`` ('voice'), ``ACTIVE_NAME`` ('active.json') and "
        "``LOCK_NAME`` ('slot.lock'): the machine-wide voice slot — ONE file under "
        "``<config>/voice/`` naming the single session this device's microphone "
        "belongs to, plus the lock its writers share. Outside ``sessions/``, and a "
        "receiving device must mint its own slot rather than inherit which "
        "conversation the sender was speaking to, so none of the three is an entry "
        "of a session directory",
    ),
    "local_operator/paths.py": (
        5,
        "the store's own roots and log file (``~/.local-operator``, ``logs``, "
        "``runtime.log``, the agent home): the directories a session lives UNDER",
    ),
    "local_operator/evaluation/team_bridge_moderation/fixture.py": (
        1,
        "``_FIXTURE_MARKER`` ('.team-bridge-moderation-fixture-v1'): a provenance file the "
        "moderation eval writes at the TOP of a caller-supplied temporary world root (a "
        "pytest ``tmp_path`` or the operator's ``--workdir``), so `teardown_fixture` can "
        "prove the tree was built by ``build_fixture`` before deleting it. It lives in "
        "that throwaway world, never in a session directory, and no session copy may "
        "carry it: a peer device inheriting the marker could not rebuild the world "
        "around it, and the eval's worlds are per-case scratch, not conversation state",
    ),
    "local_operator/remote_compute/config.py": (
        2,
        "``_ALABEL_PREFIX`` ('xn--') and ``_LOOPBACK_NAME`` ('localhost') are "
        "URL-host vocabulary for validating the remote-compute API override — a "
        "punycode label prefix and the loopback host name — not filesystem paths, "
        "so nothing on disk travels or stays behind",
    ),
    "local_operator/network/credentials/mcp_state.py": (
        2,
        "``MCP_AUTH_FILENAME``/``MCP_AUTH_LOCK_FILENAME`` ('mcp_auth.json' and its "
        "sidecar lock): the per-network durable credential EVIDENCE under "
        "``<config>/network/credentials/<network_id>/``. Machine-local state about "
        "which sign-in this device must recover, beside the placement document, "
        "never an entry of a session directory and never copied to a peer",
    ),
    "local_operator/network/credentials/desktop_approval.py": (
        1,
        "``_CREDENTIAL_PREFIX`` ('credential_'): the approval-op registry's record-key "
        "prefix that claims every ``credential_*`` ``what`` key for this module's family "
        "refusal. An in-memory dispatch key, not a filename or directory: nothing on "
        "disk is named by it, so it is not a session-directory entry",
    ),
    # THE PAIRING CARD'S OWN FAMILY PREFIX, the ``credential_`` rule one module over.
    # ``pair_op`` registers ``pair_`` as a FAMILY so an unknown pairing operation
    # beside the shapes this build can describe is refused instead of signed blind.
    "local_operator/operator/pair_op.py": (
        1,
        "``_PAIR_PREFIX`` ('pair_'): the approval-op registry's record-key prefix for "
        "the pairing card's family refusal. An in-memory ``what``-key dispatcher, not "
        "a filename or directory — nothing on disk is named by it, and the card's "
        "own sidecars live outside the session store, so it is not a "
        "session-directory entry",
    ),
    # The no-terminal approvals setup (PR #3950) keeps its records beside the other
    # operator-authority files, never in a session, and they are device-local by
    # nature: they describe THIS machine's root-owned anchor install.
    "local_operator/operator/authority_setup.py": (
        4,
        "``_STATE_FILE`` ('authority-setup.json'), ``_AUDIT_FILE`` "
        "('authority-setup-audit.jsonl'), ``_LOCK_FILE`` ('authority-setup.lock') and "
        "``_RUNNING_FILE`` ('authority-setup.running') all live in the per-DEVICE "
        "<config>/operator/ directory, never inside a session directory. Device-local by "
        "design: they record (and serialise) the install of THIS machine's root-owned "
        "operator anchor, so a copy on another device would describe an anchor, a lock "
        "holder and a pid that are not its own.",
    ),
    # ---- the transcript compression pass's STORE-LEVEL names ----
    "local_operator/session/compression.py": (
        5,
        "``COMPRESSION_LOG_NAME`` ('.compression-log.jsonl'), ``LAST_COMPRESSION_NAME`` "
        "('last-compression.json'), and ``SWEEP_STATE_NAME`` ('.compression-sweep-state.json') "
        "live at the ``sessions/`` ROOT, ``SWEEP_LOCK_NAME`` ('.compression-sweep.lock') "
        "lives at the config root beside the delegated sweep lock, and ``FOLD_CHECKED_NAME`` "
        "('.fold-checked.json') lives under ``<config>/cache/`` — none of the five is ever "
        "written inside a session directory, so none is a copy-set entry. The module's "
        "per-session path-shaped sidecars ARE session entries and are classified in "
        "``sync.EXCLUDED_ENTRIES``: ``LOCK_NAME`` (the per-device writer lock), "
        "``PREVIEW_SIDECAR_NAME`` ('preview.json', the listing cache derived from the "
        "archive's tail, which the destination rebuilds), and ``COOLDOWN_SIDECAR_NAME`` "
        "('.compression-cooldown', the per-device 24h post-restore cooldown stamp). Its "
        "computed archive names — ``ARCHIVE_FILENAMES`` — are declared in "
        "``_COMPUTED_PATH_CONSTANTS`` instead, and are COPY-SET entries: the archive forms "
        "ARE the transcript and ``sync.COPY_SET_NAMES`` carries both, which is what lets a "
        "compressed session be moved at all (review round 3, M-1)",
    ),
    "local_operator/team_bridge/connector/lock.py": (
        1,
        "``CONNECTOR_LOCK_NAME`` ('connector.lock'): the machine-wide connector "
        "singleton under ``<config>/team_bridge/`` — beside the bridge state "
        "database, the same family as the wake lock's dotted sidecars. Outside "
        "``sessions/``, keyed to a long-lived process rather than to a "
        "conversation, and deliberately dotted so a listing that walks the config "
        "dir cannot mistake it for a user file",
    ),
    "local_operator/session/runtime/stop_ledger.py": (
        1,
        "``SWEEPS_FILE``: the machine-level stop-sweep ledger under ``<config>/logs`` "
        "(beside ``exec-jobs.jsonl``), history about a SWEEP, never a file in a session",
    ),
    # The census document lives BESIDE the session directories (a store-level
    # file), never inside one: it is the audit baseline, not conversation
    # content, so a session travelling between devices carries none of it.
    "local_operator/session/census.py": (
        1,
        "``CENSUS_NAME`` ('.session-census.json'): the store's audit baseline "
        "beside the session directories, never an entry of a session",
    ),
    "local_operator/server/loop_watchdog.py": (
        1,
        "``DUMP_SIGNAL_NAME`` ('SIGUSR2'): the ``signal`` attribute name serve's "
        "watchdog registers faulthandler on, not a pathname or a session entry",
    ),
    "local_operator/server/utils/local_tokens.py": (
        1,
        "``GENERATION_FILENAME`` (``generation``): the per-boot counter beside the serve "
        "records under ``<config>/run/serve`` — machine-local boot state a receiving "
        "device must mint its own, never inherit; not an entry of a session directory",
    ),
    "local_operator/config.py": (
        2,
        "``config.yml``, the store's configuration file, and ``CONFIG_KEY_INVENTORY_NAME`` "
        "('.config-keys.json'), the machine-local inventory of setting paths beside it; "
        "neither travels with a session",
    ),
    "local_operator/clients/radient_cost.py": (
        1,
        "``HEADER_PREFIX`` (``x-radient-cost-``) prefixes an HTTP RESPONSE header "
        "name: the adapter reads the media server's cost block off the wire, and "
        "nothing in this module is an entry of a session directory",
    ),
    # ``STORE_DIRNAME``/``_SESSIONS_DIRNAME`` are the store ROOT's name and the
    # conversations subtree under it, not entries inside a session: they are the
    # names ``paths.py`` declares for the same directories (see the entry above),
    # held here as literals only so ``search_guard`` stays a stdlib-only leaf that
    # can be reasoned about without the config layer. A session directory
    # travelling between devices carries neither.
    "local_operator/tools/search_guard.py": (
        2,
        "``STORE_DIRNAME``/``_SESSIONS_DIRNAME``: the store ROOT's name "
        "(``.local-operator``) and its conversations subtree (``sessions``) — the "
        "directories a session lives UNDER, the same values ``paths.py`` declares",
    ),
    "local_operator/config_watch.py": (1, "the same file, watched"),
    "local_operator/config_migrations.py": (
        1,
        "``LEGACY_STAMP_NAME`` ('.migrations') is the machine-local marker recording "
        "which migrations ran beside ``config.yml``; it never travels with a session",
    ),
    "local_operator/logger.py": (1, "the process log at the store root"),
    "local_operator/tools/harness_import_tool.py": (
        1,
        "``TOOL_NAME`` (``harness_import``) is the model-facing registry key, "
        "not a path or an entry of a session directory; the tool reads foreign "
        "stores through the import adapters and writes transcripts through the "
        "session store, so it owns no copy-set filename.",
    ),
    "local_operator/tools/public_copy.py": (
        3,
        "``TOOL_NAME`` is the model-facing registry key; ``_AUDIT_DIRNAME`` and "
        "``_AUDIT_FILENAME`` name the operator-level public-copy audit log under "
        "``<config>/audit/``. None is an entry of a session directory, and the "
        "copy set must neither carry nor exclude them.",
    ),
    "local_operator/tools/evidence_tool.py": (
        1,
        "``TOOL_NAME`` (``evidence``) is the model-facing registry key, not a path or "
        "an entry of a session directory: the tool writes ONE receipt the child "
        "authored itself into an allow-listed directory of the BOUND WORKTREE "
        "(``EVIDENCE_DIRS``, a tuple, names the checkout's own receipt directories), "
        "so nothing here names a file in the session store and it owns no copy-set "
        "entry for the copy set to carry or exclude.",
    ),
    "local_operator/harness_import/manifest.py": (
        1,
        "``INDEX_NAME`` ('index.json') is the O(1) already-imported cache under "
        "``<config>/imports/``, a machine-local build aid beside the source "
        "manifests — never an entry of a session directory. ``MANIFEST_NAME`` "
        "itself is classified in ``COPY_SET_NAMES``.",
    ),
    "local_operator/agent_profiles.py": (
        3,
        "``SEED_NOTICES_NAME`` (``.seed-notices.json``) and ``SEED_SYNC_LOCK_NAME`` "
        "(``.seed-sync.lock``): the startup notice queue and its write lock at the "
        "CONFIG root, beside ``config.yml``; ``SEED_REVISIONS_NAME`` "
        "(``seed_revisions.json``): the revision ledger inside the packaged "
        "``agent_seeds/`` directory. None is an entry of a session directory.",
    ),
    "local_operator/update.py": (
        3,
        "the distribution name and the PyPI version cache: names in the update "
        "channel, never a file in a session. ``_LEGACY_EPISODE_LABEL_PREFIX``: the "
        "retired episode LaunchAgent label prefix the lop-update sweep matches in "
        "~/Library/LaunchAgents, never a session entry",
    ),
    "local_operator/server/reload.py": (
        1,
        "``_VERIFIED_RECEIPT_NAME`` (``.verified``): an install-generation health "
        "verification receipt under ``<INSTALLROOT>/generations/<id>/``, never an "
        "entry of a session directory.",
    ),
    "local_operator/windows_install.py": (
        2,
        "``swap``: a directory under this machine's INSTALLROOT where a Windows update "
        "keeps the files it replaced, and ``_ROLLED_BACK_DIR`` ('rolledback'): the folder "
        "a rollback moves the replaced version into beside it; build files of one install, "
        "never a session entry",
    ),
    "local_operator/install_transaction.py": (
        7,
        "``install.lock``, ``.install-attempt.json`` and ``.update-operations`` "
        "belong to the node-local INSTALLROOT/generation authority, not a session "
        "directory. Kernel locks and PID/birth-bound build attempts must never "
        "travel with a session move, and ``OPERATION_DIR`` holds the durable "
        "update-operation records for this INSTALLROOT — machine-local recovery "
        "state bound to one install, exactly as untransportable as the lock and "
        "the attempt file beside it. ``V2_OPERATION_DIR`` ('.update-operations-v2') "
        "is the fenced protocol's record namespace under the SAME INSTALLROOT, and "
        "``LEGACY_SIDECAR_NAME``/``V2_SIDECAR_NAME`` ('.update-operation.json', "
        "'.update-operation-v2.json') are sidecars inside an immutable generation "
        "directory (``<INSTALLROOT>/generations/<name>/``). Both are held here as the "
        "single source of truth that ``fenced_operation`` and ``recovery_manifest`` "
        "alias; none is ever an entry of a session directory. ``ARCHIVE_DIR`` "
        "('.update-operations-archive') is where admission rotation retires finished "
        "update-operation records, inside the SAME INSTALLROOT so a retirement is a "
        "same-filesystem rename; it is machine-local recovery state like the record "
        "namespaces, never an entry of a session directory.",
    ),
    "local_operator/procname.py": (
        4,
        "``_SOURCE_MARKER`` ('source') and ``_IMAGE_SIDECAR`` ('image'): the "
        "sidecars a published runtime image carries inside ``<stable root>/runtime/"
        "<build key>[-<flavor>]/``, naming the interpreter it was cloned from and the "
        "signed image's own size/mtime/flavor/identifier. Install-level state about ONE "
        "interpreter build, beside the published image under the lop install root "
        "and outside any session directory; a session travelling between devices "
        "carries neither the image nor its sidecars. ``SIGNING_OPTIN_FILENAME`` "
        "('runtime-signing.json'): the team-signing opt-in ``lop permissions setup`` "
        "writes under the passwd home's config dir, naming a keychain identity of "
        "THIS machine — machine-local consent, never a session-directory entry and "
        "never meaningful on a peer. ``_TEAM_SIGNER_MARKER`` ('signer'): the "
        "organization-signer marker inside the same team runtime tree, install-level "
        "state beside the image, never a session entry",
    ),
    "local_operator/harness/reply_channel.py": (1, "the structured-reply TOOL's name"),
    "local_operator/cross_session.py": (
        1,
        "``SEND_TOOL_NAME``: the ``send`` TOOL's name — an identifier resolved through "
        "the tool registry, never a file in a session directory (the reply-channel/"
        "action-tool precedent)",
    ),
    "local_operator/harness/rows.py": (
        1,
        "``_ASK_TOOL_NAME``: the ``ask`` TOOL's name — an identifier resolved through "
        "the tool registry (the predicate reads it against event/row tool names), "
        "never a file in a session directory (the ``SEND_TOOL_NAME`` precedent)",
    ),
    "local_operator/evaluation/runner/action_tool.py": (1, "the action tool's name"),
    "local_operator/evaluation/action_server.py": (
        2,
        "``SERVER_NAME``: the MCP server's name; ``COMMAND_TOOL_NAME`` ('run_command'): "
        "the MCP command tool's dispatch identifier, not a session-directory entry "
        "or a sync-copy path. Both are the identifier-not-a-path case, matching the "
        "reply-channel and action-tool precedents above",
    ),
    "local_operator/agents.py": (
        1,
        "``_DEFAULT_EXPORT_STEM``: the stem an ``lop agents export`` file is written "
        "under, chosen by that command rather than by a session",
    ),
    "local_operator/info/collect.py": (
        1,
        "``_ENV_CMUX_SOCKET_PATH``: an ENVIRONMENT VARIABLE's name — the identifier-not-a-"
        "path case this file's own docstring names, which a value-shaped rule cannot tell "
        "from a filename",
    ),
    "local_operator/references.py": (1, "a THREAD name for reference reads"),
    "local_operator/hub_sync/runner.py": (
        1,
        "``GRACE_FILE``: the first-run marker under ``<config>/hub/`` — the hub update "
        "runner's own install-level state, beside ``sessions/``, never inside a session",
    ),
    # The push outbox (``hub_sync/outbox.py``): one durable intent/receipt JSON per
    # publication operation under ``<config>/hub/outbox/``, the directory this
    # constant names. It is the install's own crash-recovery journal for IN-FLIGHT
    # hub pushes — keyed by link identity and operation id, bound to this machine's
    # leases, pins and credentials (the sibling of the runner's GRACE_FILE above and
    # of ``install_transaction.OPERATION_DIR``). A session directory travelling
    # between devices carries neither the journal nor its pending operations, and no
    # copy walk of a session can meet it: it is not an entry of a session directory.
    "local_operator/hub_sync/outbox.py": (
        1,
        "``OUTBOX_DIR``: the push outbox under ``<config>/hub/``, beside "
        "``sessions/`` — install-level publication state, never an entry of a session "
        "directory",
    ),
    # The carrier's HASH DOMAIN is not a path: ``TREE_HASH_PREFIX`` is the
    # separator string every tree digest starts with ("skill-tree-v1\n"), the
    # same kind of value as a version tag. The module's real filenames
    # (``SKILL.md``, the archive name) are classified where they live, and no
    # constant here names an entry of a session directory.
    # The org hub eligibility record and its refresh lock: install-level state
    # under ``<config>/hub/`` (``record_path``/``_lock_path``), bound to this
    # machine's sign-in and hub base URL, never an entry of a session directory.
    "local_operator/hub_org/eligibility.py": (
        2,
        "``RECORD_NAME``/``LOCK_NAME`` ('org_catalogue.json', 'org_catalogue.lock'): the "
        "org hub eligibility record and its refresh lock under ``<config>/hub/``, beside "
        "``sessions/`` — install-level account state, never inside a session",
    ),
    # Bundle adoption's dot-prefixed aside is a sibling of a skill folder under
    # ``<config>/skills/`` — the managed skill root, not a session directory.
    "local_operator/hub_sync/service.py": (
        1,
        "``_ADOPT_ASIDE_PREFIX`` ('.adopt-'): the transient ``<config>/skills/.adopt-<alias>-"
        "<hex>`` aside of a bundle adoption, inside the managed skill root beside "
        "``sessions/``, never an entry of a session directory",
    ),
    "local_operator/hub_sync/skill_bundle.py": (
        1,
        "``TREE_HASH_PREFIX``: the tree-hash domain separator, not a pathname",
    ),
    "local_operator/skills/discovery.py": (
        1,
        "``_SKILL_FILE`` (``SKILL.md``): the marker FILENAME looked for inside skill "
        "directories under a skills root — a discovery convention of the skills tree, "
        "never an entry a session directory holds (the config.yml / action-tool "
        "identifier-not-a-path case)",
    ),
    # Aida's own store lives at the CONFIG root (``<config>/aida/``), beside
    # ``sessions/`` rather than inside one: her state, onboarding stamp,
    # escalation tray and ensure lock are this INSTALL's records, and a session
    # directory travelling between devices carries none of them.
    "local_operator/aida/state.py": (
        5,
        "``AIDA_DIRNAME``/``STATE_NAME``/``ONBOARDING_NAME``/``ESCALATE_NAME``/"
        "``LOCK_NAME``: her store under the config root, never an entry of a session",
    ),
    "local_operator/aida/bootstrap.py": (
        1,
        "``ROLE_NAME``: the packaged seed's NAME (an identifier resolved through the "
        "agent registry), not a file in a session directory",
    ),
    # The Librarian is Aida's twin: her store lives at the CONFIG root
    # (``<config>/librarian/``), beside ``sessions/`` rather than inside one.
    # Her state, extras ledger and ensure lock are this INSTALL's records, and a
    # session directory travelling between devices carries none of them.
    "local_operator/librarian/state.py": (
        4,
        "``LIBRARIAN_DIRNAME``/``STATE_NAME``/``EXTRAS_NAME``/``LOCK_NAME``: her "
        "store under the config root, never an entry of a session",
    ),
    "local_operator/librarian/bootstrap.py": (
        1,
        "``ROLE_NAME``: the packaged seed's NAME (an identifier resolved through the "
        "agent registry), not a file in a session directory — the Aida precedent",
    ),
    "local_operator/librarian/proactive.py": (
        2,
        "``ROW_PREFIX``/``EXTRA_ID_PREFIX``: prefixes of AGENT-ROW ids in the "
        "proactive ledger, never filenames or entries of a session directory",
    ),
    "local_operator/tui/librarian_control.py": (
        1,
        "``MODULE_NAME`` (``local_operator.librarian``): a dotted MODULE name the "
        "control plane imports lazily, not a path or a session entry",
    ),
    # The tag store is CONFIG-ROOT presentation state: ``<config>/tags/`` holds
    # the registry and per-session assignments, and ``sidebar-tags.json`` sits
    # beside ``config.yml`` as the grouping toggle. It is the TUI's own view
    # data, never an entry a session directory holds, and a session moved to
    # another device carries none of it.
    "local_operator/tui/sidebar_tags.py": (
        1,
        "``TAG_GROUPS_FILE`` ('sidebar-tags.json'): the grouping toggle at the "
        "CONFIG root beside config.yml, never an entry of a session directory",
    ),
    # The Library's derived catalog and authoritative metadata live under the
    # CONFIG root too: the index is a discardable cache under
    # ``<config>/cache/library/`` and the metadata database is
    # ``<config>/library/library.sqlite3``. Neither is an entry a session
    # directory holds, and a moved session rebuilds its rows from its journal.
    "local_operator/library/index.py": (
        2,
        "``INDEX_DIRNAME``/``INDEX_FILENAME``: the derived catalog cache at "
        "``<config>/cache/library/index.json``, never an entry of a session",
    ),
    "local_operator/library/metadata.py": (
        2,
        "``DB_DIRNAME``/``DB_FILENAME``: the cross-session metadata database at "
        "``<config>/library/library.sqlite3``, never an entry of a session",
    ),
    "local_operator/library/identity.py": (
        1,
        "``ASSET_ID_PREFIX`` (``la_``): the Library asset id's prefix, an identifier "
        "fragment rather than a path — no file carries this name",
    ),
    "local_operator/aida/naming.py": (
        1,
        '``DEFAULT_NAME``: her display name\'s fallback ("Aida"), a human name rather '
        "than a session entry — it matches only this guard's NAME-suffix heuristic: "
        "``aida.name`` lives in config.yml, and the session title it syncs is written "
        "through the session layer's own writers",
    ),
    "local_operator/aida/profile.py": (
        1,
        "``SYSTEM_PROMPT_NAME``: the custom-instructions FILE at the config root, "
        "never an entry of a session directory",
    ),
    "local_operator/providers/oauth/zai.py": (1, "a keychain entry's name, not a path"),
    "local_operator/providers/oauth/kimi.py": (
        1,
        "the device-id file under the agent home, beside the provider's own config",
    ),
    "local_operator/providers/qwencloud_console.py": (1, "a SECRET's name"),
    "local_operator/providers/meta_muse_credentials.py": (
        1,
        "REF_PREFIX is an encrypted provider-secret SQL namespace, not a session "
        "directory entry; neither sealed keys nor account references travel with sessions",
    ),
    "local_operator/providers/bedrock/auth.py": (
        1,
        "SIGNING_NAME is the AWS SigV4 service name ('bedrock'), a request-signing "
        "scope, never a file or session directory entry",
    ),
    "local_operator/providers/bedrock/connection.py": (
        1,
        "REF_PREFIX is the encrypted provider-secret namespace for Bedrock credentials, "
        "not a session directory entry; sealed keys never travel with sessions",
    ),
    "local_operator/mobile/auth.py": (1, "the mobile session COOKIE's name"),
    "local_operator/mobile/seen.py": (1, "the mobile seen-store under the store root"),
    "local_operator/mobile/push_devices.py": (
        1,
        "the mobile push-device registry under the store root",
    ),
    "local_operator/mobile/push_handles.py": (
        1,
        "the mobile push-handle key file under the store root",
    ),
    "local_operator/mobile/push_worker.py": (
        1,
        "``PUSH_WORKER_STATE_NAME``: the mobile push-worker state file under the "
        "config root — not an entry of a session directory",
    ),
    # The relay transfer's receipt store (`mobile/transfer_receipts.py`): machine
    # state about moves, not session content. Its ONE construction site passes
    # `config_dir()` (`mobile/daemon.py`), so the file sits at the config root,
    # beside the seen-store and the push registries — never an entry of a session
    # directory, and never met by a copy walk of one.
    "local_operator/mobile/transfer_receipts.py": (
        1,
        "``TRANSFER_RECEIPTS_NAME``: the relay transfer's receipt store under the "
        "config root, beside the seen-store and the push registries — machine "
        "state about moves, never an entry of a session directory",
    ),
    # The keyed session-start receipt store (`mobile/start_receipts.py`). Its ONE
    # construction site passes `config_dir()` (`mobile/daemon.py`), so the database
    # sits at the config root beside the transfer receipts. It must never travel with
    # a session: a request id replayed from another device's store would resolve to a
    # session that is not on this daemon.
    "local_operator/mobile/start_receipts.py": (
        1,
        "``RECEIPTS_NAME``: the per-installation keyed session-start receipt store "
        "under the config root, beside the transfer receipts — machine state mapping "
        "a request id to THIS daemon's session, never an entry of a session directory",
    ),
    "local_operator/secrets/keys.py": (
        5,
        "``secrets/`` and its registration ticket: the credential store at the config root. "
        "The three ``*_PREFIX`` fragments (``master.key.incoming``, ``master.stage``, "
        "``master.wrapped.incoming``) are STAGING-HALF fragments of a key file, joined to "
        "a key name and never used as a bare session entry",
    ),
    "local_operator/secrets/legacy_env.py": (1, "the legacy credentials file at the store root"),
    "local_operator/secrets/protocol.py": (
        4,
        "the secret broker's socket and lock, plus the roll's temp socket "
        "(``broker.next``) and sentinel (``broker.rolling``) beside them (PR #4389)",
    ),
    "local_operator/session/cleanup.py": (
        7,
        "the cleanup log, the value-hold index and the last-cleanup record (all at the "
        "sessions root), the store marker that gates removal, and ``HANDED_AWAY_DIRNAME`` "
        "— the ``<config>/network/handed-away/`` quarantine a committed mesh move renames "
        "its directory into. That one is a CONFIG-LEVEL directory: it is where a "
        "session tree goes to stop being one, so it can never be an entry of a session "
        "directory. ``TEMPORARY_LOCK_NAME`` is the temporary-chat sweep's cross-process "
        "lock, beside the delegated sweep's at the config root. ``QUARANTINE_DIRNAME`` is "
        "the ``<config>/network/quarantine/`` holding directory a REFUSED mesh recovery's "
        "partial copy is parked in as evidence: config-level, kept, never swept, never "
        "copied or synced (``network/sync.py`` spells the same name; "
        "``test_mesh_origin_relay`` asserts the two agree). None of the seven is a file "
        "a session directory holds",
    ),
    "local_operator/session/delegated_retention.py": (
        6,
        "``STATE_NAME`` (the one-time-notice record) and ``SWEEP_LOCK_NAME`` (the cross-process "
        "sweep lock): the former sits at the sessions root, the latter at the config root; "
        "neither inside a session directory. ``RESCUE_BUNDLE_PREFIX``/``RESCUE_BUNDLE_SUFFIX`` "
        "are the FRAGMENTS of the rescue bundle's name (``reap-rescue-<tree>.bundle``), joined "
        "to a tree's name; the result is written beside that tree inside the pad and is never "
        "a bare session entry. ``CONTENT_MANIFEST_DIRNAME`` is the cleanup-manifest directory "
        "name at the sessions root: the per-session manifest FILES sit under it, and the name "
        "itself can never name a session directory. ``_GIT_HAZARD_DISK_CACHE_NAME`` "
        "('delegated-git-hazards.json') is the machine-local derived stat cache of dirty "
        "scratchpad git hazards and warning cooldowns under ``<config_dir>/cache/``, never "
        "inside a session directory and never synced or copied with a session. "
        "(``ROSTER_NAME`` is a session entry, already classified by the copy set.)",
    ),
    "local_operator/session_factory.py": (
        2,
        "the store-maintenance lock and stamp at the config root",
    ),
    "local_operator/session/archived.py": (1, "the archived-ids list, a store-level record"),
    "local_operator/session/search_index.py": (1, "the search index, a store-level record"),
    "local_operator/session/transcript_index.py": (
        2,
        "the transcript index cache directory under the cache root, a store-level record; "
        "and the tool name whose rows the desktop hides when display.hide_cross_session is "
        "on, a comparison word rather than a path",
    ),
    "local_operator/session/index_read_model.py": (
        2,
        "``_BUILD_LOCK_FILENAME`` ('.build.lock') and ``_LATEST_FILENAME`` ('latest.json'): "
        "derived companion read-model sidecars written under the store cache root "
        "(``read-models/<sid>/``), never inside a session directory",
    ),
    "local_operator/session/prefix_cache.py": (
        2,
        "``_CACHE_DIRNAME`` ('transcript_prefix') and ``_SUFFIX`` ('.prefix.v1.bin'): "
        "derived transcript prefix boot-cache directory and suffix under the store cache root, "
        "never inside a session directory",
    ),
    "local_operator/session/condensed_projection.py": (
        2,
        "``CROSS_SESSION_TOOL_NAME`` ('send') and ``_MCP_PREFIX`` ('mcp__'): tool-name "
        "comparison constants for desktop projection, never paths or session-directory entries",
    ),
    "local_operator/session/retention.py": (
        1,
        "``sessions`` itself: the directory the entries live IN",
    ),
    # The session-tag store's reserved DISPLAY label (``RESERVED_NAME``,
    # ``"Untagged"``): the pseudo-category the UI shows for conversations no tag
    # claims, and the one name a user may not assign. It is a candidate only
    # because it matches the guard's NAME-suffix heuristic (the Aida
    # ``DEFAULT_NAME`` precedent) — a label in the registry's vocabulary, never
    # a file or directory inside a session. The store itself is at
    # ``<config>/tags/``, beside ``sessions/``: its ``"tags"``/``"revision"``/
    # ``"categories.json"`` segments are spelled inline, so they are not
    # constants this derivation sees, and a move carries none of the store.
    "local_operator/session/session_tags.py": (
        1,
        "``RESERVED_NAME`` ('Untagged'): the reserved tag DISPLAY NAME for the "
        "untagged pseudo-category — a label in the registry's vocabulary, never "
        "a path or an entry of a session directory",
    ),
    # The ``artifact_data`` tool's own name (``TOOL_NAME``): a candidate only
    # through the NAME-suffix heuristic. The tool keeps no state on disk — its
    # data lives in the remote claude.ai store — so a move carries nothing.
    "local_operator/tools/artifact_data_tool.py": (
        1,
        "``TOOL_NAME`` ('artifact_data'): the tool's registered name, never a path "
        "or an entry of a session directory",
    ),
    "local_operator/asks/store.py": (
        6,
        "``ASKS_DIRNAME`` (``asks``) and ``SESSIONS_DIRNAME`` (``sessions``): the two "
        "directories the queue's paths are built UNDER, never entries of a session "
        "directory. Plus the four row-id FRAGMENTS (``ask-response-``, ``ask-timeout-``, "
        "``ask-relay-``, the watcher's settle-note row, and ``ask-withdrawn-``, the "
        "display-only row an agent's withdrawal leaves), "
        "joined to a row id and never a bare filename. The third name constant in that "
        "module, ``ASKS_LOG_NAME`` "
        "(``asks.jsonl``), IS an entry of one and is classified instead — it sits in "
        "``sync.COPY_SET_NAMES``, so a session moved with an open ask carries the "
        "question with it.",
    ),
    "local_operator/asks/app_attest.py": (
        1,
        "``ATTEST_RUN_DIRNAME`` ('run/attest'): the attestation socket namespace under the "
        "DEVICE-LEVEL run root (``run_dir(config_root, 'run/attest')`` -> "
        "<config>/run/attest/<session_id>.sock), beside run/session-host and run/mobile and "
        "never an entry of a session directory. Each socket is a live unix listener bound by "
        "THIS machine's runtime process and dialled by THIS machine's signed desktop app; the "
        "peer's signature is checked against a local process, so a copied socket path would "
        "point a receiving node at a listener that does not exist there.",
    ),
    "local_operator/network/pairing_attest.py": (
        1,
        "``LISTENER_NAME`` ('mesh-pairing'): the pairing-approval listener under the same "
        "DEVICE-LEVEL attestation namespace (<config>/run/attest/mesh-pairing.sock), one per "
        "``lop serve`` and never an entry of a session directory. It is the signed desktop "
        "app's dial contract with THIS machine's runtime, so it must not travel with a "
        "session: a copied name would point a receiving node at a listener it never bound. "
        "``SCOPE`` shares the value but names an attestation-table key, not a path, and the "
        "guard does not count it.",
    ),
    "local_operator/session/attachments.py": (
        1,
        "``attachments``: the content-addressed store at the config root. A copy set "
        "carries the blobs a transcript REFERENCES; a directory of this name inside a "
        "session is refused (``sync.unlisted_entries``), because staging it would land "
        "content the store never reads",
    ),
    "local_operator/network/store.py": (
        7,
        "the mesh's own store under ``<config>/network``: catalogue, audit, outbox, "
        "pending, the networks directory and the last-join-attempt record, plus the "
        "``.corrupt`` fragment suffixed onto a quarantined store file",
    ),
    "local_operator/network/projection.py": (1, "the tombstone list under ``network/``"),
    "local_operator/network/skillsync.py": (
        1,
        "``RECEIPTS_NAME`` (``skills-sync.json``): the sender's last-push receipt per "
        "peer at ``<config>/network/``, beside the extraction stage "
        "(``<config>/network/skill-stage``, built inline, not a constant) and next to the "
        "``<config>/skills/`` root it fills -- per-DEVICE config-root state, never an "
        "entry of a session directory (apply refuses any path under ``sessions/``). It "
        "must NOT travel with a session: the receipt describes THIS device's pushes to "
        "its peers, and skills are synced to the config root by their own channel",
    ),
    "local_operator/network/create_keys.py": (
        1,
        "``INDEX_FILENAME`` (``create-keys.json``): the OWNER device's per-device "
        "create-idempotency index under ``<config>/network`` -- it binds a requesting "
        "device's create_key to the session THIS device created, so it describes this "
        "device's mesh state, never an entry of a session directory, and must not "
        "travel with a session",
    ),
    "local_operator/network/relay.py": (
        1,
        "``DELIBERATE_STOP_MARKER`` (``relay-stop-requested.json``): the relay's "
        "deliberate-stop marker at ``<config>/run``, beside ``run/peers`` -- device-local "
        "runtime state about THIS device's supervised relay process, written by a stop "
        "verb and consumed by the relay's exit; never a session entry and never synced",
    ),
    "local_operator/i18n/catalogues.py": (
        2,
        "``CONTEXT_SUFFIX`` (``.context.json``): the suffix of the en-only context "
        "sidecar inside the packaged ``local_operator/i18n/catalogues/`` tree — package "
        "data shipped with the wheel, never an entry of a session directory. "
        "``WIRE_NAMESPACE_PREFIX`` (``wire.``): a namespace-SELECTOR prefix the "
        "per-locale bundle route filters catalogue namespace ids with; it is never "
        "joined to a path or used as a filename",
    ),
    "local_operator/network/audit.py": (
        7,
        "``_ROTATION_MARKER`` (``.gz``): the suffix a rotated audit file carries under "
        "``network/audit`` — a store file, never a session entry. "
        "``AUDIT_LOCK_SUFFIX`` (``.lock``): the sibling ``network/audit.jsonl.lock`` "
        "cross-process append lock — per-device store state beside the log, never a "
        "session entry and never synced. ``AUDIT_PENDING_SUFFIX`` (``.pending``) and "
        "``_PENDING_READY_SUFFIX``/``_PENDING_CLAIM_SUFFIX``/``_PENDING_TEMP_SUFFIX``/"
        "``_PENDING_REJECTED_SUFFIX`` (``.rejected``, a parked entry set aside unread): "
        "the ``network/audit.jsonl.pending/`` directory of rows a discarded writer parked "
        "on a lock timeout, and its file suffixes — device-local, drained into this "
        "device's own log, never a session entry and never synced",
    ),
    "local_operator/network/enrollment.py": (
        1,
        "DIRECTORY_NAME is the device-local network/enrollment-approvals authority "
        "namespace, never a session entry or movable session credential",
    ),
    "local_operator/network/approvals.py": (
        2,
        "the approval store under ``<config>/network/approvals`` (``APPROVALS_DIRNAME``, "
        "``INDEX_FILENAME``): a DEVICE-LOCAL record store beside ``sessions/``, never an "
        "entry of one and never carried in one — a card records THIS device's consent, "
        "so a move must not transport it",
    ),
    "local_operator/profile_proposals.py": (
        2,
        "``PROPOSALS_DIRNAME`` (``profile-proposals``) and its ``AUDIT_FILENAME`` "
        "(``audit.jsonl``): the account-level proposal store under "
        "``<config>/profile-proposals``, beside ``agents/``/``teams/`` — never a "
        "session entry and never carried in one; a proposal targets this account's "
        "profiles and is reviewed in Agents here",
    ),
    "local_operator/network/types.py": (
        1,
        "``PEERS_RUN_DIRNAME`` (``run/peers``): the mesh's run directory under the store root",
    ),
    "local_operator/network/rollouts.py": (
        1,
        "``ROLLOUTS_DIRNAME`` (``rollouts``): the rollout RECORDS directory under "
        "``<config>/network/rollouts`` — a device-local orchestration store beside "
        "the approval store above, never an entry of a session directory and never "
        "carried in one",
    ),
    "local_operator/network/sync.py": (
        7,
        "``network``, ``replicas``, ``staging`` and ``quarantine`` (where a REFUSED "
        "replica recovery is parked as evidence, never copied or synced; the same name "
        "``session/cleanup.py`` declares) under the config root, plus "
        "``attachments`` (see above): the sync plane's own directories. Plus two "
        "fragments: ``.tmp`` (the atomic-write corpse suffix the file above documents) "
        "and ``.json`` (the attachment store's sidecar suffix, never a bare name). The "
        "three ``SUBAGENT_*_PREFIX``/``_SUFFIX`` constants in that module are the "
        "receipt FAMILY's anchors and are classified as such (``COPY_SET_FAMILIES``)",
    ),
    "local_operator/network/credentials/placement.py": (
        3,
        "``placement.json``, ``placement.state.json`` and ``.placement.lock`` under "
        "``network/credentials/<network_id>/``: the broker's per-network record of who owns "
        "a credential and who may borrow it — a store file beside ``sessions/``, never an "
        "entry a session directory holds",
    ),
    "local_operator/network/credentials/lends.py": (
        1,
        "``LENDS_FILENAME`` (``lends.json``) under ``network/credentials/<network_id>/``: "
        "the OWNER's ids-only record of what it lent to which member and until when "
        "(G9), read by ``member rm``'s receipt — DEVICE-LOCAL and never copied to a "
        "peer: it describes this owner's lends, and ``copy_set``/``content_trees`` "
        "walk only ``sessions/<id>/``, so no sync path reaches it",
    ),
    "local_operator/network/credentials/lifecycle.py": (
        3,
        "``lifecycle.json``, ``.lifecycle.lock`` and ``.lifecycle-restriction-overflow.json`` "
        "under ``network/credentials/<network_id>/``: the overflow marker is a device-local "
        "recovery-required restriction that must never travel with a session; "
        "the owner's per-network record of the material generation / login-chain revision "
        "each recipient was told about, and its flock file — per-device owner/recipient "
        "state that must never be copied to another device, a store file beside "
        "``sessions/``, never an entry a session directory holds",
    ),
    "local_operator/network/credentials/sync.py": (
        1,
        "``.sync.lock`` under ``network/credentials/<network_id>/`` (its ``sync.json`` "
        "sibling is not a path-shaped constant the derivation reports): the sync "
        "engine's flock file beside the generation/ack record. The sibling sync.json "
        "also holds copy_versions (local per-recipient/key identity and revision); "
        "neither the ledger nor those CAS fields may be copied to a peer. These are "
        "device-local store files beside ``sessions/``, never session entries",
    ),
    "local_operator/network/credentials/github.py": (
        10,
        "``SELF_REVOKE_BELT_THREAD_NAME`` and ``REVOKE_NOW_THREAD_NAME``: thread names, "
        "not sync paths — the names the revoke belt and revoke-now worker threads run "
        "under so an overrun teardown names them; identifiers, never a file anywhere. "
        "``APP_SECRET_NAME``, ``TOKEN_SECRET_NAME`` and ``MCP_TOKEN_SECRET_NAME``: the "
        "secret-store NAMES the owner's ladder arms and the desktop GitHub integration "
        "token live under (the GitHub App key; the GITHUB_TOKEN-class token; "
        "GITHUB_MCP_TOKEN) — the identifier-not-a-path case this file's docstring names "
        "(the reply-channel/action-tool precedent), never a file in a session directory. "
        "``ENUMERATION_CACHE_NAME`` (``github-pushable.json``): the OWNER's cache of "
        "the repos its own GitHub login can push to, at ``<config>/network/`` "
        "(``network_root``), keyed by token hash and login hint — DEVICE-LOCAL and "
        "never copied to a peer: a borrower receives the narrowed list inside the "
        "grant, never this record, and ``copy_set``/``content_trees`` walk only "
        "``sessions/<id>/``, so no sync path reaches it; "
        "``NARROWING_STATE_NAME`` and ``OWNER_DESIGNATION_MARKER`` are also "
        "device-local ordering/explicit-clear records beneath ``<config>/network/``, "
        "outside every session copy tree, and must never travel to peers; "
        "``TOKEN_CHECK_NAME`` is a fourth such device-local record (what the owner's last "
        "check of its stored token said, for display; no secret in it); "
        "``LIMITED_TOKEN_PREFIX`` is the prefix GitHub gives a fine-grained token, compared "
        "with a value and never a path",
    ),
    "local_operator/network/file_put.py": (
        2,
        "``RECEIVED_DIRNAME`` ('received') is a sub-folder INSIDE ``scratchpad/`` (already "
        "``COPY_SET_TREES``), not an entry of a session directory: a pushed file under "
        "``scratchpad/received/`` travels with the session as an ordinary scratchpad file "
        "(``_tree_entries`` walks it), so no copy-set row is needed. ``PART_SUFFIX`` "
        "('.put.part') names a resumable push's staged part under "
        "<config>/network/staging/files/ beside ``sessions/``: relay staging, never an entry "
        "of a session directory and never copied to a peer.",
    ),
    "local_operator/session/placement.py": (
        2,
        "``network`` again and the handoff journal inside it: both outside ``sessions/``",
    ),
    "local_operator/network/move_queue.py": (
        1,
        "``QUEUE_DIRNAME``: the queued move's directory under ``network/queue/`` — the "
        "relay-owned record keyed by session id (design note §5.4), deliberately "
        "outside ``sessions/`` and never copied",
    ),
    "local_operator/network/mailqueue.py": (
        2,
        "``QUEUE_DIRNAME`` ('mailqueue') and ``FLUSHER_MARKER`` ('.flusher'): the mesh "
        "send queue's directory under ``network/`` and its relay-instance marker — "
        "local-only derived metadata, referenced only inside mailqueue.py, outside "
        "``sessions/``, and named by nothing in sync, the wire, mobility or the relay; "
        "never copied",
    ),
    "local_operator/network/readiness.py": (
        1,
        "``not_on_path`` is a failure-CODE value (the tooling row's state for a tool "
        "that is installed but off the peer's PATH, 2026-10-06) — a machine token, "
        "never a file name; nothing a session directory holds is named by it",
    ),
    "local_operator/session/runtime/presence.py": (
        3,
        "the delivery record and its directory under ``run/desktop``: per-device runtime "
        "machinery",
    ),
    "local_operator/session/runtime/registry.py": (1, "``reaped`` under the runtime's run dir"),
    "local_operator/session/runtime/restart_fence.py": (
        1,
        "``FENCE_NAME`` is the permanent per-device admission-lock inode under "
        "``<config>/run``; it coordinates local processes and is not session content "
        "or state that travels with a conversation",
    ),
    "local_operator/session/runtime/types.py": (
        4,
        "``run``'s per-runtime subdirectories (``run/mobile``, ``run/host``, ``run/serve``): "
        "the runtime plane's own run directories under the store root, plus "
        "``PREWARM_HANDOFF_FILENAME`` ('prewarm-handoff'), the one-shot serve-move "
        "warm-set handoff marker under ``<config>/run/serve/`` beside the serve "
        "records -- never inside a session directory, so no session copy carries "
        "or excludes it",
    ),
    "local_operator/analytics/recorder.py": (
        2,
        "``_RUN_DIRNAME`` (``run``, the same store-root runtime directory as the row "
        "above) and ``_MAINTENANCE_LOCK_NAME`` under it: "
        "``<config root>/run/analytics-maintenance.lock`` is the host-wide election "
        "lock the recorder's hourly retention sweep takes (``maintenance_lock_path``). "
        "An election sidecar at the store root, beside ``sessions/`` rather than "
        "inside a session, and the file is not state anything reads back — it is "
        "created and flocked, so nothing about it belongs to a session's copy set",
    ),
    "local_operator/session/runtime/viewers.py": (
        1,
        "``run/viewers``: where a viewer's attachment record lands, under the store root",
    ),
    "local_operator/tools/group_reaper.py": (
        2,
        "``proc-groups`` under the store root, plus the ``.lock`` suffix on its own lock file",
    ),
    "local_operator/tools/spill.py": (1, "``spill``, where elided tool output is parked"),
    # Declared, not classified: the shell confinement profile only DENIES this suffix
    # to sandboxed children. The files it matches live under the config root
    # (`network/store.py` writes `networks/<id>.secrets.json`), so listing it in the
    # copy set or EXCLUDED_ENTRIES would claim a session entry that never exists.
    "local_operator/tools/confinement.py": (
        1,
        "``_NETWORK_SECRETS_SUFFIX`` ('.secrets.json'): a kernel-deny regex suffix for "
        "``network/networks/<id>.secrets.json`` under the CONFIG dir, never an entry of a "
        "session directory",
    ),
    "local_operator/tools/builtin.py": (
        4,
        "the ripgrep excludes file under the agent home, plus two HOST-id fragments "
        "(``ui``/``bridge``) that name a front end inside a session id, and "
        "``_RESERVED_NOTIFY_KEY_PREFIX`` ('team-bridge-'), an inbox-item KEY prefix the "
        "notify tool refuses (B4b), never a filename",
    ),
    "local_operator/wakes/store.py": (1, "``wakes`` under the store root"),
    "local_operator/wakes/deliveries.py": (1, "``deliveries`` under ``wakes/``"),
    # The rescue ledger (`session/runtime/rescue.py`) is the supervisor's own
    # state at the CONFIG ROOT — `<config>/rescue/<session-id>.json`, a sibling of
    # `wakes/` rather than a child of it, because the wake index globs *.json in
    # its own directory and must never pick a rescue record up. It is this
    # INSTALL's record of a recovery episode (attempts, backoff, breaker
    # history), not an entry of a session directory: a session travelling to
    # another device carries none of it, and the destination's own supervisor
    # builds its own.
    "local_operator/session/runtime/rescue.py": (
        1,
        "``RESCUE_LEDGER_DIRNAME``: the rescue ledger under the store root, beside "
        "``sessions/`` and never inside one",
    ),
    "local_operator/wakes/spooled.py": (1, "``spooled`` under ``wakes/``"),
    "local_operator/wakes/goals.py": (
        1,
        "``GOALS_INDEX_DIRNAME`` ('goals'): flat derived goal-index directory "
        "under ``<config_dir>/wakes/goals/``, never an entry inside a "
        "``sessions/<id>/`` directory",
    ),
    "local_operator/wakes/triggers/__init__.py": (
        4,
        "``triggers``/``pending``/``state.json``/``settings.json``: the trigger "
        "store under ``wakes/``",
    ),
    "local_operator/wakes/triggers/sources/project_staleness.py": (
        1,
        "``NAME``: the source's registry name, not a path",
    ),
    "local_operator/monitors/store.py": (
        1,
        "``monitors`` under the store root: the derived index, the ``wakes`` twin",
    ),
    # ``INDEX_DIRNAME`` and ``CACHE_DIRNAME`` are both spelled ``code_requests``: the
    # derived per-session index under the store root and the scan cache under
    # ``cache/``. Neither is part of a session directory, and both are regenerated
    # from the transcript by the scanner, so a session travelling between devices
    # carries neither value (review round 1, Q3).
    "local_operator/code_requests/ledger.py": (
        2,
        "``code_requests``: the derived index under the store root and the scan cache "
        "under ``cache/`` — the ``monitors`` twin, both regenerable from the transcript",
    ),
    # Files inventory uses the same out-of-session derived-store convention: moving a
    # session carries its journal, never a device-local cache of that journal's file facts.
    # Rebuild on the receiving device so cached absolute paths/stats are not transported.
    "local_operator/session_files/ledger.py": (
        1,
        "``CACHE_DIRNAME`` (``session_files``): regenerable scan cache under "
        "``<config>/cache/session_files/``, never an entry inside a session directory",
    ),
    "local_operator/code_requests/cache.py": (
        1,
        "``_DIRTY_DIRNAME`` (``.dirty``): the session dirty-mark directory under "
        "``<config>/cache/code_requests/`` — cached fetch state, regenerable from the "
        "transcript and the TTLs, and never an entry of a session directory (the "
        "``ledger.py`` / ``monitors`` case; review round 1, F5)",
    ),
    "local_operator/code_requests/detect.py": (
        1,
        "``SELF_TOOL_NAME``: the code-request TOOL's name — an identifier resolved "
        "through the tool registry (the ``reply_channel``/``action-tool`` "
        "identifier-not-a-path case), never a file a session directory holds",
    ),
    "local_operator/monitors/state.py": (
        1,
        "``state`` under ``monitors/``: the per-monitor counters/snapshot directory",
    ),
    "local_operator/web_fetch/service.py": (1, "the fetched-page cache under the store root"),
    "local_operator/team_bridge/link_preview/store.py": (
        1,
        "``STORE_DIRNAME`` ('link_preview_artifacts') is the link-preview ARTIFACT "
        "cache, joined to the CONFIG root by ``PreviewStore.from_config`` exactly as "
        "``web_fetch``'s cache is — it is never an entry of a session directory, so "
        "no session copy carries it and ``EXCLUDED_ENTRIES`` (which names types a "
        "session directory holds) must not claim it. Declaring rather than excluding "
        "is also the honest direction: the bytes are derived state, rebuilt from the "
        "origins that served them, so a per-account blob store is regenerable "
        "content rather than something a move has to preserve.",
    ),
    "local_operator/exec_mode.py": (1, "the exec job journal under the store root"),
    "local_operator/mcp/tool_cache.py": (1, "the MCP tool cache database"),
    # ---- the BROWSER surfaces (their own run directories) ----
    "local_operator/browser_bridge/state.py": (
        2,
        "``run/browser`` and its bridge record ``bridge.json``",
    ),
    "local_operator/browser_bridge/gen_ts.py": (1, "the generated protocol bundle's name"),
    "local_operator/browser_bridge/node_host.py": (
        2,
        "neither is a path: ``EXTENSION_ASSET_PREFIX`` is a GitHub release asset-name "
        "prefix and ``REFUSE_NO_RECORD`` a refusal code. The module's real paths (the "
        "node record, profile and extension dirs under ``<config>/browser/``, the "
        "systemd unit, ``/etc`` repo and policy files) are node-local machine state "
        "built at runtime or absolute, never an entry of a session directory",
    ),
    "local_operator/browser_bridge/daemon.py": (
        2,
        "the daemon's pairing record (``browser/pairing.json``) and the pending file beside "
        "it (``run/browser/pairing-pending.json``): both under the store root",
    ),
    "local_operator/browser_bridge/install.py": (
        1,
        "the default config dirname, as ``paths`` has it",
    ),
    "local_operator/browser_files.py": (
        4,
        "the browser download audit log, the downloads directory beside it, the "
        "recordings directory beside that (clips the agent asked for, never part of a "
        "session's copy set), and the fallback filename stem for a download with no "
        "name of its own",
    ),
    "local_operator/ui_browser/state.py": (
        2,
        "``run/ui-browser`` and its host record ``host.json``",
    ),
    "local_operator/computer_use/state.py": (
        2,
        "``run/computer-use`` and its host record ``host.json`` — machine-local native "
        "companion discovery state under ``<config_dir>/run/computer-use/host.json`` "
        "(mirrors ``ui_browser/state.py``), never entries of a session directory",
    ),
    "local_operator/computer_use/policy.py": (
        2,
        "``POLICY_FILENAME`` (``computer-use-policy.json``) lives at the config root "
        "``<config_dir>/computer-use-policy.json`` and carries this device's user-managed "
        "Computer app block list; never an entry of a session directory. "
        "``_WINDOWS_EXECUTABLE_SUFFIX`` (``.exe``) is a file-name suffix stripped when "
        "comparing app ids against the deny-list and block list; it names no file on disk "
        "and is never an entry of a session directory",
    ),
    "local_operator/computer_use/recording.py": (
        1,
        "``COMPUTER_RECORDINGS_DIRNAME`` ('computer-recordings') is a local config-root "
        "directory (``<config_dir>/computer-recordings/``) for desktop MP4 recordings, "
        "never an entry inside a session directory",
    ),
    "local_operator/computer_use/hud_tool.py": (
        1,
        "``COMPUTER_HUD_TOOL_NAME`` ('computer_hud') is the HUD tool's wire name, stamped "
        "on its ToolResults and sent as Gemini's ``functionResponse.name``; it names no "
        "file and is never an entry of a session directory",
    ),
    "local_operator/ui_browser/backend.py": (
        1,
        "``HEALTH_FAILURE_LOG_NAME`` ('browser-health.log') is the per-DEVICE record of "
        "failed UI-host health probes, written under ``paths.log_dir()`` beside the other "
        "machine logs; never inside a session directory, and device-local by design (it "
        "describes this machine's load and this machine's desktop app pid/port)",
    ),
    # ---- the desktop app's own feeds and the TUI's per-user state ----
    "local_operator/server/interaction_timing.py": (
        1,
        "``LOG_NAME`` ('desktop-interactions.log') records this device's desktop request "
        "timings under ``paths.log_dir()``, never inside a session directory",
    ),
    "local_operator/server/utils/desktop_sessions.py": (
        2,
        "``RESYNC_MARKER`` ('resync') is a desktop-stream WIRE frame type: the bridge "
        "queues it in place of a history frame too large for a subscriber's queue, and "
        "the subscriber loop answers it with a resync snapshot. It names a message on "
        "the socket, never a file, so it is no entry of a session directory. "
        "``PREWARM_HANDOFF_RECORD_FILENAME`` ('prewarm-handoff-record') names the "
        "observe-only handoff outcome record beside that marker in the same run "
        "directory, never inside a session directory either",
    ),
    "local_operator/server/routes/transcription.py": (
        1,
        "``_FALLBACK_SUFFIX`` ('.tmp'): the extension given to an uploaded audio file "
        "with no usable one, inside a per-request ``tempfile.mkdtemp`` directory the "
        "route ``rmtree``s when the call returns — a system temp file, never an entry of a "
        "session directory",
    ),
    "local_operator/server/utils/desktop_feed.py": (
        4,
        "the agent and team directories the desktop app reads (the profile store), plus "
        "``code_requests`` and ``asks``: config-root derived indexes the feed's 1 s "
        "probe stats, not entries inside one session directory",
    ),
    "local_operator/tui/sidebar_pins.py": (
        3,
        "``PINS_FILE``/``UNPINNED_FILE``/``LOCK_NAME``: the sidebar's pinned-session "
        "index, its deliberate-unpin ledger and their write lock, all at the config "
        "root — install-level state, never an entry of a session directory",
    ),
    "local_operator/tui/move_targets.py": (1, "the move dialog's recent-targets list"),
    "local_operator/tui/community_backend.py": (
        1,
        "``SELECTION_FILE`` ('org_selection.json'): the /community page's last-viewed org, "
        "at <config>/community/ — install-level UI state, never an entry of a session "
        "directory, so no session copy carries or excludes it",
    ),
    "local_operator/community/taint.py": (
        1,
        "``BRIDGE_TOOL_NAME`` ('bridge') is the Team Bridge TOOL's registered name, matched "
        "against a journal row's ``tool_name`` to derive community taint (the same shape "
        "as harness/bridge_egress.py) -- not a file or directory name; the taint is "
        "re-derived from the session's own journal, which already travels",
    ),
    "local_operator/tui/resume_click.py": (1, "the desktop app's bundle/binary name"),
    "local_operator/tui/input_decode.py": (
        1,
        "``_MARKER``: a sentinel STRING embedded in a wrapper module's source, not a path",
    ),
    "local_operator/tui/terminal_modes.py": (1, "``_GATE_MARKER``: a terminal-mode latch's name"),
    "local_operator/tui/host_theme.py": (
        1,
        "``NAME``: the theme NAME this module registers with the theme registry when it "
        "derives the host terminal's colours (``theme.register_theme(name=NAME)``, and "
        "``unregister_theme(NAME)`` on a re-entrant boot). An identifier in the theme "
        "registry, not a file a session directory holds. Declared here rather than on "
        "``main`` because this guard does not exist there: the module and the guard meet "
        "only in a merge, which is exactly what the PR's CI runs, so the branch is where "
        "it has to be answered",
    ),
    "local_operator/tui/notifier_app/__init__.py": (
        1,
        "``_MARKER`` (``.build-stamp``): the notifier app's own build stamp, written into its "
        "package directory",
    ),
    "local_operator/spawn/remembered.py": (
        1,
        "``_FILE`` (``last-terminal.json``): the attended-terminal memory, written under "
        "``<config>/notifier/`` — machine-local state about an emulator, never an entry of "
        "a session directory",
    ),
    "local_operator/tui/notify.py": (
        1,
        "``_ACTION_PROBE_FILE`` (``notify-send-actions.json``): the per-binary ``--action`` "
        "probe cache under ``<config>/notifier/`` — machine-local state about an installed "
        "binary, never an entry of a session directory",
    ),
    # ---- the signed helper app the macOS wheel ships ----
    "local_operator/operator/macos/keyagent.py": (
        2,
        "``BUNDLE_NAME``/``EXECUTABLE_NAME``: the Developer-ID-signed ``lop-keyagent.app`` "
        "helper that ships INSIDE the wheel and is run as a one-shot subprocess, so its "
        "bundle and its binary are artefacts of this install (the same class of fact as "
        "``tui/resume_click.py``'s desktop bundle name) rather than entries of any "
        "session directory",
    ),
    # ---- an adapter's own scratch ----
    "local_operator/evaluation/adapters/supervisor.py": (
        1,
        "an evaluation supervisor's rescue file",
    ),
    # ---- target-resident desktop MCP identifiers (never session directory entries) ----
    "local_operator/evaluation/desktop_mcp.py": (
        2,
        "``SERVER_NAME`` ('desktop', MCP server key in mcp.json) and "
        "``DEFAULT_SERVICE_PREFIX`` ('lop-svc', systemd --user unit prefix for "
        "start_service): process/service identifiers, never entries of a session directory",
    ),
    # ---- the session arm's record root (caller-supplied, never a session entry) ----
    "local_operator/evaluation/record_sink.py": (
        1,
        "``SEAL_RESERVE_NAME`` (``seal.reserve``): the pre-allocated seal margin "
        "inside the record root, which ``run_session_episode`` builds as "
        "``config.evidence_root/<episode-id>-<arm-id>`` -- an evidence directory "
        "the caller owns (the benchmark run root), never an entry of a session "
        "directory; a replica re-creates the reserve rather than carrying it",
    ),
    # ---- the turn-supplement feature's rule IDS ----
    "local_operator/supplements/denylist.py": (
        4,
        "``RULE_CONFIG_DIR``/``RULE_NAME``/``RULE_NAME_PREFIX``/``RULE_SUFFIX`` are rule "
        "IDS: the tags ``is_sensitive`` returns and a surface logs to say which class "
        "refused a path (the module's docstring: 'every rule has a stable id'). Bare "
        "words, never entries of a session directory; they trip this guard only because "
        "their constant names end in DIR/NAME/PREFIX/SUFFIX while their values read as "
        "path-shaped spellings",
    ),
    # ---- the turn-supplement sweep: the blob STORE's own layout, none of it an
    # ---- entry OF a session directory
    "local_operator/supplements/sweep.py": (
        3,
        "``.bin``/``.json`` are the attachment store's two file-name SUFFIXES, "
        "suffixed to a digest (``<digest>.bin``/``.json``) and never a bare entry "
        "name: a component blob is carried by the session whose transcript "
        "REFERENCES it, as the ``attachments/<digest>.bin``/``.json`` members "
        "``sync._member_stamps`` derives from ``referenced_attachments_in`` (a "
        "supplement row's ``attachment`` key is that literal reference), so neither "
        "suffix belongs in ``COPY_SET_NAMES`` or ``EXCLUDED_ENTRIES``. "
        "``_SESSIONS_DIRNAME`` (``sessions``) is the conversations subtree the "
        "entries live UNDER -- the same value ``retention.py``/``search_guard.py`` "
        "declare",
    ),
    # ---- ID / KEY FRAGMENTS (widened guard): a ``*_PREFIX``/``*_SUFFIX`` constant is a
    # ---- FRAGMENT joined to some id or key, never a bare entry of a session directory.
    # ---- Each is declared with what it is joined to, so a future keyed session
    # ---- artifact written as a fragment rather than as a family anchor lands here.
    "local_operator/aida/proactive.py": (
        3,
        "Aida's extra/row/trigger ID prefixes, joined to a generated id (``aida-...``) "
        "inside a payload, never a filename",
    ),
    "local_operator/classification/recommend.py": (
        1,
        "``recommend_`` prefixes a generated question id",
    ),
    "local_operator/compaction/cutpoint.py": (
        2,
        "``compaction-elision`` prefixes an elision id inside the transcript payload; "
        "``compaction-carried`` prefixes the synthetic carried-tier row's message id in "
        "the live/replay context, never a filename or session entry",
    ),
    "local_operator/keymap.py": (
        2,
        "``keymap.`` prefixes a config key name, and ``keymap.transcript_`` is the "
        "printable-chord id prefix — the same kind of name, not a path",
    ),
    "local_operator/mobile/peer_send.py": (1, "``peer-`` prefixes a message id"),
    "local_operator/mobile/push_payload.py": (1, "``attention-`` prefixes a push payload key"),
    "local_operator/network/invite.py": (1, "``lop1`` prefixes an invite token string"),
    "local_operator/network/credentials/repair_inbox.py": (
        1,
        "``mesh-repair`` prefixes a notification row's KEY in ``notifications.db`` "
        "(``mesh-repair:<network>:<credential key>:<generation>``, see "
        "``repair_inbox.item_key``): a primary key inside SQLite, never a path on disk "
        "and never a session directory entry, so there is nothing for the copy to carry",
    ),
    "local_operator/notifications/remote_attention.py": (
        4,
        "``remote-done`` and ``remote-notice`` (``DONE_PREFIX``/``NOTICE_PREFIX``) prefix "
        "a forwarded completion's/notice's row KEY in ``notifications.db``: primary "
        "keys inside SQLite, never paths on disk. "
        "``ORIGINS_FILE`` ('remote-attention-origins.json') lives ONLY at the config "
        "root (``_origins_path(root)``, root = the relay's config dir): a per-device "
        "record of which mesh viewers collect this node's forwarded items. It is never "
        "an entry of a session directory and must not travel with one -- a moved "
        "session would carry another device's viewer list to a node those viewers "
        "never collected from. "
        "``BASELINES_FILE`` ('remote-attention-baselines.json', plus its "
        "``.remote-attention-baselines.json.lock`` flock sidecar, derived from the path "
        "rather than a separate constant) likewise lives ONLY at the config root: the "
        "head/origin-side per-device first-contact baselines. It is never a session "
        "directory entry and must not travel with a moved session -- it describes this "
        "device's view of other devices",
    ),
    "local_operator/notifications/remote_park.py": (
        1,
        "``remote-gate`` prefixes a notification row's KEY in ``notifications.db`` "
        "(``remote-gate:<device>:<session>:<kind>``, see ``remote_park.item_key``): a "
        "primary key inside SQLite, never a path on disk and never a session directory "
        "entry, so there is nothing for the copy to carry",
    ),
    "local_operator/secrets/store.py": (
        2,
        "``LOP_PROVIDER_`` and ``LOP_VAULT_DELEGATION_`` prefix secret-store record "
        "names, not paths. The delegation row in particular must never travel: it is "
        "this machine's private signing key for one Team Bridge endpoint",
    ),
    "local_operator/gc_policy.py": (
        1,
        "``GC_LOG_PREFIX`` prefixes this process's slow-GC diagnostic log file "
        "(``gc-pauses-<pid>.log``) written under ``log_dir()``; it is a host-local "
        "log, never an entry of a session directory and never copied with a session",
    ),
    "local_operator/session/attention.py": (
        1,
        "``completion-`` prefixes a provisional attention id",
    ),
    "local_operator/session/runtime/stall_watchdog.py": (
        2,
        "``runtime-stall`` / ``.deadline`` are the halves of the per-pid stall "
        "deadline's name; both are joined to a PID and written under ``log_dir()``, so "
        "neither can name a session directory",
    ),
    "local_operator/session/session.py": (
        1,
        "``send-notice-`` prefixes an entry id inside the transcript's own custom rows",
    ),
    "local_operator/terminals.py": (
        2,
        "``xterm-kitty`` and ``foot`` are TERM values — terminal capability "
        "string prefixes the OSC 8 hyperlink probe matches — never session entries",
    ),
    "local_operator/tui/glyphs.py": (1, "``mcp__`` prefixes a tool name in the glyph table"),
    "local_operator/tui/widgets/editor.py": (
        1,
        "``LOP_SECRET_`` prefixes an environment variable name",
    ),
    "local_operator/variables.py": (
        1,
        "``LOCAL_OPERATOR_`` prefixes an environment variable name",
    ),
    "local_operator/wakes/patience.py": (1, "``patience-`` prefixes a wake id"),
    "local_operator/harness/artifact_ledger.py": (
        2,
        "``.pre_mutation_backups`` and ``.pre_mutation_markup_backups`` are ephemeral "
        "per-turn subdirectories inside ``scratchpad/`` (kept separate so lightweight "
        "markup backups never evict Office backups from the 4-file cap, and both cleaned "
        "on turn end, ``ledger.clear()``, and session close), never top-level entries of "
        "a session directory",
    ),
    "local_operator/secrets/audit.py": (
        1,
        "``.audit-rotate-stamp`` lives inside ``<config_dir>/secrets/`` beside "
        "``store.db``, never inside a session directory",
    ),
    "local_operator/session/open_trace.py": (
        1,
        "``open-trace`` is the top-level ``<config_dir>/open-trace/`` diagnostic trace "
        "directory, never an entry inside a session directory",
    ),
    "local_operator/storage_hygiene.py": (
        4,
        "``backups`` (top-level ``<config_dir>/backups/``), "
        "``storage-hygiene.lock`` / ``storage-hygiene.json`` (under ``<config_dir>/run/``), "
        "and ``.session-logs.lock`` (directly under ``<config_dir>/``, never inside ``sessions/``) "
        "are config-root maintenance paths, never entries of a session directory",
    ),
}


#: Sound prefilter: both `_derived_constants` and `_computed_path_constants`
#: match ONLY module-level Assign/AnnAssign targets matching `_UPPER_NAME` with
#: a `_PATH_SUFFIX` (or `FILENAMES`). Any module without such an assignment line
#: cannot produce a candidate.
_PATH_CONST_CANDIDATE_RE = re.compile(
    r"(?:^|[=;(])\s*_?[A-Z0-9_]*"
    r"(?:NAMES|NAME|FILENAMES|FILENAME|DIRNAME|FILE|DIR|SIDECAR|MARKER|RECORD|STEM|PATH|"
    r"BASENAME|PREFIX|SUFFIX)\b",
    re.MULTILINE,
)


def _derived_constants(source: str, *, tree: ast.Module | None = None) -> dict[str, str]:
    """``constant -> value`` for every module-level path-shaped name constant in ``source``.

    Deliberately syntactic: a module-level assignment of a STRING LITERAL. Aliases
    (``X = OTHER_NAME``) are not followed, because a name that is another name changes
    nothing about whether the value is a session entry — the constant it points at is
    itself a candidate wherever it is defined.
    """
    if tree is None and not _PATH_CONST_CANDIDATE_RE.search(source):
        return {}
    found: dict[str, str] = {}
    parsed = tree if tree is not None else ast.parse(source)
    for node in parsed.body:
        if isinstance(node, ast.Assign):
            targets: list[ast.expr] = list(node.targets)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        if not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if not _UPPER_NAME.match(target.id) or not _PATH_SUFFIX.search(target.id):
                continue
            if _PATH_SHAPED.match(node.value.value):
                found[target.id] = node.value.value
    return found


#: Path-named constants whose VALUE the derivation cannot read: ``module -> {name: why,
#: and which list carries it}``. A computed name is where a value can hide from a
#: syntactic guard, and it is exactly where the archive forms hid (review round 3,
#: M-1: ``ARCHIVE_FILENAMES`` ends in ``FILENAMES`` and is built from the codec table,
#: so neither half of the derivation saw it). Each entry is a DECLARATION, not an
#: exemption: ``test_the_transcripts_archive_forms_are_in_the_copy_set`` asks the owner
#: module for the real values and requires the copy set to carry every one.
_COMPUTED_PATH_CONSTANTS: dict[str, dict[str, str]] = {
    "local_operator/session/compression.py": {
        "ARCHIVE_FILENAMES": (
            "the transcript's archive forms, COMPUTED from ``ARCHIVE_SUFFIXES``, so no "
            "literal exists to derive. They ARE the transcript: ``sync.COPY_SET_NAMES`` "
            "carries both names — a deleting move asks its completeness question "
            "BEFORE the restore, and an archive no list names refuses the move with a "
            "sentence whose remedy is deleting the conversation's only copy — and "
            "``sync.EXCLUDED_ENTRIES`` must never carry them, because excluding the "
            "transcript would let that move proceed without it if a restore failed. "
            "``test_the_transcripts_archive_forms_are_in_the_copy_set`` asks the owner "
            "for the real values and fails if the copy set misses one"
        ),
    },
    "local_operator/library/session_watch.py": {
        "_MAC_INDEXED_FILENAMES": (
            "the fixed tuple of existing session-root filenames statted by "
            "``MacSessionWatch`` during shallow macOS kqueue sweeps (read-only watch "
            "list, never writes new entry types). Every element (``transcript.jsonl``, "
            "``transcript.jsonl.zst``, ``transcript.jsonl.gz``, ``title.json``, "
            "``origin.json``, ``desktop.json`` in ``sync.COPY_SET_NAMES``, and "
            "``subagent-roster.v1.json`` in ``sync.NEVER_COPIED``) is already "
            "classified by the copy set; "
            "``test_mac_session_watch_indexed_filenames_are_all_classified`` verifies "
            "the live tuple stays covered"
        ),
    },
}

#: The computed-name shape the derivation can still make a candidate: a container of
#: FILE NAMES (``ARCHIVE_FILENAMES``). Deliberately ONLY this suffix — a computed
#: singular such as an f-string ``*_NAME`` is ordinary bookkeeping in every module, and
#: making all of them candidates would turn this guard into a second hand-written
#: census of the product. A plural container is different: its whole job is to name
#: files, so it is session-state relevant wherever it lives.
_FILENAMES_NAME = re.compile(r"^_?[A-Z][A-Z0-9_]*FILENAMES$")


def _computed_path_constants(source: str, *, tree: ast.Module | None = None) -> list[str]:
    """Module-level ``*_FILENAMES`` constants in ``source`` whose value is not a literal.

    The half of the derivation that cannot be syntactic (see
    ``_COMPUTED_PATH_CONSTANTS``). ``ARCHIVE_FILENAMES`` is built from the codec table,
    so ``_derived_constants`` — which reads string literals — never saw it; that is the
    coverage hole this file's docstring warns about, and the one that let a compressed
    session refuse to move (review round 3, M-1). A candidate here must be declared by
    name, and the declaration must say which list carries it.
    """
    if tree is None and "FILENAMES" not in source:
        return []
    found: list[str] = []
    parsed = tree if tree is not None else ast.parse(source)
    for node in parsed.body:
        if isinstance(node, ast.Assign):
            targets: list[ast.expr] = list(node.targets)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        for target in targets:
            if isinstance(target, ast.Name) and _FILENAMES_NAME.match(target.id):
                found.append(target.id)
    return found


def _unclassified_in_module(source: str, module: str, *, ignore_row: bool = False) -> list[str]:
    """Names in ``source`` that are neither classified nor declared for ``module``.

    The whole rule, in one place, so the test below and the probe that mutates a source
    string exercise the SAME code rather than two spellings of it. ``ignore_row`` skips
    the module's own blanket ``_DERIVED_DECLARATIONS`` row and keeps its per-name
    computed declarations: that is how the row's COUNT is measured, without the row
    vouching for itself.
    """
    if not _PATH_CONST_CANDIDATE_RE.search(source):
        return []
    tree = ast.parse(source)
    declared = None if ignore_row else _DERIVED_DECLARATIONS.get(module)
    if declared and declared[0] == 0:
        declared = None
    computed_declared = _COMPUTED_PATH_CONSTANTS.get(module, {})
    out: list[str] = []
    for name, value in sorted(_derived_constants(source, tree=tree).items()):
        if _classified(value):
            continue
        if declared:
            continue
        out.append(f"{name}={value!r}")
    for name in sorted(_computed_path_constants(source, tree=tree)):
        if name in computed_declared:
            continue
        out.append(f"{name}=<computed>")
    return out


def _unclassified_everywhere() -> dict[str, list[str]]:
    """``module -> unclassified constant spellings`` for the whole product."""
    root = Path(__file__).resolve().parents[3]
    found: dict[str, list[str]] = {}
    for path in sorted(root.joinpath("local_operator").rglob("*.py")):
        module = str(path.relative_to(root))
        names = _unclassified_in_module(path.read_text(encoding="utf-8"), module)
        if names:
            found[module] = names
    return found


def test_every_path_shaped_constant_is_classified_or_declared() -> None:
    """THE GUARD WITH TEETH: derived from the source, per module, with counts.

    A constant added ANYWHERE in the product makes this fail until it is classified (it
    is an entry of a session directory, so the copy set has to carry it or exclude it with
    a reason) or declared (its module's paths live somewhere else, and the count says how
    many are accounted for). The count is what makes a declaration a statement rather than
    a hole: adding a second constant to a declared module fails until the row is updated,
    and the reason for the new one has to be written down with it.
    """
    offenders: list[str] = []
    for module, names in sorted(_unclassified_everywhere().items()):
        if module in _DERIVED_DECLARATIONS:
            continue
        offenders.append(f"{module}: {', '.join(names)}")
    assert offenders == [], (
        "these modules hold path-shaped constants the copy set does not classify and no "
        "declaration accounts for:\n  "
        + "\n  ".join(offenders)
        + "\n\nAdd each name to sync.COPY_SET_NAMES (it travels with a session), "
        "sync.COPY_SET_TREES (its files travel) or sync.EXCLUDED_ENTRIES (with the reason "
        "it must not), or add the module to _DERIVED_DECLARATIONS with the count and the "
        "reason none of its constants is an entry of a session directory."
    )
    # AND THE OTHER DIRECTION: a declaration whose count has drifted, or which describes a
    # module that no longer has candidates, is a stale row rather than a statement.
    stale: list[str] = []
    for module, (count, reason) in sorted(_DERIVED_DECLARATIONS.items()):
        assert reason.strip(), module
        path = Path(__file__).resolve().parents[3] / module
        if not path.is_file():
            stale.append(f"{module} (no such module)")
            continue
        names = _unclassified_in_module(path.read_text(encoding="utf-8"), module, ignore_row=True)
        if len(names) != count:
            stale.append(f"{module} (declares {count}, holds {len(names)}: {', '.join(names)})")
    assert stale == [], f"declarations that no longer describe the source: {stale}"
    # AND THE COMPUTED DECLARATIONS, the third shape: a path-named constant whose value
    # is built at runtime is invisible to ``_derived_constants``, so it is declared BY
    # NAME. A declared name that no longer exists is a stale row, and one that has no
    # reason is not a statement.
    stale_computed: list[str] = []
    for module, declarations in sorted(_COMPUTED_PATH_CONSTANTS.items()):
        path = Path(__file__).resolve().parents[3] / module
        if not path.is_file():
            stale_computed.append(f"{module} (no such module)")
            continue
        present = set(_computed_path_constants(path.read_text(encoding="utf-8")))
        for name, reason in sorted(declarations.items()):
            if not reason.strip():
                stale_computed.append(f"{module}:{name} (no reason)")
            if name not in present:
                stale_computed.append(f"{module}:{name} (not a computed path constant)")
    assert (
        stale_computed == []
    ), f"computed declarations that no longer describe the source: {stale_computed}"


def test_the_derivation_reports_a_new_constant_in_an_owning_module() -> None:
    """THE MUTATION THE OLD GUARD MISSED, run as a test rather than by hand.

    This is the reviewer's probe verbatim: a brand-new constant appended to the module
    that owns ``goal.json``. The old guard stayed green (7 passed) because it imported a
    hand-written list; the derivation above reports it, and the test asserts BOTH halves —
    that the new name is reported, and that it stops being reported once it is classified.
    A guard whose teeth are only demonstrated in a review round is a guard that will lose
    them again.
    """
    module = "local_operator/resume.py"
    pristine = (Path(__file__).resolve().parents[3] / module).read_text(encoding="utf-8")
    assert _unclassified_in_module(pristine, module) == [], "the real module is already clean"

    mutated = pristine + '\nREVIEW_PROBE_SIDECAR_NAME = "review-probe.json"\n'
    assert _unclassified_in_module(mutated, module) == [
        "REVIEW_PROBE_SIDECAR_NAME='review-probe.json'"
    ]
    # And a constant that IS classified is not noise on this path: the same shape, in the
    # same module, pointing at a name the copy set already carries.
    classified = pristine + '\nREVIEW_PROBE_ALIAS_NAME = "goal.json"\n'
    assert _unclassified_in_module(classified, module) == []


def test_the_derivation_sees_the_spellings_round_3_measured_escaping() -> None:
    """TWO SPELLINGS THE ROUND-2 GUARD LET THROUGH, as cells rather than as a review note.

    MEASURED (review round 3, MINOR 1): ``REVIEW_PROBE_MARKER = "judge.json"`` and
    ``REVIEW_PROBE_NESTED_PATH = "judge/index.json"`` both left the derived guard green (3
    passed) — the first because the name suffix was not in the list, the second because the
    value had to be a single segment. Nothing was lost (the product refuses an unknown
    ``judge.json`` at a session root before a byte is copied), but MAJOR 1's failure mode was
    a session that could not be MOVED, and a constant using a spelling outside the list
    arrives there with the guard quiet. Both are reported now.
    """
    module = "local_operator/resume.py"
    pristine = (Path(__file__).resolve().parents[3] / module).read_text(encoding="utf-8")

    marker = pristine + '\nREVIEW_PROBE_MARKER = "judge.json"\n'
    assert _unclassified_in_module(marker, module) == ["REVIEW_PROBE_MARKER='judge.json'"]

    nested = pristine + '\nREVIEW_PROBE_NESTED_PATH = "judge/index.json"\n'
    assert _unclassified_in_module(nested, module) == [
        "REVIEW_PROBE_NESTED_PATH='judge/index.json'"
    ]

    # THE BOUNDARY OF THE VALUE RULE, pinned so it is a decision rather than a surprise: an
    # ABSOLUTE path and a ``..`` step are not entries of a session directory, and a name with
    # none of the suffixes above is not a candidate (``ACTION_TOOL_NAME`` is a tool).
    for ignored in ('REVIEW_PROBE_ABS_PATH = "/etc/hosts"', 'REVIEW_PROBE_UP_PATH = "../x.json"'):
        assert _unclassified_in_module(pristine + "\n" + ignored + "\n", module) == []


def test_the_transcripts_archive_forms_are_in_the_copy_set() -> None:
    """M-1 / Q-3: every ARCHIVE FORM of the transcript is a COPY-SET name.

    THE HOLE THE DERIVATION COULD NOT SEE. ``compression.ARCHIVE_FILENAMES`` ends in
    ``FILENAMES`` and its value is computed from the codec table, so the syntactic
    guard missed it twice; ``COPY_SET_NAMES`` named only ``transcript.jsonl``. A
    compressed session's body is therefore a file no list accounted for, and
    ``assert_complete`` — which ``mobility._source_prepare`` calls BEFORE anything
    restores the transcript — refused the move of every session past
    ``after_days``, offering to delete the conversation's only copy as the remedy.

    This asks the OWNER for the values instead of trusting a spelling, so a codec
    added to ``ARCHIVE_SUFFIXES`` fails here until the copy set carries its name. The
    direction is pinned too: excluding the archive would let a deleting move proceed
    without the transcript when a restore fails.
    """
    archive_names = set(compression.ARCHIVE_FILENAMES)
    assert archive_names == {"transcript.jsonl.zst", "transcript.jsonl.gz"}
    assert archive_names <= set(sync.COPY_SET_NAMES), (
        "a compressed transcript is the copy set's transcript member: every archive "
        "form must be in sync.COPY_SET_NAMES, missing "
        f"{sorted(archive_names - set(sync.COPY_SET_NAMES))}"
    )
    assert not (archive_names & set(sync.EXCLUDED_ENTRIES)), (
        "the archive forms must never be excluded: a deleting move may not drop the "
        "only copy of the transcript"
    )
    # AND THE THIRD NAME THE SAME PASS LEAVES BEHIND. A crash during compression parks
    # the plain journal under ``.transcript.jsonl.quarantine`` (the verified archive is
    # published first, and ``restore_for_write`` renames it back) — unclassified it
    # refused that session's move exactly as the archive did.
    assert compression.QUARANTINE_NAME in sync.EXCLUDED_ENTRIES
    assert compression.QUARANTINE_NAME not in sync.COPY_SET_NAMES
    # And the recovery path that makes the exclusion safe is still the restore.
    assert compression.QUARANTINE_NAME.startswith(".") and compression.QUARANTINE_NAME.endswith(
        ".quarantine"
    )


def test_mac_session_watch_indexed_filenames_are_all_classified() -> None:
    """Every root filename watched by ``MacSessionWatch`` is already classified."""
    from local_operator.library import session_watch

    unclassified = sorted(
        name for name in session_watch._MAC_INDEXED_FILENAMES if not _classified(name)
    )
    assert unclassified == [], f"unclassified watched session-root filenames: {unclassified}"


# ---------------------------------------------------------------------------
# The round trip: one of every entry type, copied for real
# ---------------------------------------------------------------------------


def _ask(root: Path) -> Any:
    """The owner's half, in process — the same shape ``test_sync.py`` uses."""

    def ask(frame: dict[str, Any]) -> dict[str, Any]:
        phase = str(frame.get("phase") or "")
        session_id = str(frame.get("session_id") or "")
        if phase == "plan":
            return sync.build_manifest(
                root, session_id, have=frame.get("have") if isinstance(frame, dict) else {}
            )
        if phase == "fetch":
            return sync.serve_fetch(
                root,
                session_id,
                plan=str(frame.get("plan_id") or ""),
                name=str(frame.get("name") or ""),
                offset=int(frame.get("offset") or 0),
                limit=int(frame.get("limit") or sync.SYNC_CHUNK_BYTES),
            )
        if phase == "verify":
            return sync.serve_verify(
                root,
                session_id,
                plan=str(frame.get("plan_id") or ""),
                name=str(frame.get("name") or ""),
                prefix_bytes=int(frame.get("prefix_bytes") or 0),
                prefix_digest=str(frame.get("prefix_digest") or ""),
            )
        raise AssertionError(f"unexpected phase {phase!r}")

    return ask


def _every_entry_directory(root: Path, session_id: str) -> Path:
    """One session directory holding ONE of every entry type, each with its own bytes.

    Distinct content per entry so "did it arrive" is a byte comparison rather than a
    presence check, and a tree with a nested directory so the tree half is real.
    """
    directory = root / "sessions" / session_id
    directory.mkdir(parents=True, exist_ok=True)
    for name in sorted(set(_entry_owners()) | set(MEASURED_IN_THE_STORE)):
        if name in sync.COPY_SET_TREES:
            continue
        (directory / name).write_text(f"content of {name}\n", encoding="utf-8")
    # The transcript is JSONL and (in the real product) references attachments, so it
    # gets a real row plus a referenced blob and its sidecar in the shared store.
    ref = "a" * 32
    (directory / "transcript.jsonl").write_text(
        json.dumps({"id": "e1", "type": "image", "attachment": ref}) + "\n", encoding="utf-8"
    )
    store = root / "attachments"
    store.mkdir(parents=True, exist_ok=True)
    (store / f"{ref}.bin").write_bytes(b"blob bytes")
    (store / f"{ref}.json").write_text(json.dumps({"mime_type": "image/png"}), encoding="utf-8")
    tree = directory / "scratchpad"
    (tree / "nested").mkdir(parents=True, exist_ok=True)
    (tree / "notes.md").write_text("notes\n", encoding="utf-8")
    (tree / "nested" / "run.txt").write_text("nested content\n", encoding="utf-8")
    # THE ATTRIBUTION RECEIPT FAMILIES, written through their OWN path builders so
    # this tree cannot drift from the writer, and with distinct bytes per file so a
    # copy that arrives is proven by a byte comparison rather than by presence
    # (reviewer round 2, MINOR 2: enumeration coverage is not transfer proof — the
    # carry spans ``_member_stamps``/``_item_path``/``_destination_for``/``copy_set``).
    for job_id, payload in (
        ("j1", {"version": 1, "artifact": "subagent-lane", "job_id": "j1"}),
        ("j1", {"version": 1, "artifact": "subagent-stop", "job_id": "j1", "deliberate": True}),
    ):
        builder = (
            subagent_ledger.lane_receipt_path
            if payload["artifact"] == "subagent-lane"
            else subagent_ledger.stop_receipt_path
        )
        builder(directory, job_id).write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return directory


def test_a_directory_of_every_entry_type_round_trips(tmp_path: Path) -> None:
    """Copy a directory holding every entry type: each one arrives or is excluded.

    THIS IS THE PROPERTY THAT REPLACES A LIST OF SPECIAL CASES. For every classified
    entry the outcome is asserted in the direction the classification promises —
    byte-identical at the destination for a copied name or a tree file, ABSENT for
    an excluded one — and a name that is neither would fail this test on its
    presence assertion (``copied`` is derived from the two lists, so a name added to
    one of them is exercised without editing this test).
    """
    source = tmp_path / "owner"
    source.mkdir()
    session_id = "b7d1c0ffee42"
    directory = _every_entry_directory(source, session_id)
    dest = tmp_path / "holder"

    sync.sync_from(source, session_id, ask=_ask(source), into=dest)

    for name in sorted(set(_entry_owners()) | set(MEASURED_IN_THE_STORE)):
        arrives = name in sync.COPY_SET_NAMES or name in sync.COPY_SET_TREES
        if name == "transcript.jsonl":
            assert (dest / name).read_bytes() == (directory / name).read_bytes()
            continue
        if name in sync.COPY_SET_TREES:
            # A tree is classified as a DIRECTORY: its own assertions are below, and
            # this is the one entry whose files (not itself) are the copy's members.
            assert (dest / name).is_dir(), f"{name} is a copy-set tree but did not arrive"
            continue
        if arrives:
            assert (dest / name).is_file(), f"{name} is in the copy set but did not arrive"
            assert (dest / name).read_bytes() == (directory / name).read_bytes(), name
        else:
            assert name in sync.EXCLUDED_ENTRIES, name
            assert not (
                dest / name
            ).exists(), f"{name} is excluded ({sync.EXCLUDED_ENTRIES[name]}) but arrived anyway"
    # The tree, including its nested directory, and the referenced blob's sidecar.
    assert (dest / "scratchpad" / "notes.md").read_text(encoding="utf-8") == "notes\n"
    assert (dest / "scratchpad" / "nested" / "run.txt").read_text(encoding="utf-8") == (
        "nested content\n"
    )
    assert (dest / "attachments" / f"{'a' * 32}.bin").is_file()
    assert (dest / "attachments" / f"{'a' * 32}.json").is_file()

    # THE RECEIPTS ARRIVE BYTE-IDENTICAL (reviewer round 2, MINOR 2). The three
    # enumeration cells above prove the classification accepts these names; this
    # proves the COPY agrees with it. The wiring spans four functions, so an
    # enumeration-only assertion would survive a change to any of the three that
    # actually move the bytes. ``assert_complete`` runs first so a regression to the
    # refuse path fails HERE with the refusal rather than as a missing file.
    sync.assert_complete(directory)
    for path in (
        subagent_ledger.lane_receipt_path(directory, "j1"),
        subagent_ledger.stop_receipt_path(directory, "j1"),
    ):
        landed = dest / path.name
        assert landed.is_file(), f"{path.name} was classified but did not transfer"
        assert landed.read_bytes() == path.read_bytes(), path.name


# ---------------------------------------------------------------------------
# Fail closed: an entry nobody classified refuses a DELETING move
# ---------------------------------------------------------------------------


def test_an_unlisted_entry_refuses_a_deleting_move(tmp_path: Path) -> None:
    """``assert_complete`` names it, and the source is untouched.

    The product's answer to "the copy set is behind" has to be a refusal rather than
    a copy-it-and-delete-the-rest, because the alternative is the bug this file
    exists for. The sentence must name the entry, since the person reading it is the
    one who can move or remove it.
    """
    directory = tmp_path / "sessions" / "abc123"
    directory.mkdir(parents=True)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    (directory / "a-file-from-the-future.dat").write_bytes(b"\x00\x01")

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.assert_complete(directory)
    assert refusal.value.code == "unlisted_content"
    assert "a-file-from-the-future.dat" in refusal.value.message
    assert (directory / "a-file-from-the-future.dat").exists()


def test_finder_metadata_does_not_block_a_move_and_is_dropped_at_the_root(
    tmp_path: Path,
) -> None:
    """A Mac session someone browsed in Finder moves (2026-11-13 offload refusal).

    ``lop sessions move d5aaf8ba6ba5 --to lop-remote-node-2 --queue`` refused with
    ``unlisted_content`` for ``.DS_Store``. The root copy is DROPPED (view state, not
    content); inside ``scratchpad/`` the tree travels byte for byte, so it is carried.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    for name in sync.OS_METADATA_NAMES:
        (directory / name).write_bytes(b"\x00\x00\x00\x01Bud1")
    (directory / "scratchpad" / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")

    assert sync.unlisted_entries(directory) == []
    sync.assert_complete(directory)
    plan = _move_manifest(source, "abc123")
    assert "scratchpad/.DS_Store" in plan["trees"]
    for name in sync.OS_METADATA_NAMES:
        assert name not in plan["members"], f"{name} must not be carried"

    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    for name in sync.OS_METADATA_NAMES:
        assert not (dest / name).exists(), f"{name} was dropped, not carried"
    assert (dest / "scratchpad" / ".DS_Store").read_bytes() == b"\x00\x00\x00\x01Bud1"


@pytest.mark.parametrize("shape", ["symlink", "directory"])
def test_os_metadata_names_still_refuse_when_not_a_regular_file(tmp_path: Path, shape: str) -> None:
    """Only the regular file the shell writes is dropped; any other shape still refuses.

    A ``.DS_Store`` symlink at the root is a pointer out of the session, not view
    state, so dropping it silently would be the deletion ``assert_complete`` guards.
    An unknown name beside a real ``.DS_Store`` still refuses too.
    """
    directory = tmp_path / "sessions" / "abc123"
    directory.mkdir(parents=True)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    (directory / "Thumbs.db").write_bytes(b"thumbs")
    (directory / "a-file-from-the-future.dat").write_bytes(b"\x00")
    if shape == "symlink":
        outside = tmp_path / "outside"
        outside.write_bytes(b"x")
        (directory / ".DS_Store").symlink_to(outside)
    else:
        (directory / ".DS_Store").mkdir()

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.assert_complete(directory)
    assert refusal.value.code == "unlisted_content"
    assert ".DS_Store" in refusal.value.message
    assert "a-file-from-the-future.dat" in refusal.value.message
    assert "Thumbs.db" not in refusal.value.message


def test_an_irregular_entry_in_a_tree_refuses_a_deleting_move(tmp_path: Path) -> None:
    """A symlink inside ``scratchpad/`` is not portable data, so a move refuses.

    A symlink's target names a path on the SOURCE device; writing the same text on
    the destination points an agent at a different file (or at nothing). Copying it
    would be a lie and skipping it silently would be a deletion, so the move refuses
    with the path named. Measured on the operator's workstation: 100 of 3,019
    scratchpads hold one.
    """
    directory = tmp_path / "sessions" / "abc123"
    (directory / "scratchpad").mkdir(parents=True)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("elsewhere\n", encoding="utf-8")
    (directory / "scratchpad" / "link.txt").symlink_to(outside)

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.assert_complete(directory)
    assert refusal.value.code == "unlisted_content"
    assert "scratchpad/link.txt" in refusal.value.message

    # The plan reports it too, without failing: a --keep copy carries what it can and
    # leaves the source alone, so it has nothing to lose by skipping it.
    from tests.unit.network.test_sync import seed  # noqa: PLC0415 — the shared fixture

    seed(tmp_path, "abc123")
    plan = sync.build_manifest(tmp_path, "abc123")
    assert "scratchpad/link.txt" in plan["trees_skipped"]
    assert "scratchpad/link.txt" not in plan["trees"]


def test_the_tree_walk_is_bounded_to_the_tree(tmp_path: Path) -> None:
    """A tree entry name cannot escape the tree, and a peer cannot ask for one.

    ``_tree_entry_path`` is the peer-facing guard: names arrive in fetch frames, so
    ``scratchpad/../../etc/passwd`` has to be refused rather than resolved. The
    attachment branch gets the same treatment (``_blob_file_name``), because a
    destination WRITES to the path that name resolves to.
    """
    from local_operator.network.sync import _item_path

    tmp_path.mkdir(parents=True, exist_ok=True)
    session = tmp_path / "sessions" / "abc123"
    session.mkdir(parents=True)
    (session / "scratchpad").mkdir()
    (session / "scratchpad" / "notes.md").write_text("ok\n", encoding="utf-8")

    assert _item_path(tmp_path, "abc123", "scratchpad/notes.md", None) == (
        session / "scratchpad" / "notes.md"
    )
    for escape in (
        "scratchpad/../transcript.jsonl",
        "scratchpad/../../outside.txt",
        "/etc/passwd",
        "scratchpad/",
        "scratchpad/./notes.md",
    ):
        assert _item_path(tmp_path, "abc123", escape, None) is None, escape
    for escape in ("attachments/../../etc/passwd", "attachments/", "attachments/a/b.bin"):
        assert _item_path(tmp_path, "abc123", escape, None) is None, escape


def test_a_copy_does_not_carry_the_store_of_an_unreferenced_blob(tmp_path: Path) -> None:
    """Only blobs the transcript references travel, with their sidecars.

    The store is never pruned, so it accumulates blobs no session uses. Copying the
    whole store would make every move cost the install's entire attachment history
    (and would put another session's content in this one's replica), so the copy set
    is the transcript's own references — and the sidecar travels with its blob, or
    the destination cannot resolve the mime type (review round 1, M-1).
    """
    source = tmp_path / "owner"
    source.mkdir()
    session_id = "c0ffee123456"
    directory = source / "sessions" / session_id
    directory.mkdir(parents=True)
    used, unused = "1" * 32, "2" * 32
    (directory / "transcript.jsonl").write_text(
        json.dumps({"id": "e1", "type": "image", "attachment": used}) + "\n", encoding="utf-8"
    )
    store = source / "attachments"
    store.mkdir()
    for ref in (used, unused):
        (store / f"{ref}.bin").write_bytes(b"bytes")
        (store / f"{ref}.json").write_text("{}", encoding="utf-8")

    dest = tmp_path / "holder"
    sync.sync_from(source, session_id, ask=_ask(source), into=dest)

    assert (dest / "attachments" / f"{used}.bin").is_file()
    assert (dest / "attachments" / f"{used}.json").is_file()
    assert not (dest / "attachments" / f"{unused}.bin").exists()


def test_notification_authority_is_not_transferred_to_a_same_id_replica(tmp_path: Path) -> None:
    from local_operator.notifications.authority import GRANT_NAME, granted, set_grant
    from local_operator.resume import ORIGIN_AGENT_WORKSTREAM, mark_session_origin

    source = tmp_path / "owner"
    session_id = "c0ffee123456"
    directory = source / "sessions" / session_id
    mark_session_origin(directory, ORIGIN_AGENT_WORKSTREAM)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    set_grant(directory, allow=True, reason="synthetic operator request")
    assert granted(directory)
    # Session-id binding alone cannot protect a same-id peer replica. Exercise
    # the real transport, not merely membership in the exclusion dictionary.
    sync.assert_complete(directory)
    destination = tmp_path / "holder" / session_id
    sync.sync_from(source, session_id, ask=_ask(source), into=destination)
    assert (destination / "origin.json").is_file()
    assert not (destination / GRANT_NAME).exists()
    assert not granted(destination)
    assert granted(directory)


def test_copy_instance_versions_stay_in_the_device_local_ledger(tmp_path: Path) -> None:
    from local_operator.network.credentials import sync as credentials_sync

    source = tmp_path / "owner"
    session_id = "c0ffee123456"
    directory = source / "sessions" / session_id
    directory.mkdir(parents=True)
    (directory / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    with credentials_sync.mutate("n_test", source) as state:
        state.record_dispatch(
            "d_member",
            "secret:TEST",
            gen=1,
            digest=credentials_sync._DIGEST_PREFIX + "a" * credentials_sync._DIGEST_HEX_LENGTH,
            at=100.0,
        )
    ledger = credentials_sync.SyncState.load("n_test", source)
    assert ledger.copy_version("d_member", "secret:TEST") is not None
    assert "copy_versions" in json.loads(ledger.path.read_text(encoding="utf-8"))
    destination = tmp_path / "holder"
    sync.sync_from(source, session_id, ask=_ask(source), into=destination)
    assert not (destination / "network" / "credentials" / "n_test" / "sync.json").exists()
    assert not any(path.name == "sync.json" for path in destination.rglob("*"))


# ---------------------------------------------------------------------------
# The shapes the REAL store has, which a census of constants cannot show
# ---------------------------------------------------------------------------
#
# Measured on the operator's store (11,115 session directories, 2026-09-24): 137 sessions
# refused to move. 121 of them held a symlink inside ``scratchpad/``, 17 held a directory
# an agent created at the session root, and 2 held a ``*.tmp`` file left by a writer that
# died mid-rename. Every one of those is a session a person works in, so "correct to
# refuse" is not an answer: each shape gets a rule, and the rules are these four tests.


def _seeded(root: Path, session_id: str = "abc123", *, rows: int = 3) -> Path:
    """A session holding the whole copy set, from the shared fixture in ``test_sync``."""
    from tests.unit.network.test_sync import seed  # noqa: PLC0415 — the shared fixture

    return seed(root, session_id, rows=rows)


def _move_manifest(root: Path, session_id: str) -> dict[str, Any]:
    """The plan a DELETING move gets: its transcript whole, like the product's."""
    return sync.build_manifest(root, session_id, whole_transcript=True)


def test_a_directory_at_the_session_root_travels(tmp_path: Path) -> None:
    """An agent-made directory at the root is CONTENT, classified by what it is.

    The census names them: ``notes``, ``drafts``, ``workspace``, ``qa-1443``, ``bench``,
    ``pr1334``, … — 17 sessions. A copy set that refuses them is a copy set that cannot
    move the sessions people actually work in, so a directory is carried as a tree, its
    regular files and its carried links with it. A FILE of an unknown name is still
    refused (``test_an_unlisted_entry_refuses_a_deleting_move``): a name is something a
    reader keys on, a container is not.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    (directory / "notes").mkdir()
    (directory / "notes" / "todo.md").write_text("finish the move\n", encoding="utf-8")
    (directory / "notes" / "nested").mkdir()
    (directory / "notes" / "nested" / "deep.txt").write_text("deep\n", encoding="utf-8")

    sync.assert_complete(directory)  # a DELETING move is allowed to proceed
    plan = _move_manifest(source, "abc123")
    assert "notes/todo.md" in plan["trees"]
    assert "notes/nested/deep.txt" in plan["trees"]

    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    assert (dest / "notes" / "todo.md").read_text(encoding="utf-8") == "finish the move\n"
    assert (dest / "notes" / "nested" / "deep.txt").read_text(encoding="utf-8") == "deep\n"


def test_a_cache_directory_is_excluded_and_reported(tmp_path: Path) -> None:
    """A bytecode or test-runner cache is derived state: not copied, not refused.

    Copied it would be pure cost (the real store has a ``.pytest_cache`` of hundreds of MB
    in a session's own tree), refused it would make a session unmovable because an agent
    once ran ``pytest`` in it. It is REPORTED in the plan instead, so "why did that not
    come across?" is answered by the document.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    (directory / ".pytest_cache" / "v" / "cache").mkdir(parents=True)
    (directory / ".pytest_cache" / "v" / "cache" / "lastfailed").write_text("{}\n")

    sync.assert_complete(directory)
    plan = _move_manifest(source, "abc123")
    assert ".pytest_cache/v/cache/lastfailed" not in plan["trees"]
    assert plan["trees_excluded"] == [".pytest_cache"]

    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    assert not (dest / ".pytest_cache").exists()


def test_a_tmp_leftover_does_not_make_a_session_unmovable(tmp_path: Path) -> None:
    """A crash artifact is not content, and it must not block a move forever.

    Every atomic writer here writes ``<name>.<pid>.tmp`` beside its target and renames it
    (``session/runtime/registry._staged_write``, ``resume``'s sidecars). A writer killed
    mid-rename therefore leaves one behind — measured in two of the operator's sessions
    (``.subagent-roster.v1.json.<rand>.tmp`` and ``title-scan.<pid>.tmp``) — and with no
    rule for it, the session could never be moved again without the user finding a hidden
    file. The leftovers are named in the plan and left behind, not copied: they are a
    partial write of something the destination will write itself.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    (directory / ".subagent-roster.v1.json.n2f_mr71.tmp").write_text("{}", encoding="utf-8")
    (directory / "title-scan.79786.tmp").write_text("{}", encoding="utf-8")
    (directory / "goal.json.4242.tmp").write_text("{}", encoding="utf-8")

    sync.assert_complete(directory)
    plan = _move_manifest(source, "abc123")
    assert plan["transients"] == [
        ".subagent-roster.v1.json.n2f_mr71.tmp",
        "goal.json.4242.tmp",
        "title-scan.79786.tmp",
    ]

    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    assert not (dest / "goal.json.4242.tmp").exists()


def test_a_symlink_inside_the_session_travels_as_a_relative_link(tmp_path: Path) -> None:
    """6,629 of the operator's scratchpad links point inside their own session.

    pytest's ``*-current`` links, a venv's ``bin/python3``: all of them are the session's
    own files, so refusing them refused 121 sessions for a link that means the same thing
    anywhere. CARRIED, as a link — never as a copy of what it points at (that would
    duplicate a whole subtree under a second name) — with an absolute spelling rewritten
    RELATIVE, because the store root on the destination is a different path, and on
    another device a different machine's home.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    (directory / "scratchpad" / "link.txt").symlink_to("notes.md")
    (directory / "scratchpad" / "absolute.txt").symlink_to(directory / "scratchpad" / "notes.md")
    (directory / "dangling-out.txt")  # not a session member at all: see the sibling test

    sync.assert_complete(directory)
    plan = _move_manifest(source, "abc123")
    carried = dict(plan["links"])
    assert carried["scratchpad/link.txt"] == "notes.md"
    assert (
        carried["scratchpad/absolute.txt"] == "notes.md"
    ), "an absolute inside link is made relative"
    assert "scratchpad/link.txt" not in plan["trees"], "a link is not a file member"

    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    link = dest / "scratchpad" / "link.txt"
    assert link.is_symlink(), "the destination holds a LINK, not a copy of its target"
    assert os.readlink(link) == "notes.md"
    assert (dest / "scratchpad" / "absolute.txt").is_symlink()
    assert os.readlink(dest / "scratchpad" / "absolute.txt") == "notes.md"
    assert link.read_text(encoding="utf-8") == "the operator's notes", "and it still resolves"


def test_a_symlink_out_of_the_session_refuses_a_deleting_move(tmp_path: Path) -> None:
    """341 links point outside their session, and those still refuse — with the link named.

    This is the shape the module's own docstring has always argued about: the text names a
    path on THIS device (a scratch checkout, ``/var/folders``), so on the destination it
    resolves to a different file or to nothing, and an agent following it reads something
    the owner never referenced. Refusing names the link and what to do; the 84 sessions
    affected are the price of not writing a lie into the copy.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("not this session's\n", encoding="utf-8")
    (directory / "scratchpad" / "out.txt").symlink_to(outside)

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.assert_complete(directory)
    assert refusal.value.code == "unlisted_content"
    assert "scratchpad/out.txt" in refusal.value.message

    # A --keep copy is not a delete, so it carries what it can and leaves the rest.
    plan = sync.build_manifest(source, "abc123")
    assert "scratchpad/out.txt" in plan["trees_skipped"]
    assert "scratchpad/out.txt" not in plan["trees"]


def test_a_socket_or_fifo_in_a_tree_is_reported_and_never_refused(tmp_path: Path) -> None:
    """A fifo or socket holds no data: the payload is in the process that made it.

    A tmux socket left by a killed rig (measured in five of the operator's sessions, plus
    two fifos) is a crash artifact of the same family as a ``*.tmp``: nothing is lost by
    leaving it, and refusing made those sessions permanently unmovable. Reported in the
    plan so the decision is visible.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    os.mkfifo(directory / "scratchpad" / "probe.fifo")

    sync.assert_complete(directory)
    plan = _move_manifest(source, "abc123")
    assert plan["trees_unportable"] == ["scratchpad/probe.fifo"]

    dest = tmp_path / "holder"
    sync.sync_from(source, "abc123", ask=_ask(source), into=dest)
    assert not (dest / "scratchpad" / "probe.fifo").exists()


def test_a_store_directory_inside_a_session_is_refused(tmp_path: Path) -> None:
    """``attachments/`` at a session root is not a blob store and not content.

    The store lives at the config root, so this name inside a session is something else —
    and it is the one NAME (not a directory in general) a copy must not guess about, since
    the adopter resolves blobs through the store and would carry content nothing reads.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    (directory / "attachments").mkdir()
    (directory / "attachments" / "stray.bin").write_bytes(b"bytes")

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.assert_complete(directory)
    assert "attachments" in refusal.value.message


def test_a_symlinked_content_tree_is_refused_and_reported(tmp_path: Path) -> None:
    """A TREE NAME THAT IS A LINK IS REFUSED, and the plan says so.

    MEASURED BEFORE THE FIX (review round 3, MAJOR). ``unlisted_entries`` decided by NAME
    first, so a session whose ``scratchpad`` was a symlink was skipped there (the name is in
    ``COPY_SET_TREES``) and never walked (``content_trees`` does not walk a link, correctly):
    the plan reported ``trees: []`` and ``trees_skipped: []``, the deleting move committed,
    and the source directory went WITH THE LINK INSIDE IT. Nothing needs to be live for that
    to be loss — the link is the session's own pointer to the user's tree — and it is
    reachable by pointing ``scratchpad`` at another volume, which is what somebody with a
    1 GB scratchpad does.

    REFUSED RATHER THAN CARRIED, deliberately: a copy carries a session's own trees, and this
    link's target is by construction outside the session (a link INSIDE one is carried by the
    tree walk, as its sibling cells measure). Carrying it would either write a link that
    resolves to nothing on the destination, or copy a tree in under a name the user did not
    choose — both worse than a sentence naming the link.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    elsewhere = tmp_path / "other-volume"
    (elsewhere / "scratchpad").mkdir(parents=True)
    (elsewhere / "scratchpad" / "notes.md").write_text("the operator's notes\n", encoding="utf-8")
    shutil.rmtree(directory / "scratchpad")
    (directory / "scratchpad").symlink_to(elsewhere / "scratchpad")

    with pytest.raises(sync.SyncRefused) as refusal:
        sync.assert_complete(directory)
    assert refusal.value.code == "unlisted_content", refusal.value
    assert "scratchpad" in refusal.value.message
    assert "symlink" in refusal.value.message, (
        "the sentence must name the SHAPE: the copy set DOES carry scratchpad, so 'this "
        "build does not carry it' sends a person to the wrong place"
    )

    # THE PLAN REPORTS IT, which is what made the hole invisible: a plan saying ``trees: []``
    # and ``trees_skipped: []`` about a scratchpad cannot be read to find out why a session
    # will not move.
    plan = sync.build_manifest(source, "abc123")
    assert plan["trees_skipped"] == ["scratchpad"], plan["trees_skipped"]
    assert [name for name in plan["trees"] if name.startswith("scratchpad/")] == []

    # The target is untouched, and so is the session's own pointer to it.
    assert (elsewhere / "scratchpad" / "notes.md").is_file()
    assert (directory / "scratchpad").is_symlink()


def test_a_symlinked_store_file_keeps_its_exclusion(tmp_path: Path) -> None:
    """The shape rule is about what a copy CARRIES, and an excluded name is not carried.

    The narrow half of the fix, pinned so the next round cannot widen it by accident:
    ``mesh.json`` is excluded because the destination writes its own (the ownership stamp),
    so a session whose stamp happens to be a link is not refused — it is excluded for the
    reason the exclusion already states. Refusing it would newly block a session for a name
    whose bytes this build never copies.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source)
    outside = tmp_path / "stamp.json"
    outside.write_text("{}\n", encoding="utf-8")
    stamp = directory / "mesh.json"
    if stamp.exists():
        stamp.unlink()
    stamp.symlink_to(outside)

    sync.assert_complete(directory)
    plan = sync.build_manifest(source, "abc123")
    assert "mesh.json" not in plan["trees_skipped"]


def test_a_fetch_does_not_re_hash_the_copy_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE COST FIX, as a property rather than a stopwatch reading.

    Every fetch used to re-derive the whole copy set's digest — including ``scratchpad/``,
    which is where a session's big files live — so a move's cost was O(bytes x chunks): an
    8 MB scratchpad took 2.6 s and a 32 MB one 38.7 s (review round 2, MAJOR 2). Now the
    digests are taken once when the plan is built and each chunk is validated with a
    ``stat``. Measured here by counting hashes: the count at the end of a multi-chunk pull
    is the count the plan itself produced, however many chunks crossed the wire.
    """
    source = tmp_path / "owner"
    source.mkdir()
    directory = _seeded(source, rows=3)
    # Three chunks' worth, so the count below is a real span and not one call.
    (directory / "scratchpad" / "big.bin").write_bytes(os.urandom(3 * sync.SYNC_CHUNK_BYTES + 7))

    hashes: list[str] = []
    real = sync._stream_digest

    def counting(path: Path) -> str:
        hashes.append(str(path))
        return real(path)

    monkeypatch.setattr(sync, "_stream_digest", counting)
    dest = tmp_path / "holder"
    result = sync.sync_from(source, "abc123", ask=_ask(source), into=dest)

    chunks = (3 * sync.SYNC_CHUNK_BYTES + 7) // sync.SYNC_CHUNK_BYTES + 1
    assert chunks >= 4, "the file must cross several chunks for this to mean anything"
    assert len(hashes) <= len(set(hashes)) + 1, (
        f"{len(hashes)} hashes for {len(set(hashes))} distinct members: the fetch path is "
        "re-hashing members instead of validating them with one stat"
    )
    assert (dest / "scratchpad" / "big.bin").stat().st_size == 3 * sync.SYNC_CHUNK_BYTES + 7
    assert result["ok"] is True


# ---------------------------------------------------------------------------
# The keyed FAMILIES: the child-attribution receipts (review round 1, MAJOR 1)
# ---------------------------------------------------------------------------


def _receipt_dir(root, session_id: str = "abc123"):
    """A session directory holding the two receipt families."""
    from local_operator.session import subagent_ledger as ledger

    directory = sync.session_dir(root, session_id)
    directory.mkdir(parents=True, exist_ok=True)
    ledger.write_lane_receipt(
        directory,
        ledger.build_lane_payload(
            job_id="j1",
            label="lane",
            agent_role="",
            child_session_id=session_id,
            parent_session_id="p",
            parent_job_id=None,
            started_at=1.0,
        ),
    )
    ledger.write_stop_receipt(
        directory,
        ledger.build_stop_payload(
            job_id="j1",
            label="lane",
            child_session_id=session_id,
            parent_session_id="p",
            actor="parent-hub",
            mechanism="cancel",
            reason="stop",
        ),
    )
    return directory


def test_receipt_families_are_classified_by_anchored_prefix_and_suffix(tmp_path) -> None:
    """The family rule is anchored on BOTH ends, so it cannot swallow a stranger."""
    assert sync.in_copy_set_family("subagent-lane-0e38bb686170.v1.json")
    assert sync.in_copy_set_family("subagent-stop-0e38bb686170.v1.json")
    # An EMPTY middle is not a member: the anchors must not degrade into "any name
    # starting with the prefix", which is how a family rule turns into a catch-all.
    assert not sync.in_copy_set_family("subagent-lane-.v1.json")
    assert not sync.in_copy_set_family("subagent-lane-0e38bb686170.json")
    assert not sync.in_copy_set_family("subagent-lane-0e38bb686170.v1.json.bak")
    assert not sync.in_copy_set_family("runtime-stop.json")
    assert not sync.in_copy_set_family("transcript.jsonl")


def test_a_deleting_move_of_a_session_holding_receipts_is_not_refused(tmp_path) -> None:
    """THE REGRESSION THIS FAMILY EXISTS FOR: the guard is fail-closed on any name it
    cannot account for, and a STOP RECEIPT IS PERMANENT, so before the family every
    session that ever stopped a child refused to move — with "delete the evidence" as
    the only remedy the sentence offered. Pinned against the real ``assert_complete``
    (the deleting move's own call), not a re-implementation of it."""
    directory = _receipt_dir(tmp_path)
    assert sync.unlisted_entries(directory) == []
    sync.assert_complete(directory)  # must not raise


def test_a_keeping_copy_carries_the_receipts(tmp_path) -> None:
    """The other half: only a DELETING move calls ``assert_complete``, so without the
    family a ``--keep`` move silently left the receipts behind and the destination read
    the child as orphaned. ``copy_set`` is what both move halves enumerate."""
    _receipt_dir(tmp_path)
    names = sync.copy_set(tmp_path, "abc123")
    assert "subagent-lane-j1.v1.json" in names
    assert "subagent-stop-j1.v1.json" in names


def test_a_symlink_wearing_a_receipt_name_is_still_refused(tmp_path) -> None:
    """The family carries REGULAR FILES only, and the refusal path agrees: a link
    dressed as a receipt is not a receipt, and the two halves of the rule must not
    disagree about that."""
    directory = tmp_path / "sessions" / "abc123"
    directory.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "elsewhere.json"
    outside.write_text("{}")
    os.symlink(outside, directory / "subagent-lane-j1.v1.json")
    assert sync.unlisted_entries(directory) == ["subagent-lane-j1.v1.json"]
    assert sync.family_entries(directory) == []


def test_the_approval_sidecar_is_classified_and_never_copied(tmp_path: Path) -> None:
    """A session that used approvals.json must still be movable.

    The sidecar is a real file at the session root, so leaving it unclassified
    made `assert_complete` refuse every move of such a session with
    `unlisted_content` and offer "delete the record" as the remedy. It is
    classified as NEVER_COPIED instead: the move is allowed and the copy starts
    without the source conversation's consent.
    """
    from local_operator.session.approval_policy import OVERRIDE_FILENAME, write_override

    session_dir = tmp_path / "sessions" / "s1"
    session_dir.mkdir(parents=True)
    (session_dir / sync.TRANSCRIPT_NAME).write_text("")
    write_override(session_dir, "auto")
    assert (session_dir / OVERRIDE_FILENAME).is_file()

    assert sync.unlisted_entries(session_dir) == []
    sync.assert_complete(session_dir)  # no SyncRefused
    assert OVERRIDE_FILENAME in sync.NEVER_COPIED
    assert OVERRIDE_FILENAME not in sync.copy_set(tmp_path, "s1")


def test_profile_backup_before_images_are_origin_local_for_copy_and_move(tmp_path):
    from local_operator.profile_scope import PROFILE_BACKUPS_DIRNAME

    directory = tmp_path / "sessions" / "s1"
    backup = directory / PROFILE_BACKUPS_DIRNAME / "receipt.json"
    backup.parent.mkdir(parents=True)
    backup.write_text('{"before": "origin-private"}')
    (directory / sync.TRANSCRIPT_NAME).write_text("")
    sync.assert_complete(directory)  # deleting move classification, not a fake non-session name
    assert PROFILE_BACKUPS_DIRNAME in sync.NEVER_COPIED
    assert not any(
        name.startswith(PROFILE_BACKUPS_DIRNAME) for name in sync.copy_set(tmp_path, "s1")
    )
    assert backup.read_text() == '{"before": "origin-private"}'


@pytest.mark.parametrize(
    "snippet",
    [
        'X = 1; SESSION_FILE = "session.json"\n',
        '(SESSION_FILE) = "session.json"\n',
        'X = 1; SESSION_FILE: str = "session.json"\n',
    ],
)
def test_path_const_prefilter_matches_semicolon_and_parenthesized_assigns(snippet: str) -> None:
    """Regression guard: `_PATH_CONST_CANDIDATE_RE` matches every module-level Assign/AnnAssign."""
    assert _derived_constants(snippet) == {"SESSION_FILE": "session.json"}
