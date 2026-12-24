"""The wire: encodings, the key schedule, the AEAD record codec, framing.

One module owns every byte that crosses a peer link, because the security of a
hand-rolled protocol comes from pinning each byte in one place. The primitives
are Ed25519, X25519, HKDF-SHA256 and AES-256-GCM, all from ``cryptography``
(already a dependency of the secret store); **no cryptographic primitive is
implemented here** — this is composition, and every domain-separation string,
salt and nonce derivation is spelled out rather than improvised.

WHY NOT TLS. Python's stdlib ``ssl`` exposes no certificate verification
callback, so mutual TLS with per-device certificates is not expressible without
either a per-network CA (whose private key every member would hold, which cannot
distinguish devices and whose revocation would be no better than the epoch check
the mesh needs anyway) or ``CERT_NONE`` (encryption without authentication).
Framing, multiplexing, keepalive, reconnect and backpressure have to be written
either way, because the payload is a deadline-bound, coalescible event stream
rather than a byte stream.

THE IMPORT RULE. ``cryptography`` is imported inside the functions that need it.
This module is imported by ``local_operator/network/cli.py`` for argument
registration on the CLI startup path, and the repository's import-graph guard
exists precisely to stop that path growing a crypto stack.

ENCODINGS, AND WHICH ONE FOR WHAT:
* unpadded base64url for binary material on the wire — public keys, epoch keys,
  nonces, tags, signatures. Never hex where size matters.
* Crockford base32 (lowercase, ``I``/``L``/``O``/``U`` excluded) for anything a
  HUMAN transcribes: invite ids when printed, device fingerprints, and the
  160-bit transcript fingerprint. Never base64 where a person types.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import socket
import time
import zlib
from dataclasses import dataclass
from typing import Any, Literal

from local_operator.network.types import HandshakeRefusal, LinkPhase, MeshRefusal

# ---------------------------------------------------------------------------
# Limits and timing defaults (module-level beside their readers, per AGENTS.md's
# "adding a configuration key" rule: one default, one home)
# ---------------------------------------------------------------------------

#: A handshake frame is JSON on one line and nothing in the ceremony comes close
#: to this; the cap exists so a peer cannot make the listener buffer without
#: limit before any authentication has happened.
#:
#: A PRE-AUTH BOUND, AND ONLY THAT: it does not bound the relay's loopback control
#: socket, whose replies are post-auth, peer-to-peer and grow with the mesh (a
#: federated catalogue is one row per session per device). That path reads under
#: ``dial.MAX_SESSION_FRAME_BYTES``, through ``dial.LineReader`` — see
#: ``relay.control_request`` — and applying THIS number to it is what made a busy
#: mesh's listing report a wedged relay (QA round 8, Q-R8-1).
MAX_HANDSHAKE_LINE = 16 * 1024

#: A single AES-GCM record's plaintext ceiling. Checked against the LENGTH
#: PREFIX before a byte is allocated, so an 8 MiB claim followed by four bytes of
#: traffic is a close rather than an allocation.
MAX_RECORD_BYTES = 8 * 1024 * 1024

#: Keepalive cadence and the idle budget that closes a link.
KEEPALIVE_S = 30.0
LINK_IDLE_S = 120.0

#: Reconnect backoff bounds: 1 s floor with ±25 % jitter, capped at
#: ``RECONNECT_MAX_S`` and reset by a successful handshake. A link is only ever
#: established by a fresh handshake — there is no resume and no session ticket.
RECONNECT_MIN_S = 1.0
RECONNECT_MAX_S = 60.0
RECONNECT_JITTER = 0.25

#: How long a RELIABLE producer waits for its op before failing it with a
#: sentence rather than dropping it.
OP_WAIT_S = 10.0

#: Per-link queue budget: frames first, then bytes; whichever bites first. The
#: DROPPABLE class is coalesced down first, so a peer that is two seconds behind
#: costs one pending projection rather than four hundred stale repaints.
QUEUE_FRAMES = 256
QUEUE_BYTES = 8 * 1024 * 1024

#: How many unanswered RELIABLE ops a peer may have in flight before it gets one
#: ``error: net_backpressure`` and then a close. Unbounded inbound queues are how
#: a peer turns a relay into swap.
MAX_INFLIGHT = 64

#: Live links this relay will hold. Sized for the spine's real topologies
#: (1-3 peers) with room for a few networks on one device; a relay that is being
#: dialled by two hundred devices is a problem the operator needs to see, not one
#: to absorb.
MAX_LINKS = 32

#: Per-direction role bytes, used BOTH as the transcript's role byte and as the
#: record AAD's direction byte. One alphabet, so a reader cannot misread one for
#: the other.
ROLE_DIALER = b"D"
ROLE_LISTENER = b"L"

Role = Literal["dialer", "listener"]

RECORD_AAD_PREFIX = b"lop-mesh-rec-v1\x00"
LOCAL_PREFIX_LEN = 4  # uint32_be length prefix on every record

#: Link feature strings. A feature is used only when BOTH sides advertise it;
#: absent means "old peer" and unknown is ignored, which is what lets a new
#: capability ship without moving either protocol version.
#: Advertised together with its receiver and sender: an old peer negotiates
#: neither and receives no lifecycle kinds; its finite-grant path is unchanged.
CREDENTIAL_LIFECYCLE_V1 = "credential-lifecycle-v1"
CREDENTIAL_CATALOGUE_METADATA_V1 = "credential-catalogue-metadata-v1"
#: The consent reconciler's placement PUSH (``credentials/reconcile.py``). A DISTINCT
#: feature from the lifecycle one on purpose: ``credential-lifecycle-v1`` shipped in
#: v0.71.3 with no handler for ``net_broker kind=placement origin=consent_reconcile``,
#: so a peer that negotiated only the lifecycle string answers the push with a
#: not-implemented refusal (brokerless) or merges it through the legacy, unvalidated
#: pull path (broker present). The owner therefore sends the push only when BOTH ends
#: advertised THIS string, and it is advertised only by builds that ship the handler
#: (``reconcile.member_placement_push``). Never reuse a shipped capability string for
#: a new frame kind.
CREDENTIAL_PLACEMENT_PUSH_V1 = "credential-placement-push-v1"
#: The owner's push of an EXPLICIT share's placement row to its new holder
#: (``credentials/share_push.py``), sent by ``lop network credential share`` so the
#: share lands in one round trip instead of on the holder's next pull. DISTINCT from
#: ``credential-placement-push-v1``: that string's receiver (``reconcile.accept_push``)
#: admits only consent-derived native-OAuth rows and refuses an MCP or store-secret
#: row as ``not_owner``, so reusing it would send a frame every shipped peer rejects.
#: A peer without this string is simply not pushed to; its own pull still converges.
CREDENTIAL_SHARE_PUSH_V1 = "credential-share-push-v1"
#: The CONDITIONAL placement pull (``credentials/client.pull_placement``). A member's
#: cadence asks every peer for its placement document on the tick, and an idle mesh
#: therefore paid a full document (a 1.3-1.4 KB ack at six members) for an answer whose
#: content was "nothing changed" — 57 % of an idle six-member link's bytes when measured
#: on a loopback mesh, which is why this exists. With this string negotiated the asker
#: sends ``if_digest`` (the digest of the rows it already holds FROM that peer) and the
#: owner answers ``{unchanged: true, digest}`` (~150 B) when its own rows hash to the
#: same value; every other case still gets the full document. A DISTINCT feature from
#: both push strings above, on the rule that no shipped capability string is reused for
#: a new frame kind: a build that advertises ``credential-placement-push-v1`` but
#: predates this one answers the pull exactly as it always did and is never sent a field
#: it does not know.
CREDENTIAL_PLACEMENT_DIGEST_V1 = "credential-placement-digest-v1"
#: The owner's RENEW NUDGE on (re)connect (``credentials/renew_push.py``): when a link
#: to a holder comes up, or the owner wakes with links that survived, the owner tells
#: the holder "ask me again now" for the keys it lends it, and the holder's relay asks
#: through its ordinary grant path. WHY: the 24 h offline hold restarts only on a fresh
#: grant, and an idle node never asks, so a daily owner login did not keep it working.
#: A distinct string (no shipped capability is reused for a new frame kind): a peer
#: without it is not nudged and keeps counting from its last own ask, as before.
CREDENTIAL_RENEW_PUSH_V1 = "credential-renew-push-v1"
#: The working-set move gate (``mobility.request_move``; docs/design/move-working-set.md
#: §11.1): the ``workset_preflight``/``workset_probe`` phases of ``net_session_move`` and
#: the ``dry_run``/``working_set`` fields of a local move request.
SESSION_MOVE_WORKSET_V1 = "session-move-workset-v1"
#: The gate above, PLUS a manifest that finds the folders a session created or worked in
#: through bash and its subagents. A separate string because a v1 relay answers the same
#: request with "no working files" for those and then moves away from them.
SESSION_MOVE_WORKSET_V2 = "session-move-workset-v2"
#: An offload destination can echo its invite's attempt token (``mobility``).
#: Additive: older links omit this string, older readers ignore it, and no op
#: or member grant changes shape.
SESSION_MOVE_ATTEMPT_V1 = "session-move-attempt-v1"
#: A destination that can stage a session TREE (parent + settled subagent children)
#: in one move transaction (``network/tree_move.py``). A source holding a session
#: with children refuses a peer without it before anything moves; a childless
#: session ignores it.
SESSION_MOVE_TREE_V1 = "session-move-tree-v1"
#: The idle-only remote stop (``net_session_stop_idle``; ``relay._op_session_stop_idle``).
#: WHY A SEPARATE, NEGOTIATED NAME: the legacy ``net_session_stop`` runs the owner's
#: full kill-switch ladder, whose rungs may SIGTERM and SIGKILL, so an agent tool that
#: promises "idle-only, no signal" may never send it. This string says the far side
#: serves the owner-local atomic idle latch (``control.stop_session(graceful_only=True)``)
#: as its own op. A requester checks it on the LINK before sending anything (and on
#: its own relay's record before asking that relay): an older owner never advertised
#: it, so it is refused with nothing sent rather than handed a frame it cannot honour.
#: Additive: no grant, role or op changes shape; the op reuses the ``stop`` capability.
SESSION_STOP_IDLE_V1 = "session-stop-idle-v1"
#: Only a V2 viewer can receive the closed team-restore claim on the existing
#: catalogue. The retired V1 desktop-create contract did not authorize this
#: network-wide projection; neither it nor older viewers get a prose fallback.
REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V2 = "remote-attention-team-not-attached-v2"
LINK_CAPABILITIES: tuple[str, ...] = (
    "mesh-net-v1",
    "session-mobility-v1",
    SESSION_MOVE_ATTEMPT_V1,
    SESSION_MOVE_TREE_V1,
    "credential-broker-v1",
    # The refresh delegation's advertisement (manager ruling on review R1-4: this
    # is an INTERPRETATION of the signed design's §3.9 "no wire.py change" line,
    # not an amendment to it — that line exists to stop the wire PROTOCOL being
    # renegotiated, and a capability nobody advertises makes the node's entry
    # point permanently answer `unsupported`). ADDITIVE ONLY: `negotiate_capabilities`
    # intersects the two lists, and the hello/challenge parsers read `caps` as
    # opaque strings, so a peer that does not know this name ignores it and the
    # link is unchanged. Spelled in `credentials.types.REFRESH_CAP_STRING`; the
    # two are pinned together by a test.
    "credential-refresh-v1",
    CREDENTIAL_LIFECYCLE_V1,
    CREDENTIAL_CATALOGUE_METADATA_V1,
    CREDENTIAL_PLACEMENT_PUSH_V1,
    CREDENTIAL_SHARE_PUSH_V1,
    CREDENTIAL_PLACEMENT_DIGEST_V1,
    CREDENTIAL_RENEW_PUSH_V1,
    "compute-pool-v1",
    "peer-readiness-v1",
    "mcp-defs-v1",
    # The mesh skill sync (``skillsync.py``); see SKILLS_SYNC_V1 below.
    "skills-sync-v1",
    "memory-sync-v1",
    "memory-item-512",
    "memory-quota-v2",
    "pair-offer-v1",
    "mesh-update-v1",
    "mesh-restart-v1",
    "zlib-records-v1",
    # THIS BUILD'S LISTENER SIGNS ITS WELCOME AND ITS DIALER REQUIRES THAT PROOF
    # (``handshake.verify_welcome``, mesh-listener-auth). DIAGNOSTIC ONLY: it never
    # gates enforcement — the dialer requires the proof whatever the challenge
    # advertises, so stripping this string downgrades nothing. It lets ``peers``
    # say which members verify listeners. ``MESH_PROTOCOL_VERSION`` is NOT bumped,
    # so an old dialer still links to a new listener (the update path).
    "listener-proof-v1",
    # THE COMPLETE PEER-SOURCE CONTRACT'S STORED-READ HALF. Advertised by every
    # build that can serve typed source purposes (metadata/payload/availability)
    # on the stored-history op, and it is what a viewer's relay checks BEFORE
    # forwarding the new fields: an OLD peer never advertised it, and asking
    # anyway would be a request the far side answers with its familiar page —
    # which a complete viewer must never mistake for a complete result. Named
    # here so the tuple, the ask condition and the tests read ONE spelling.
    "peer-journal-source-v1",
    # The remote peek (``network/peek.py``): see SESSION_PEEK_V1 below.
    "session-peek-v1",
    # Its search continuation cursor; see SESSION_PEEK_SCAN_BEFORE_V1 below.
    "session-peek-scan-before-v1",
    # THE WORKING-SET MOVE GATE (docs/design/move-working-set.md §11.1; review R1,
    # round 1). Advertised on the relay's own peer record as well as on links, and
    # read by ``mobility.request_move`` BEFORE it forwards ``dry_run`` or a consent:
    # a relay that predates the gate (one left running across an update) ignores
    # both and performs a real, ungated move — so a CLI newer than its relay must
    # refuse rather than send them. Additive: an older peer ignores the string.
    SESSION_MOVE_WORKSET_V1,
    SESSION_MOVE_WORKSET_V2,
    # The idle-only remote stop; see SESSION_STOP_IDLE_V1 above.
    SESSION_STOP_IDLE_V1,
    # Owner-folded mobile history/projection; never infer this schema from a
    # legacy journal page whose entries use the desktop transcript vocabulary.
    "mobile-session-read-v1",
    # Turn-supplement (Highlights) bytes on that same owner-folded read; see
    # MOBILE_SESSION_SUPPLEMENTS_V1 below.
    "mobile-session-supplements-v1",
    # Conditional member-table pull; see MEMBER_LIST_DIGEST_V1 below for why.
    "member-list-digest-v1",
    # Change-only member tables permit a long anti-entropy interval, without
    # sending optional fields to builds that still rely on the 30-second pull.
    "member-list-push-v1",
    # The single-file pull (``files.py``'s ``net_file_get``); see MESH_FILE_V1.
    "mesh-file-v1",
    # The single-file PUSH (``file_put.py``'s ``net_file_put``); see MESH_FILE_PUT_V1.
    "mesh-file-put-v1",
    # A peer session's Files index (``file_index.py``'s ``net_session_files``).
    "mesh-file-index-v1",
    # Origin-only completion/notice fields on catalogue rows; see
    # REMOTE_ATTENTION_V1 below.
    "remote-attention-v1",
    REMOTE_ATTENTION_TEAM_NOT_ATTACHED_V2,
    # Paged/searched catalogue reads; see REMOTE_CATALOG_PAGE_V1 below.
    "remote-catalog-page-v1",
    # The operator's device presents its signed onboarding decision; see
    # OPERATOR_BINDING_V1 below.
    "operator-binding-v1",
    # A one-session catalogue lookup (``net_catalog`` + ``session_id``); see
    # REMOTE_CATALOG_SESSION_ID_V1 below.
    "remote-catalog-session-id-v1",
)
MESH_NET_V1 = "mesh-net-v1"
#: Catalogue rows carry ``attention``/``notices`` (and ``attention_unknown`` when
#: the owner's completion read failed) for the session's ORIGIN
#: (``notifications/remote_attention``). An owner stamps them only on a link
#: whose viewer advertised this, so an older viewer — which would parse the keys
#: as nothing, or forbid them on a strict model — receives the exact row shape it
#: always did. Named here so the tuple above, the owner's condition and the tests
#: read ONE spelling of the string.
REMOTE_ATTENTION_V1 = "remote-attention-v1"
#: ``net_catalog`` honours an optional ``session_id`` and answers only that
#: session's row (0 or 1, byte-identical to its row in the full listing) instead
#: of every row. Why: a viewer's ``peer_session_facts`` asks about ONE session —
#: the remote pilot's ``RemoteOwner.locate`` before every bind — yet answered it
#: from a full mesh-wide catalogue fan-out; measured 2026-11-25, 232 rows took
#: 11.56 s of the 12 s ``LISTING_PROBE_BUDGET_S``, and one overrun made a LIVE
#: session read as unowned ("could not start a runtime"). A viewer sends the
#: field only on a link advertising this, so an older owner keeps receiving the
#: exact frame it always did (and answers with its full rows, which the viewer
#: then filters itself). Additive: no new op, no grant.
REMOTE_CATALOG_SESSION_ID_V1 = "remote-catalog-session-id-v1"
#: ``net_catalog`` honours optional ``limit``/``cursor``/``query`` frame fields
#: (``RelayServer._catalog_page``): one page of the viewer's rows past the
#: unpaged answer's ``CATALOG_SCAN_LIMIT`` stored cap, with ``next_cursor`` and
#: ``total``, or the owner's own store search over those rows. A viewer sends
#: the fields only to an owner advertising this; an older owner would ignore
#: them and answer the capped list, which a viewer must never present as the
#: complete answer to a paged or searched ask.
REMOTE_CATALOG_PAGE_V1 = "remote-catalog-page-v1"
#: Longest ``net_catalog`` cursor or query an owner accepts. A minted cursor
#: is ~80 characters (base64 of an offset and one session id); a search is a
#: few words. Anything longer is a client that concatenated something.
CATALOG_PAGE_MAX_TOKEN = 512
#: ``net_operator_binding`` (``network/operator_binding.py``): the operator's Mac
#: presents the onboarding decision the operator already signed, so a node can
#: forward asks/notices of sessions STARTED on it to that device. A peer without
#: it is never sent the op, and a node only treats a link as the operator's while
#: that link advertises it — an old Mac degrades to "shown on this node only".
OPERATOR_BINDING_V1 = "operator-binding-v1"
#: The complete peer-source stored-read capability (``relay.py``'s source
#: purposes). The runtime-record half of the same promise lives in
#: ``session/runtime/types.PEER_JOURNAL_SOURCE_CAPABILITY`` — one string, two
#: negotiated surfaces (relay link and runtime record), never a role/grant.
PEER_JOURNAL_SOURCE_V1 = "peer-journal-source-v1"
#: The peer-readiness op's capability (``readiness.py``). It is advertised by
#: every build that ships ``net_readiness``, and it is what a viewer's relay
#: checks before asking: an OLD peer never advertised it, and asking anyway
#: would be a request the far side answers with a not-implemented refusal it
#: had to compose. Named here so the tuple above, the slice's ask condition
#: and the tests read ONE spelling of the string.
PEER_READINESS_V1 = "peer-readiness-v1"
#: The MCP server-definition sync's capability (``mcpdefs.py``). Advertised by
#: every build that ships ``net_mcp_defs``; a sender checks it BEFORE its first
#: request, so an old peer never has to compose a not-implemented refusal it
#: did not ask to make. Named here so the tuple above, the push's ask condition
#: and the tests read ONE spelling of the string.
MCP_DEFS_V1 = "mcp-defs-v1"
#: The user-skill sync's capability (``skillsync.py``). Advertised by every build
#: that serves ``net_skills``; the sender checks it BEFORE its first request, so a
#: peer that predates skill sync is reported ``peer_too_old`` with its remedy and
#: never asked an op it would have to refuse.
SKILLS_SYNC_V1 = "skills-sync-v1"
#: The remote peek's capability (``network/peek.py``: ``net_session_peek``).
#: Advertised by every build that can answer a peek from its own journal with
#: the local readers; a viewer's relay checks it BEFORE asking, and a peer
#: without it is answered ``unsupported`` so the caller falls back to the
#: live-display tail and names why, instead of composing a not-implemented
#: refusal on the far side.
SESSION_PEEK_V1 = "session-peek-v1"
#: The remote peek's search continuation (``scan_before``; #5064 review F3).
#: Advertised by every build whose owner honours the cursor. A viewer's relay
#: forwards ``scan_before`` only to an owner advertising it: an older owner
#: ignores unknown fields and would answer the NEWEST window again, which a
#: walk would mistake for the next older one. Refused by name instead.
SESSION_PEEK_SCAN_BEFORE_V1 = "session-peek-scan-before-v1"
MEMORY_SYNC_V1 = "memory-sync-v1"
#: The 512-content-token memory item cap (``memory.ITEM_TOKENS``). Advertised by
#: every build whose ``validate_fact`` accepts it. A peer WITHOUT it still refuses a
#: fact over 256 wire tokens, and a refused fact fails its whole batch and leaves a
#: permanent sequence gap, so ``network.memory.batch`` withholds such a fact from
#: that peer as a content-free skip and everything else keeps flowing. The skip
#: advances that peer's cursor, so the withheld revision is NOT re-sent after the
#: peer updates; a later revision of the fact (or a generation reset) carries it.
MEMORY_ITEM_512 = "memory-item-512"
#: Content-token quota accounting and non-stalling receiver apply: a peer that
#: advertises this charges ``current.tokens`` in content tokens (matching
#: ``validate_fact``) and does not enforce token quotas on replicated ``apply_ops``
#: batches (preventing dual-95% sync deadlocks and mixed-cap stalls). A sender
#: pushing to a peer WITHOUT it rewrites legacy wire-token quota refusals to
#: ``peer_too_old`` with an actionable ``lop-update`` prompt. Additive; no new op.
MEMORY_QUOTA_V2 = "memory-quota-v2"
#: The mesh rolling-updates capability (``meshupdate.py``; mesh-rolling-
#: updates.md §5). Advertised by every build that ships ``net_update``; the
#: origin checks it BEFORE its first request, so a member that predates this
#: feature never has to compose a refusal it did not ask to make — it is
#: recorded ``predates_rolling_updates`` and the existing "update it there"
#: path applies. Named here so the tuple above, the slice's ask condition and
#: the tests read ONE spelling of the string.
MESH_UPDATE_V1 = "mesh-update-v1"
#: Peer-initiated relay recovery (meshrestart.py). Distinct from the update
#: feature: a peer that can install builds but predates this op must get a clear
#: local-remedy refusal, never an unknown-op hang or a restart it cannot report.
MESH_RESTART_V1 = "mesh-restart-v1"
#: The single-file pull (``network/files.py``; mesh-file-transfer.md S1). Advertised
#: by every build that serves ``net_file_get``; the puller checks it BEFORE its first
#: request, so a peer that predates file transfer is answered with an update hint
#: here rather than asked an op it would refuse as unknown — and never silently
#: answered by some other route (the base64-through-the-model path this replaces is
#: what corrupted bytes).
MESH_FILE_V1 = "mesh-file-v1"
#: The single-file PUSH (``network/file_put.py``; mesh-file-transfer.md S2). A SEPARATE
#: string from :data:`MESH_FILE_V1` on purpose: a build with the pull and without the
#: push advertises the first only, and a pusher that took ``mesh-file-v1`` as proof of
#: the second would ask it ``net_file_put`` and get the relay's unknown-op answer
#: instead of the named "update that device". Checked BEFORE the first request.
MESH_FILE_PUT_V1 = "mesh-file-put-v1"
#: Turn-supplement bytes (a Highlight's component document, featured file or sound)
#: over the owner-folded mobile read: ``peer_session_history`` with
#: ``mobile_session_read="supplement"`` (``mobile/remote_sessions.py``). It adds no op,
#: only a purpose on ``net_session_history``. BOTH ends check it — the viewer before
#: forwarding and the owner before serving — so an owner that predates it is
#: answered ``unsupported`` (the phone's 409 ``remote_unsupported``, "Update
#: <owner>") instead of reading a purpose it would refuse as a protocol error.
MOBILE_SESSION_SUPPLEMENTS_V1 = "mobile-session-supplements-v1"
#: A peer session's Files index (``network/file_index.py``; remote-files-parity.md §2).
#: Checked by the viewer BEFORE asking, so an owner that predates it is answered with
#: ``peer_update_required`` (the desktop says "update <device>") rather than asked an op
#: it would refuse as unknown — and never answered by a viewer-side scan.
MESH_FILE_INDEX_V1 = "mesh-file-index-v1"
#: The pair ceremony's share list (``handshake.pair_offer_frame``). Advertised by
#: every build that SENDS or READS ``net_pair_offer``; the owner checks it against
#: the joiner's hello before sending, and the joiner's bounded drain checks it
#: against the owner's challenge before reading — so a build that never heard of
#: it both sends and reads NOTHING, and the ceremony is byte-identical to today's.
#: That both-sides rule is the whole version gate (``MESH_PROTOCOL_VERSION`` does
#: not move); an old peer ignores the unknown string, which the mixed-build cells
#: pin.
PAIR_OFFER_V1 = "pair-offer-v1"
#: Record compression (see "Record compression" below). Unlike the op
#: capabilities above it changes the BYTES of records rather than which ops exist,
#: so it is the one capability the codec itself consumes: ``Handshake.codec``
#: enables compression on a link only when BOTH ends advertised this string.
ZLIB_RECORDS_V1 = "zlib-records-v1"
#: The conditional member-table read (``relay._op_member_list``). WHY: every live
#: link re-pulls the WHOLE member table every 15 s in each direction at the floor
#: (``relay.MEMBERSHIP_PULL_MIN_INTERVAL_S``; a settled link now backs off towards
#: ``relay.MEMBERSHIP_PULL_MAX_INTERVAL_S``, halving that rate) and on a settled mesh
#: the answer is the same table every time — measured on the two-relay rig 2026-11-08
#: at 1.43 KB per reply with 2 members (below the compression threshold) and ~0.79 KB
#: compressed with 6, i.e. ~17 MB per link per day at that floor rate for no
#: information. A puller
#: that negotiated this string sends ``if_digest`` (its own
#: ``relay.member_sync_digest``) and a server whose table hashes the same answers
#: ``unchanged`` with no rows. GATED BOTH WAYS: a build without the string never
#: sends ``if_digest`` and keeps getting full tables, and a peer without it is
#: never sent one, so a mixed mesh pulls exactly as before.
MEMBER_LIST_DIGEST_V1 = "member-list-digest-v1"
#: Full member-table notifications on the existing membership read opcode.
#: They share its authorization and merge rules; removals still use net_epoch.
MEMBER_LIST_PUSH_V1 = "member-list-push-v1"


# ---------------------------------------------------------------------------
# Encodings
# ---------------------------------------------------------------------------

_CROCKFORD = "0123456789abcdefghjkmnpqrstvwxyz"


def b64u(data: bytes) -> str:
    """Unpadded base64url — the only encoding for binary material on the wire."""
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def unb64u(text: str) -> bytes:
    """Decode unpadded base64url, tolerating padding a peer added by hand."""
    padded = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def crockford(data: bytes) -> str:
    """Lowercase Crockford base32, unpadded.

    Crockford's alphabet drops ``I``, ``L``, ``O`` and ``U`` so a transcribed
    string cannot be misread for a digit or a rude word — which is the whole
    reason a human-facing value uses it instead of base64.
    """
    bits = 0
    value = 0
    out: list[str] = []
    for byte in data:
        value = (value << 8) | byte
        bits += 8
        while bits >= 5:
            bits -= 5
            out.append(_CROCKFORD[(value >> bits) & 0x1F])
    if bits:
        out.append(_CROCKFORD[(value << (5 - bits)) & 0x1F])
    return "".join(out)


def canonical_json(payload: Any) -> bytes:
    """The one serialisation the transcript and every signature commit to.

    Sorted keys, no whitespace, UTF-8: canonical, so two implementations that
    disagree about nothing still produce the same bytes.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def hex64(data: bytes) -> str:
    return data.hex()


# ---------------------------------------------------------------------------
# The key schedule
# ---------------------------------------------------------------------------


def epoch_key(material: str, network_id: str, epoch: int) -> bytes:
    """``HKDF-SHA256(ikm=secret, salt=sha256(network_id), info=…||epoch, 32)``.

    Derived rather than stored so a rotation only ever has to distribute ONE
    32-byte value, and so an epoch number that disagrees with the secret shows up
    as a MAC failure rather than as a silent identity confusion.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=sha256(network_id.encode("utf-8")),
        info=b"lop-mesh-epoch-v1\x00" + str(epoch).encode("ascii"),
    )
    return hkdf.derive(unb64u(material))


def invite_key(material: str, network_id: str, invite_id: str) -> bytes:
    """The key an invite token is MAC'd with: one token, one key.

    The ``invite_id`` is in the info string so two invites minted from the same
    epoch secret during the same second cannot share a key — and so a token
    cannot be re-labelled with another invite's id.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=network_id.encode("utf-8"),
        info=b"lop-mesh-invite-v1\x00" + invite_id.encode("ascii"),
    )
    return hkdf.derive(unb64u(material))


def invite_mac(key: bytes, payload: bytes) -> bytes:
    """``HMAC-SHA256(invite_key, b"lop-invite-v1\\x00" || payload_bytes)``."""
    return hmac.new(key, b"lop-invite-v1\x00" + payload, hashlib.sha256).digest()


def auth_signature_message(transcript_hash: bytes) -> bytes:
    """What the device key signs: a domain-separated transcript hash."""
    return b"lop-mesh-auth-v1\x00" + transcript_hash


def auth_mac_message(transcript_hash: bytes) -> bytes:
    """What the epoch (or invite) key MACs — the same hash, another domain.

    The two domain strings are different so a signature over a transcript can
    never be replayed as a MAC over the same transcript, which is the mistake a
    shared prefix would allow.
    """
    return b"lop-mesh-mac-v1\x00" + transcript_hash


def auth_mac(key: bytes, transcript_hash: bytes) -> bytes:
    return hmac.new(key, auth_mac_message(transcript_hash), hashlib.sha256).digest()


@dataclass(frozen=True)
class LinkKeys:
    """Per-direction keys and nonce prefixes for one link, and nothing else.

    ``link_id`` is minted at the handshake from 16 random bytes and **never
    crosses the wire**: it is an AAD field, so two links between the same two
    devices in the same second cannot have a record transplanted from one to the
    other.
    """

    link_id: bytes
    k_d2l: bytes
    k_l2d: bytes
    iv_d: bytes
    iv_l: bytes

    def send_params(self, role: Role) -> tuple[bytes, bytes, bytes]:
        """``(key, nonce_prefix, direction_byte)`` for a record this side sends."""
        if role == "dialer":
            return self.k_d2l, self.iv_d, ROLE_DIALER
        return self.k_l2d, self.iv_l, ROLE_LISTENER

    def receive_params(self, role: Role) -> tuple[bytes, bytes, bytes]:
        """The sender's parameters as the RECEIVER sees them."""
        other: Role = "listener" if role == "dialer" else "dialer"
        return self.send_params(other)


def link_id_for(shared: bytes, transcript_hash: bytes) -> bytes:
    """The link's identifier: DERIVED from the handshake, never assigned.

    A per-side random id is the obvious implementation and it is wrong: ``link_id``
    is part of the AAD of every record, so two sides that each picked their own
    would fail every tag — and the failure would present as a MAC error, sending
    anyone debugging it after a crypto bug that does not exist. Deriving it from
    the same (Z, th) both sides already agree on makes the two identical by
    construction.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(
        algorithm=hashes.SHA256(),
        length=16,
        salt=link_salt(transcript_hash, shared),
        info=b"lop-mesh-linkid-v1",
    ).derive(shared)


def link_salt(transcript_hash: bytes, shared: bytes) -> bytes:
    """The one salt both the key schedule and the id derivation use."""
    return sha256(b"lop-mesh-salt-v1\x00" + transcript_hash + shared)


def link_keys(shared: bytes, transcript_hash: bytes, link_id: bytes | None = None) -> LinkKeys:
    """The link's key schedule, exactly as §6.3 pins it.

    ``salt = sha256(b"lop-mesh-salt-v1\\x00" || th || Z)`` — the ephemeral shared
    secret appears in the salt AND as the IKM, and the transcript hash is bound in
    beside it, so a key is a function of both the key exchange and everything the
    two sides said.

    The 72-byte output is split in order: two 32-byte directional keys and two
    4-byte nonce prefixes, giving each direction its own key AND its own nonce
    space. That split is what makes a reflection attack impossible: a peer that
    echoes another's records back at it hands them a record encrypted under the
    key for the OPPOSITE direction, which fails the tag.

    ``link_id`` defaults to the DERIVED one (:func:`link_id_for`) and the argument
    exists only so a test can prove the AAD binds it.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    salt = link_salt(transcript_hash, shared)
    okm = HKDF(
        algorithm=hashes.SHA256(),
        length=72,
        salt=salt,
        info=b"lop-mesh-link-v1",
    ).derive(shared)
    return LinkKeys(
        link_id=link_id if link_id is not None else link_id_for(shared, transcript_hash),
        k_d2l=okm[0:32],
        k_l2d=okm[32:64],
        iv_d=okm[64:68],
        iv_l=okm[68:72],
    )


def sas_code(shared: bytes, transcript_hash: bytes) -> str:
    """The six digits both humans compare, derived and NEVER transmitted.

    ``HKDF(ikm=Z, salt=sha256(b"lop-mesh-sas-v1\\x00" || th), info=…, 8)`` then
    ``% 1_000_000``. Note the salt differs from the link keys' — it binds the
    transcript hash but not the shared secret, so the digits are a function of the
    transcript in a way that is cheap to state and cheap to test.

    Its strength is ~20 bits per human interaction, and that is stated rather
    than implied: what makes it useful is everything around it (a successful
    grind still needs TWO humans, a failed comparison burns the invite, and a
    fresh invite is a fresh human action). The 160-bit fingerprint below is the
    strong check.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    okm = HKDF(
        algorithm=hashes.SHA256(),
        length=8,
        salt=sha256(b"lop-mesh-sas-v1\x00" + transcript_hash),
        info=b"lop-mesh-sas-v1",
    ).derive(shared)
    return f"{int.from_bytes(okm, 'big') % 1_000_000:06d}"


def sas_display(code: str) -> str:
    """``481926`` → ``481 926``, the form a human reads off a screen."""
    if len(code) != 6:
        return code
    return f"{code[:3]} {code[3:]}"


def transcript_fingerprint(transcript_hash: bytes) -> str:
    """The leading 20 bytes of the transcript hash as Crockford base32, grouped.

    ``K7QM-3XPD-…-9T2B`` — 160 bits in eight groups of four. This is the value
    ``--verify`` makes the thing a human compares, and the reason the six digits
    are allowed to be "only" ~20 bits: it costs one paste.
    """
    text = crockford(transcript_hash[:20]).upper()
    return "-".join(text[index : index + 4] for index in range(0, len(text), 4))


def normalize_sas(text: str) -> str:
    """Reduce a typed SAS to its six digits, or ``""`` when it is not one.

    Spaces and dashes are stripped (people type ``481 926``), and anything else
    is a refusal rather than a guess: a transcription that is not six digits is
    not a near miss, it is a different value.
    """
    # ONLY the separators people actually type are removed, and the result must be
    # exactly six digits. Extracting digits from anywhere would accept "the code is
    # 481926 — confirm?" as a match, which turns a comparison the human is supposed
    # to be making into a parser's guess.
    candidate = text.replace(" ", "").replace("-", "").replace("\u00a0", "").strip()
    return candidate if len(candidate) == 6 and candidate.isdigit() else ""


# ---------------------------------------------------------------------------
# The AEAD record codec
# ---------------------------------------------------------------------------


# The LOCAL failure kinds a ``LinkCryptoError`` may carry. LOCAL ONLY, and that
# is the whole point: the peer sees the same silent close for every one of them
# (the anti-oracle rule — an answer that said "your record failed authentication"
# would let a stranger probe keys), while the operator's own records name which
# kind failed so one run can tell a key divergence from a mid-ceremony close
# (F4, drill 2026-10-04). ``wire.py`` is the ONE owner of the vocabulary; the
# raise sites below tag every construction.
LINK_CRYPTO_KINDS = frozenset({"auth", "sequence", "parse", "limit"})


# ---------------------------------------------------------------------------
# Record compression (``zlib-records-v1``)
# ---------------------------------------------------------------------------
#
# WHY. Nothing on the peer link was compressed, and the big frames are
# repetitive JSON: a remote ``net_session_history`` page (100 rows) is 106-330 KB
# on the wire at 140-870 ms to first byte, ``stream_open``'s ``frontend_sync`` is
# ~539 KB, and the federated catalogue grows with the mesh. Measured on real
# journals (100-row pages of 123-796 KB): zlib level 3 gives 2.1-4.1x in 1-14 ms
# (~2.7x / 3.6 ms on a 347 KB page), and decompression is ~0.3 ms per 350 KB.
#
# THE MIXED-VERSION RULE (the whole compatibility story, in one place):
#   1. Compression is ON for a link only when BOTH ends advertised
#      ``ZLIB_RECORDS_V1`` in the handshake (``Handshake.codec`` computes it with
#      ``negotiate_capabilities``). The capability strings sit inside the
#      transcript the auth MAC covers, so an on-path attacker cannot strip it to
#      force a downgrade (the handshake would simply fail).
#   2. On a link where it is OFF, ``seal`` emits exactly the bytes it always did
#      and ``open`` treats a compressed-marker record as the parse error it
#      always was. An old peer therefore never receives a compressed record, and
#      a new build talking to one is byte-identical to the build before this.
#   3. No protocol version moves; an old peer simply ignores the unknown string.
#
# WHERE THE MARKER LIVES. Inside the AEAD plaintext, as its first byte, and NOT in
# the length prefix or the AAD. The prefix and AAD are what an on-path observer
# sees or what an old peer parses; a flag there would be visible (a new tell) or
# would change AAD bytes (breaking tag verification against the previous build).
# Inside the plaintext it is authenticated and invisible. It is unambiguous
# because an uncompressed plaintext is a JSON OBJECT and always starts with
# ``{`` (0x7B), while the marker byte 0x01 can never begin JSON.
#
# WHAT IT LEAKS. The length prefix already reveals each record's ciphertext size.
# With compression that size is of the COMPRESSED plaintext, so it additionally
# reflects compressibility; that is the CRIME/BREACH class, and it needs an
# attacker who both observes record lengths and can inject chosen text into the
# same record as a secret. Mesh links are between mutually authenticated members
# and no op co-mingles a member-chosen string with a credential — and every
# frame class that carries SECRET material — credential VALUES (``net_broker``)
# and epoch secrets (``net_epoch``, ``net_panic``, ``net_reconcile``,
# ``net_pair_result``) — is excluded outright (:data:`NEVER_COMPRESS_OPS`,
# :class:`UncompressedFrame`), so the residual leak is the compressibility of
# session/catalogue content that the receiving member is already authorised to
# read.

#: First plaintext byte of a compressed record (see above for why 0x01).
COMPRESSED_MARKER = b"\x01"

#: Plaintexts shorter than this are sent uncompressed. Measured on real journal
#: rows: a ~512 B frame compresses 1.5x (saves ~140 B), ~1 KiB 1.7x (~390 B),
#: ~2 KiB 1.9x (~920 B), ~4 KiB 2.1x (~2 KB). A frame under one TCP segment
#: (~1.4 KB) cannot save a round trip however well it compresses, and keepalives,
#: acks and stream deltas — the bulk of frames by COUNT — all sit below 2 KiB, so
#: they must not pay a zlib call. From 2 KiB the saving is a segment or more.
COMPRESS_MIN_BYTES = 2048

#: zlib level. Level 1/3/6 on a 347 KB page measured 2.5/3.6/7.9 ms for
#: 2.5/2.7/2.9x: level 6 buys ~8 % size for 2.2x the writer thread's time, level
#: 3 is the knee. (zlib releases the GIL on buffers this size.)
COMPRESS_LEVEL = 3

#: Ops whose frames are never compressed: the classes carrying SECRET material,
#: where the compressed length would publish its compressibility (the CRIME/
#: BREACH class the note above describes).
#:
#: * ``net_broker`` — credential VALUES (a ``copy`` answer);
#: * ``net_epoch`` / ``net_panic`` — a rotation hands the NEW EPOCH SECRET to
#:   each member (``epoch_frame`` / ``panic_frame``): 2.4 KB of highly
#:   compressible JSON, above the threshold, so the exclusion does real work;
#: * ``net_reconcile`` — the catch-up reply re-hands that same secret;
#: * ``net_pair_result`` — the admitted joiner's epoch secret, sealed by the
#:   pairing listener OUTSIDE the relay's reply shaper, so it has to be named
#:   HERE for ``seal``'s own op check to see it.
#:
#: Read as OPS, not only requests: replies are acks with no op of their own, so
#: the relay marks those with :class:`UncompressedFrame` from the GRANTED action
#: (``relay._run_handler``), which covers the broker and reconcile replies once
#: their op name is in this set.
NEVER_COMPRESS_OPS: frozenset[str] = frozenset(
    {"net_broker", "net_epoch", "net_panic", "net_reconcile", "net_pair_result"}
)


class UncompressedFrame(dict[str, Any]):
    """A frame ``LinkCrypto.seal`` must not compress (a credential-bearing reply).

    A plain ``dict`` subclass so every consumer of a frame (JSON encoding, the
    queues, ``frame.get``) sees an ordinary dict; only ``seal`` looks at the type.
    """


class _AmbiguousJSONFrame(dict[str, Any]):
    """Last-wins legacy values, with parse provenance for opt-in protocols only."""

    duplicate_json_keys = True


def _decode_lifecycle_json(text: str) -> Any:
    duplicate = False
    lifecycle_objects: list[dict[str, Any]] = []

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicate
        result: dict[str, Any] = {}
        lifecycle = False
        for key, value in items:
            if key in result:
                duplicate = True
            if key == "kind" and isinstance(value, str) and value.startswith("lifecycle_"):
                lifecycle = True
            result[key] = value
        if lifecycle:
            lifecycle_objects.append(result)
        return result

    frame = json.loads(text, object_pairs_hook=pairs)
    if duplicate and isinstance(frame, dict):
        # Do not globally tighten the legacy parser. Requests opt in here; replies
        # opt in at checked_reply_detail, where their request protocol is known.
        if frame.get("op") == "net_broker" and any(frame is obj for obj in lifecycle_objects):
            raise ValueError("duplicate keys in credential lifecycle JSON")
        return _AmbiguousJSONFrame(frame)
    return frame


def peer_ack(req: Any, detail: Any) -> dict[str, Any]:
    """The relay's ACK envelope, also used by ops that cap their full reply."""
    return {"op": "ack", "req": req, "detail": detail}


def encode_peer_payload(frame: dict[str, Any]) -> bytes:
    """The uncompressed JSON payload that sender-side budgets measure."""
    return json.dumps(frame, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class LinkCrypto:
    """Seals and opens the records of ONE link, one codec per side.

    Nonces are DERIVED, never transmitted: ``nonce = iv_x || uint64_be(seq)`` with
    ``seq`` starting at 0 per direction. A counter is strictly stronger than a
    random nonce for a single link and needs no entropy at frame rate.

    Every failure is fatal to the link: an ``InvalidTag``, an AAD mismatch, an
    impossible sequence number (a gap, or past 2⁴⁰) raises :class:`LinkCryptoError`
    and the caller closes. There is no resynchronisation and no "recover and
    continue" — a protocol with a partial-trust phase has a partial-trust attack.
    """

    #: Past this many records on one link the sequence number stops being safe to
    #: keep incrementing; the link is closed and re-handshaken, which is free.
    MAX_SEQ = 2**40

    def __init__(self, keys: LinkKeys, *, role: Role, compression: bool = False) -> None:
        """``compression`` is the NEGOTIATED outcome, never a local preference.

        Default off, so every construction that does not pass it — the pair
        ceremony helpers, tests, an old call site — keeps today's bytes exactly.
        ``Handshake.codec`` sets it only when both ends advertised
        :data:`ZLIB_RECORDS_V1`.
        """
        self._keys = keys
        self._compression = compression
        # ANNOTATED, not inferred: pyright widens an attribute assigned from a
        # ``Literal``-typed parameter to ``str``, so the ``role`` property below
        # would promise a ``Role`` it cannot prove. The annotation is the promise.
        self._role: Role = role
        self._key, self._iv, self._direction = keys.send_params(role)
        recv_key, recv_iv, recv_direction = keys.receive_params(role)
        self._recv_key = recv_key
        self._recv_iv = recv_iv
        self._recv_direction = recv_direction
        self._send_seq = 0
        self._recv_seq = 0

    @property
    def role(self) -> Role:
        return self._role

    @property
    def compression(self) -> bool:
        """Whether this link negotiated :data:`ZLIB_RECORDS_V1`."""
        return self._compression

    @property
    def sent(self) -> int:
        return self._send_seq

    @property
    def received(self) -> int:
        return self._recv_seq

    def seal(self, frame: dict[str, Any]) -> bytes:
        """One record: ``uint32_be(len) || AES-256-GCM(plaintext)``.

        On a link that negotiated :data:`ZLIB_RECORDS_V1` a plaintext of at least
        :data:`COMPRESS_MIN_BYTES` is sent as ``COMPRESSED_MARKER || zlib(json)``
        when that is smaller. The :data:`MAX_RECORD_BYTES` ceiling is checked on
        the UNCOMPRESSED frame (so every sender's budget, e.g. the session-history
        reply budget, means the same thing on a compressing and a non-compressing
        link, and ``open`` can bound its decompression by the same number) and
        again by the reader on the compressed length that actually crosses.
        """
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        plaintext = encode_peer_payload(frame)
        if len(plaintext) > MAX_RECORD_BYTES:
            raise LinkCryptoError(
                f"a frame of {len(plaintext)} bytes exceeds the {MAX_RECORD_BYTES}-byte record "
                "limit; the link is closed rather than fragmented",
                kind="limit",
            )
        if self._compression and len(plaintext) >= COMPRESS_MIN_BYTES:
            plaintext = self._compressed_or_same(frame, plaintext)
        sequence = self._send_seq
        payload = AESGCM(self._key).encrypt(
            self._nonce(self._iv, sequence),
            plaintext,
            self._aad(self._direction, sequence),
        )
        self._send_seq += 1
        return len(payload).to_bytes(LOCAL_PREFIX_LEN, "big") + payload

    @staticmethod
    def _compressed_or_same(frame: dict[str, Any], plaintext: bytes) -> bytes:
        """``plaintext`` compressed behind the marker, or unchanged when that loses.

        Never expands a record: a frame that does not shrink (already-compressed
        base64 blobs, say) goes out exactly as the uncompressed path would send it.
        """
        if frame.get("op") in NEVER_COMPRESS_OPS or isinstance(frame, UncompressedFrame):
            return plaintext
        packed = COMPRESSED_MARKER + zlib.compress(plaintext, COMPRESS_LEVEL)
        return packed if len(packed) < len(plaintext) else plaintext

    def _decompress(self, plaintext: bytes) -> bytes:
        """The frame bytes inside a compressed record, or a fatal ``LinkCryptoError``.

        Bounded by :data:`MAX_RECORD_BYTES` of OUTPUT (an authenticated peer can
        still send a few KB that inflate to gigabytes, so the ceiling is applied as
        the stream is inflated, not after) and all-or-nothing: a truncated stream,
        trailing bytes after the stream's end or any zlib error is a ``parse``
        failure, and no partial output is ever handed to the JSON parser.
        """
        if not self._compression:
            # Not negotiated: the marker byte is just a malformed JSON record,
            # exactly as it was before this capability existed.
            raise LinkCryptoError(
                "a record decrypted to something that is not a JSON frame; the link is closed",
                kind="parse",
            )
        inflater = zlib.decompressobj()
        try:
            inflated = inflater.decompress(
                plaintext[len(COMPRESSED_MARKER) :], MAX_RECORD_BYTES + 1
            )
        except zlib.error as exc:
            raise LinkCryptoError(
                "a compressed record did not inflate; the link is closed", kind="parse"
            ) from exc
        if len(inflated) > MAX_RECORD_BYTES:
            raise LinkCryptoError(
                f"a compressed record inflated past the {MAX_RECORD_BYTES}-byte record limit; "
                "the link is closed",
                kind="limit",
            )
        if not inflater.eof or inflater.unused_data:
            raise LinkCryptoError(
                "a compressed record was truncated or carried trailing bytes; the link is closed",
                kind="parse",
            )
        return inflated

    def open(self, payload: bytes) -> dict[str, Any]:
        """Decrypt one record's payload (length prefix already consumed)."""
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        sequence = self._recv_seq
        if sequence >= self.MAX_SEQ:
            raise LinkCryptoError(
                "this link has carried more records than its sequence numbers can name; "
                "reconnect with a fresh handshake",
                kind="sequence",
            )
        try:
            plaintext = AESGCM(self._recv_key).decrypt(
                self._nonce(self._recv_iv, sequence),
                payload,
                self._aad(self._recv_direction, sequence),
            )
        except InvalidTag as exc:
            # The message is deliberately the same for a tampered record, a
            # replayed one and one from another link: which of the three happened
            # is not the peer's business, and the local audit record keeps the
            # distinction for the operator.
            raise LinkCryptoError(
                "a record failed authentication: the link is closed and nothing in it is repaired",
                kind="auth",
            ) from exc
        self._recv_seq += 1
        # AFTER authentication and the counter step, like every other failure
        # below: a record that failed its tag never reaches the inflater.
        if plaintext.startswith(COMPRESSED_MARKER):
            plaintext = self._decompress(plaintext)
        try:
            frame = _decode_lifecycle_json(plaintext.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise LinkCryptoError(
                "a record decrypted to something that is not a JSON frame; the link is closed",
                kind="parse",
            ) from exc
        if not isinstance(frame, dict):
            raise LinkCryptoError(
                "a record decrypted to a JSON value that is not an object", kind="parse"
            )
        # Lifecycle frames are metadata-only and strictly bounded, so the strict
        # validator runs HERE, on receipt, before the frame reaches any handler. It is
        # scoped to net_broker lifecycle kinds so no other frame's legacy-tolerant
        # decoding changes; the import is lazy because wire.py must stay stdlib-light
        # and must not pull the credentials package in at module import time.
        if frame.get("op") == "net_broker" and str(frame.get("kind") or "").startswith(
            "lifecycle_"
        ):
            from local_operator.network.credentials.types import (
                validate_lifecycle_frame,
            )

            try:
                validate_lifecycle_frame(frame)
            except ValueError as exc:
                raise LinkCryptoError(
                    f"a lifecycle frame failed validation: {exc}; the link is closed",
                    kind="parse",
                ) from exc
        return frame

    @staticmethod
    def _nonce(iv: bytes, sequence: int) -> bytes:
        return iv + sequence.to_bytes(8, "big")

    def _aad(self, direction: bytes, sequence: int) -> bytes:
        return RECORD_AAD_PREFIX + self._keys.link_id + direction + sequence.to_bytes(8, "big")


class LinkCryptoError(Exception):
    """A record failed to authenticate or to parse. Always fatal to the link.

    ``kind`` is the LOCAL failure class — one of :data:`LINK_CRYPTO_KINDS` — and
    it must NEVER be rendered toward the peer or folded into a wire frame: the
    same coarse close is all a peer gets for every kind (see the module comment
    above ``LINK_CRYPTO_KINDS``). Local records (the joiner's last-attempt
    record, the relay's pair-phase audit row) carry it so "which end failed, at
    which stage, and how" is answerable from one device's own files.
    """

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------


class FrameReader:
    """Reads handshake LINES and post-handshake RECORDS from one socket.

    One buffer for both, because a peer may pipeline: the challenge can arrive in
    the same TCP segment as the tail of our own write, and a reader that assumed
    "one read is one frame" would lose bytes. Byte-oriented sockets have no
    message boundaries, and every framing bug in a hand-rolled protocol starts
    with forgetting that.
    """

    def __init__(self, sock: socket.socket, *, buffered: bytes = b"") -> None:
        """``buffered`` is a PREVIOUS reader's leftover, handed over rather than lost.

        ONE SOCKET HAS TWO PHASES — the JSON-line handshake and the sealed record
        stream after it — and the reader that finishes the first may have pulled
        bytes of the second off the socket already (``_fill`` reads in 64 KiB
        chunks). Dropping that object therefore drops those bytes, and the frame
        they belong to is then decrypted out of sequence: the receiver sees a
        ``LinkCryptoError`` on a link whose handshake was perfectly good, seconds
        after it was established. That is a real hazard for ANY peer that speaks
        immediately after the handshake — a pull, a rotation, a session op — and it
        is why this constructor takes the buffer instead of a fresh reader silently
        starting empty.
        """
        self._sock = sock
        self._buffer = bytearray(buffered)

    def read_line(self, deadline: float | None) -> dict[str, Any]:
        """One JSON-lines frame, bounded by :data:`MAX_HANDSHAKE_LINE`."""
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                raw = bytes(self._buffer[:newline])
                del self._buffer[: newline + 1]
                return _parse_line(raw, limit=MAX_HANDSHAKE_LINE)
            if len(self._buffer) > MAX_HANDSHAKE_LINE:
                raise LinkCryptoError(
                    f"a handshake frame exceeded the {MAX_HANDSHAKE_LINE}-byte limit",
                    kind="limit",
                )
            self._fill(deadline)

    def read_record_payload(self, deadline: float | None) -> bytes:
        """One record's ciphertext, with the length prefix checked FIRST.

        The check happens before a byte is allocated, so a peer cannot ask this
        process for 8 MiB of buffer by writing four bytes.
        """
        header = self._read_exactly(LOCAL_PREFIX_LEN, deadline)
        length = int.from_bytes(header, "big")
        if length > MAX_RECORD_BYTES:
            raise LinkCryptoError(
                f"a peer announced a {length}-byte record, over the {MAX_RECORD_BYTES}-byte "
                "limit; the link is closed",
                kind="limit",
            )
        if length == 0:
            raise LinkCryptoError(
                "a peer announced an empty record, which is never valid", kind="limit"
            )
        return self._read_exactly(length, deadline)

    def _read_exactly(self, count: int, deadline: float | None) -> bytes:
        while len(self._buffer) < count:
            self._fill(deadline)
        chunk = bytes(self._buffer[:count])
        del self._buffer[:count]
        return chunk

    def _fill(self, deadline: float | None) -> None:
        timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        if timeout is not None and timeout == 0.0:
            raise TimeoutError("the peer did not answer within the deadline")
        self._sock.settimeout(timeout)
        try:
            chunk = self._sock.recv(65536)
        except TimeoutError as exc:
            raise TimeoutError("the peer did not answer within the deadline") from exc
        if not chunk:
            raise ConnectionError("the peer closed the connection")
        self._buffer.extend(chunk)

    def pending(self) -> bytes:
        """Buffered bytes (a test's window onto pipelining, and a reader's on reuse)."""
        return bytes(self._buffer)


def _parse_line(raw: bytes, *, limit: int) -> dict[str, Any]:
    if len(raw) > limit:
        raise LinkCryptoError(f"a frame exceeded the {limit}-byte limit", kind="limit")
    try:
        frame = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise LinkCryptoError("a frame was not valid UTF-8 JSON", kind="parse") from exc
    if not isinstance(frame, dict):
        raise LinkCryptoError("a frame was not a JSON object", kind="parse")
    return frame


def encode_line(frame: dict[str, Any]) -> bytes:
    """A handshake frame as it goes on the wire: compact JSON, one line."""
    return (
        json.dumps(frame, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")


def deadline_in(seconds: float) -> float:
    """An absolute monotonic deadline, which is what every reader here wants.

    Relative timeouts applied per read make a slow peer able to extend an
    exchange indefinitely; one deadline for the whole ceremony cannot be
    extended.
    """
    return time.monotonic() + seconds


# ---------------------------------------------------------------------------
# Version and capability negotiation
# ---------------------------------------------------------------------------


def check_link_version(peer_version: Any, *, mine: int) -> None:
    """Refuse an unknown LINK version, naming both numbers.

    Checked AFTER authentication (the version lives in a frame either side may
    send unauthenticated, so refusing early would be an oracle) and never
    silently downgraded: the same discipline the session record already uses to
    report a build skew rather than fail silently.
    """
    if peer_version == mine:
        return
    raise HandshakeRefusal(
        "protocol_mismatch",
        f"the two builds speak different mesh link protocols (this device: {mine}, "
        f"the other: {peer_version}). Update the older one.",
    )


def negotiate_capabilities(mine: list[str], theirs: list[str]) -> list[str]:
    """The features both sides advertise, in this build's order.

    Absent means "old peer" and unknown is ignored, so a capability can ship
    without either protocol version moving — which is the whole reason link
    features are strings.
    """
    offered = set(theirs)
    return [capability for capability in mine if capability in offered]


# ---------------------------------------------------------------------------
# Keepalive
# ---------------------------------------------------------------------------


def keepalive_frame(req: int) -> dict[str, Any]:
    """``ping`` is a REUSED ``ControlOp``, not a new op: the vocabulary already
    has a liveness probe and inventing a second one would be a second thing for
    both sides to agree about."""
    return {"op": "ping", "req": req, "locality": "remote"}


def is_keepalive(frame: dict[str, Any]) -> bool:
    return frame.get("op") == "ping"


def is_bye(frame: dict[str, Any]) -> bool:
    return frame.get("op") == "net_bye"


def refusal_frame(req: Any, sentence: str, code: str = "") -> dict[str, Any]:
    """What a peer is told when something is refused.

    Deliberately vague at the boundary: never which of membership, epoch or
    capability failed. The real cause goes to the local audit log, where the
    operator can see it and a remote attacker cannot. ``MeshRefusal`` carries both
    halves for exactly this reason.

    ``code`` is the exception, and it is set ONLY where a handler's own refusal is
    carried (``error_from``): the handler's sentence already crosses verbatim, so the
    code adds the machine-readable token beside it, which is what the local control
    path has always sent and what ``relay._local_peer_call`` already reads. The
    authoriser's refusals stay sentence-only and codeless on purpose — the code there
    would be the "which guard fired" answer this docstring refuses to give.
    """
    frame: dict[str, Any] = {"op": "error", "req": req, "message": sentence}
    if code:
        frame["code"] = code
    return frame


def error_from(refusal: MeshRefusal, req: Any) -> dict[str, Any]:
    return refusal_frame(req, refusal.sentence, refusal.code)


#: The spellings a client may use for a boolean frame flag: ``argparse`` and the
#: desktop's JSON produce a real bool, and a hand-written or older client may send one
#: of these strings. Nothing else counts as a request.
_TRUTHY_SPELLINGS = frozenset({"1", "true", "yes", "on"})


def yolo_requested(value: Any) -> bool:
    """Does this frame's ``yolo`` key actually ASK for an unattended session?

    EXACT ON PURPOSE, and the direction matters. Both ends of a peer create refuse
    ``yolo``, and that refusal used to be a truthiness test — so a client sending the
    boolean-as-string ``"false"`` (which JSON round trips make easy) was told it may
    not run unattended: a refusal for a request it did not make. Nothing reads the key
    after the guard, so no unattended session was reachable either way; a refusal that
    names the wrong reason is still a wrong refusal. Unrecognised values are NOT
    requests — the guard's job is to refuse an unattended session, the peer never sets
    the flag itself, so an unknown spelling cannot become one.
    """
    if isinstance(value, str):
        return value.strip().casefold() in _TRUTHY_SPELLINGS
    return value is True or value == 1


def phase_is_reconcile(phase: LinkPhase) -> bool:
    return phase == "reconcile"
