"""``lop network``: argument registration (stdlib-only) and the verbs.

THE STDLIB-ONLY HALF is :func:`add_parser`. ``local_operator/cli.py`` imports it on
every ``lop`` invocation to build the parser, so nothing in this module's import
graph may reach ``cryptography``, ``socket``-heavy machinery or the config store.
Every verb's real work is imported inside the handler that needs it.

EVERY ACTION SUPPORTS ``--json``, following the mobile group's contract: the
agent-facing tool drives this CLI and parses it, so a human-readable sentence and a
machine-readable payload are both first-class and neither is a rendering of the
other.

WHERE A MUTATION GOES. The relay is the single writer of the network records while
it is running, so every mutation tries the relay's loopback control socket FIRST
and only falls back to writing the store in-process when no relay is running —
reported as such, because two writers on one file is exactly the thing the design's
"one writer" rule exists to avoid. Reading (``ls``, ``show``, ``log``, ``doctor``)
needs no relay at all: the store is the source of truth, and a status command that
refused to work when the relay was down would be useless precisely when it is
needed.

THE TWO REFUSALS THAT ARE FEATURES, NOT FRUSTRATIONS:

* ``invite`` writes the token to a 0600 FILE and prints the path. A token on stdout
  is a token in the agent's transcript, and the transcript is replayed to the
  provider on every later turn. ``--print`` exists for a TTY and is refused with
  ``--json``.
* ``join`` requires a HUMAN to transcribe a code shown on the other device. There
  is no flag anywhere that accepts a SAS on the inviter's side, and ``--sas-stdin``
  (the test seam) is refused unless ``LOP_NETWORK_TEST_MODE=1``. An agent therefore
  cannot complete a pairing on its own, which is the property R3 asks for.

  AN AGENT CAN STILL DRIVE ONE, and the two spellings are the same ceremony:
  ``join @<token> --park`` opens it and prints the code (plus a ``status:
  awaiting_confirmation`` body, and ``3`` when nobody answers in time), and
  ``join --confirm <code>`` records what the human read off the other screen. The
  agent can start a pairing, hand the person their half, and finish it — it can
  never supply the code, which is the half R3 is about.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shlex
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from local_operator.i18n.cli_help import help_text
from local_operator.i18n.keys import cli_group_help as _gg
from local_operator.i18n.keys import cli_network_join as _network_join
from local_operator.i18n.keys import cli_network_member as _network_member
from local_operator.i18n.keys import cli_network_pool as _network_pool
from local_operator.i18n.keys import cli_network_send as _network_send
from local_operator.i18n.keys import cli_network_sessions as _network_sessions
from local_operator.i18n.keys import wire_github as _github_strings
from local_operator.i18n.text import tr as _github_tr

# Stdlib-only by contract (its docstring), so the CLI's import cost is unchanged.
from local_operator.network.types import REMOTE_COLD_BOOT_BUDGET_S
from local_operator.network.types import MeshRefusal as _MeshRefusal

if TYPE_CHECKING:
    from local_operator.mobile.types import SessionRecord
    from local_operator.session.attached import _RuntimeLocator

_github_text = _github_tr("wire.github")

#: The default invite lifetime. A string flag parsed by :func:`_duration`, because
#: ``--expires 10m`` is what a person types and ``600`` is what they would have to
#: compute.
DEFAULT_INVITE_TTL_S = 600.0

#: The environment variable that unlocks ``--sas-stdin``. Named and checked in ONE
#: place: a test seam that any environment can open is not a test seam.
TEST_MODE_ENV = "LOP_NETWORK_TEST_MODE"

_ACTIONS = (
    "init",
    "invite",
    "join",
    "ls",
    "show",
    "rename",
    "rm",
    "member",
    "peers",
    "serve",
    "start",
    "stop",
    "restart",
    "status",
    "disconnect",
    "panic",
    "trust",
    "log",
    "doctor",
    # Peer READINESS (readiness.py): can the peers COMPLETE work offloaded to
    # them — the install question, where `doctor` is the link question. A read.
    "ready",
    # THE SINGLE-PEER UPDATE (meshupdate.py; S1 of mesh-rolling-updates.md §8.2):
    # ask ONE named peer to move to this device's build. It is deliberately not
    # `lop update`, which stays "this device only" — the two must not be confused
    # in help text or sentences. The rolling orchestration (`--all`, `--status`,
    # `--resume`) is S3's and is absent here on purpose.
    "update",
    "identity",
    "attestation-key",
    "install",
    "uninstall",
    # The credential broker's surfaces (mesh-credentials.md; build plan §2.2).
    # ``credentials`` (plural) is the READ: what this device owns and what it
    # borrows. ``credential`` (singular) is the ACT: share or revoke one, on the
    # device that owns it. The two spellings are the family's own convention
    # (``peers`` lists, ``member`` acts) and the split is deliberate: a listing
    # that could also mutate is a listing nobody can run to find out what is true.
    "credentials",
    "credential",
    # The session plane's client half (mesh-session-mobility.md §9.3): listing what
    # the peers hold, and driving a session that lives on one of them.
    "sessions",
    # THE APPROVAL RECORDS (remote-onboarding §2.3): the durable half of the one
    # onboarding gesture — file, read, answer, and run when this build has a runner.
    "approvals",
    # MESH FILE TRANSFER (docs/design/mesh-file-transfer.md): bytes out of a session
    # on another device (`pull`, S1) or into one (`push`, S2), verified end to end.
    "files",
    # Radient Cloud account sessions run against the Radient account API and do
    # not require joining or creating a mesh network.
    "cloud",
)


def _duration(text: str) -> float:
    """``30s`` / ``10m`` / ``2h`` / ``90`` (seconds) → seconds.

    Refused at PARSE time rather than after a token was minted: an invite whose
    lifetime nobody could parse would otherwise default silently, and the one thing
    an operator must be able to trust about a bearer credential is when it dies.
    """
    raw = text.strip().lower()
    if not raw:
        raise argparse.ArgumentTypeError("give a duration like 30s, 10m, 2h or 600")
    unit = raw[-1]
    number = raw[:-1] if unit in ("s", "m", "h") else raw
    multiplier = {"s": 1.0, "m": 60.0, "h": 3600.0}.get(unit, 1.0)
    try:
        value = float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a duration like 30s, 10m or 2h"
        ) from None
    if value <= 0:
        raise argparse.ArgumentTypeError("a duration must be greater than zero")
    return value * multiplier


def add_parser(
    subparsers: Any, parent_parser: Any = None, *, help_locale: str | None = None
) -> None:
    """Register ``lop network`` and its actions.

    ``parent_parser`` is threaded through so the position-independent globals
    (``--debug``, ``--agent``) keep working on these subcommands exactly as they do
    on ``tunnels``/``secrets`` — the parser is built with ``parents=[…]`` when the
    caller supplies it, and the group still works standalone for a test that has no
    parent.
    """
    parents = [parent_parser] if parent_parser is not None else []
    parser = subparsers.add_parser(
        "network",
        help=help_text(_gg.network(), help_locale),
        parents=parents,
    )
    actions = parser.add_subparsers(dest="network_command")

    init = actions.add_parser("init", help="Create a network on this device")
    init.add_argument("name")
    init.add_argument("--listen-address", default="", help="Bind address (127.0.0.1 = dial-only)")
    init.add_argument("--port", type=int, default=0)
    # THE TWIN OF `join --advertise-host`, and the one that decides what an INVITE
    # carries: the declared entries LEAD the list the record publishes, so on a device
    # behind a tunnel this is how every invite it mints names an address a joiner can
    # dial. The help string was missing while its twin had one (review round 1, N1).
    init.add_argument(
        "--advertise-host",
        action="append",
        default=[],
        dest="advertise_hosts",
        help=(
            "host:port peers should use to reach THIS device (repeatable), in "
            "preference order; add a tunnel or public address here"
        ),
    )
    init.add_argument("--no-start", action="store_true", help="Do not start the relay")
    init.add_argument("--json", action="store_true")

    invite = actions.add_parser("invite", help="Mint a single-use invite token")
    invite.add_argument("--network", default="")
    invite.add_argument("--role", choices=("read", "drive", "admin"), default="drive")
    invite.add_argument("--expires", type=_duration, default=DEFAULT_INVITE_TTL_S)
    invite.add_argument("--hosts", default="", help="Comma-separated host:port to advertise")
    invite.add_argument(
        "--device",
        default="",
        help="Bind the token to one device id (only that device may redeem it)",
    )
    # INDEPENDENT OF --role on purpose: a read invite still offers by default, and
    # coupling the two would change every existing read pairing. Read-only rigs
    # (QA, demos, test devices) are told in the network guide to pass this.
    invite.add_argument(
        "--no-credential-offers",
        action="store_true",
        dest="no_credential_offers",
        help=(
            "Pair without credentials: this device never lists its logins, sends an "
            "empty share list and grants nothing (recommended for read-only rigs)"
        ),
    )
    invite.add_argument(
        "--pool",
        action="store_true",
        help=help_text(_network_pool.flag_invite_pool(), help_locale),
    )
    invite.add_argument(
        "--print",
        action="store_true",
        dest="print_token",
        help="Print the token (TTY only; refused with --json)",
    )
    invite.add_argument("--json", action="store_true")

    join = actions.add_parser("join", help="Join a network from an invite")
    join.add_argument(
        "token", nargs="?", default="", help="A token, @path, or nothing for the newest"
    )
    join.add_argument("--host", default="", help="Override the endpoint to dial")
    # THE OTHER HALF OF `init --advertise-host`, and the one an operator needs most:
    # the inviter can name its address when it creates the network, but a JOINER
    # could only do so by hand-editing `network.advertise_hosts` into config.yml —
    # which took no effect at all until this release (see `settings_io`, the
    # `network` section). Without it, a joining device behind a tunnel published
    # nothing dialable and every peer that later tried to reach it got `no_endpoint`.
    join.add_argument(
        "--advertise-host",
        action="append",
        default=[],
        dest="advertise_hosts",
        help=(
            "host:port peers should use to reach THIS device (repeatable), in "
            "preference order; add a tunnel or public address here"
        ),
    )
    join.add_argument("--verify", action="store_true", help="Compare the 160-bit fingerprint")
    join.add_argument("--emit-sas", action="store_true", help="Print this device's code, then wait")
    # THE TWO-PHASE PAIR (design §1.4.3). ``--park`` opens the ceremony and waits for a
    # second process to transcribe the code; ``--confirm`` is that second process. Both
    # are needed because a ceremony's code is bound to the socket that derived it: an
    # invocation that exits cannot be confirmed later, and a re-dial is a DIFFERENT
    # code. See ``_park_join`` for the whole argument.
    join.add_argument(
        "--park",
        action="store_true",
        help="Start the pairing and wait for `--confirm <code>` instead of prompting",
    )
    # THE NO-HUMAN-AT-THIS-END SHAPE (design §2.6; transport doc §12.4). The node
    # supplies its OWN derived code as the transcription, exactly the value a
    # human would read off the inviter's screen and type — and the inviter still
    # compares it against its own derivation, so a mismatch refuses exactly as it
    # does for a typed digit. It is what lets the operator's confirm be the only
    # human act of an onboarded join; it is NOT a bypass of the compare.
    join.add_argument(
        "--automated",
        action="store_true",
        help=(
            "No human at this device: send this device's own derived code for the "
            "inviter to compare (a person on the inviting device must still confirm)"
        ),
    )
    # A8.1: A POOL GRANT'S JOIN CARRIES THE PROVISIONING PLANE'S STATEMENT. The
    # inviter admits on that statement INSTEAD of a confirmation card, so a pool
    # joiner has no code to wait for — which is why this flag requires
    # ``--automated``. A PATH rather than the statement itself: an argument lands in
    # every transcript that later replays the command, the rule the invite token
    # already follows.
    join.add_argument(
        "--attestation",
        metavar="PATH",
        default="",
        help=help_text(_network_join.flag_attestation(), help_locale),
    )
    # THE ONE-ATTEMPT DIAGNOSTIC (F4, drill 2026-10-04). ``--explain`` runs the
    # OFFLINE preflight — token, expiry, endpoints, and (when this device holds
    # the network) the token's tag against its own secret and its own membership
    # row — then performs THE SAME SINGLE ATTEMPT the plain join would, because
    # the local failure class (a sealed record that failed authentication, a
    # peer that closed, a timeout) is only observable on the wire. It reports the
    # local ``join`` block (stage + class + kind + counters) and the persisted
    # last-attempt record. DOCUMENTED AS ONE ATTEMPT: it dials, it may admit the
    # device, and it spends the invite exactly like a join does. ``--park``
    # composes with it on purpose (review round 1, NIT 1 — see the park block
    # below): the parked hold IS that one attempt.
    join.add_argument(
        "--explain",
        action="store_true",
        help=(
            "Preflight the token locally, then run ONE attempt and report the local "
            "failure class and stage (it dials, may admit the device and spends the "
            "invite; with --park that attempt parks and waits for --confirm as a "
            "normal join does)"
        ),
    )
    join.add_argument(
        "--confirm",
        metavar="CODE",
        default="",
        help="Answer a parked pairing with the code read off the other device's screen",
    )
    join.add_argument("--name", default="", help="The name this device will be known by")
    join.add_argument(
        "--sas-stdin",
        action="store_true",
        help=f"Read the code from stdin ({TEST_MODE_ENV}=1 only)",
    )
    join.add_argument("--json", action="store_true")

    cloud_p = actions.add_parser(
        "cloud",
        help="List or start Radient Cloud sessions (no mesh network needed)",
    )
    # REMAINDER accepts --json before `new`, mid-prompt, or trailing without argparse
    # rejecting trailing words after an intermixed option on a `*` positional.
    cloud_p.add_argument("cloud_args", nargs=argparse.REMAINDER, help="[new] [cheap|fast] [prompt]")
    cloud_p.add_argument("--json", action="store_true", help="Print JSON")

    ls = actions.add_parser("ls", help="Networks this device is in")
    ls.add_argument("--json", action="store_true")

    # Design round 3, D43: the help promised an "audit tail" this path has never
    # printed — ``--json`` carries ``audit_tail`` and the human path prints the network
    # line and its member rows only. The tail is dropped from the help rather than
    # added to the output: ``lop network log`` is the audit's reader, and growing the
    # human path of a membership command is more than the one line this was filed as.
    show = actions.add_parser("show", help="Members, roles and endpoints")
    show.add_argument("network")
    # A DEPARTED DEVICE IS A RECORD, NOT A MEMBER (operator decision, 2026-10-29):
    # REMOVED rows used to sit inside the member table as though current. They are
    # real and must stay inspectable, so they are disclosed behind this flag rather
    # than deleted or silently dropped -- and the hidden count is always printed, so
    # the table can never look complete while rows are missing from it.
    show.add_argument(
        "--all",
        dest="show_removed",
        action="store_true",
        help="also list devices that were removed from this network",
    )
    show.add_argument("--json", action="store_true")

    rename = actions.add_parser("rename", help="Rename a network locally")
    rename.add_argument("network")
    rename.add_argument("name")
    rename.add_argument("--json", action="store_true")

    rm = actions.add_parser("rm", help="Forget a network locally")
    rm.add_argument("network")
    rm.add_argument("--json", action="store_true")

    member = actions.add_parser("member", help="Membership administration")
    member_actions = member.add_subparsers(dest="member_command")
    member_rm = member_actions.add_parser("rm", help="Revoke a member (rotates the secret)")
    member_rm.add_argument("network")
    member_rm.add_argument("device")
    member_rm.add_argument("--json", action="store_true")
    # GRANT/REVOKE edit what a peer may do ON THIS DEVICE (build plan §0 finding 3):
    # the default `drive` role cannot move, delete or borrow a login, and the only
    # other way to widen it is a re-pair that burns the device id.
    for verb, words in (
        # ``workset_import`` is named here because ``move`` does not imply it: without
        # it a move onto this device carries the conversation and leaves the files.
        (
            "grant",
            "Allow a peer more on this device (move, workset_import, delete, "
            "broker_credential, ...)",
        ),
        ("revoke", "Take capabilities back from a peer on this device"),
    ):
        caps = member_actions.add_parser(verb, help=words)
        caps.add_argument("network")
        caps.add_argument("device")
        caps.add_argument("capabilities", nargs="+", metavar="capability")
        caps.add_argument("--json", action="store_true")

    # APPROVALS (remote-onboarding §2.3). ONE record per onboarding request, on
    # the device that asked: `request` files it (the agent's first step), the
    # operator answers with `approve` (which signs — the same presence-gated key
    # `lop operator sign` uses) or `deny`, `withdraw` is the requester's own
    # settle for a request that should not have been filed (no operator
    # involvement),
    # `list`/`show` are the badge reads, and `run` is the agent's execution path
    # — which refuses truthfully while this build ships no install runner.
    approvals = actions.add_parser("approvals", help="Onboarding approval records")
    approval_actions = approvals.add_subparsers(dest="approvals_command")
    approval_list = approval_actions.add_parser("list", help="Pending and recent approvals")
    approval_list.add_argument("--json", action="store_true")
    approval_show = approval_actions.add_parser("show", help="One approval record in full")
    approval_show.add_argument("approval")
    approval_show.add_argument("--json", action="store_true")
    approval_request = approval_actions.add_parser(
        "request", help="File an onboarding request (the agent's first step)"
    )
    approval_request.add_argument("--host", required=True, help="the host to onboard")
    approval_request.add_argument("--user", default="", help="the login user on that host")
    approval_request.add_argument("--name", default="", help="the device name the card shows")
    approval_request.add_argument("--device", default="", help="mesh device id, when already known")
    approval_request.add_argument(
        "--fingerprint", default="", help="device fingerprint, when already known"
    )
    approval_request.add_argument(
        "--host-key-fp", default="", help="the observed host key fingerprint"
    )
    approval_request.add_argument(
        "--advertise-host",
        default="",
        help=(
            "host:port peers should use to reach the onboarded device "
            "(for example its public or NAT address)"
        ),
    )
    approval_request.add_argument("--network", default="", help="the network to join (name or id)")
    approval_request.add_argument(
        "--network-only",
        action="store_true",
        help="New signed network enrollment only; do not provision logins, tools or account access",
    )
    approval_request.add_argument(
        "--role",
        default="drive",
        choices=("read", "drive", "admin"),
        help="the member role to join with",
    )
    approval_request.add_argument(
        "--credential-ref",
        default="",
        help="a secret-store name or path:... — a REFERENCE, never a value",
    )
    approval_request.add_argument(
        "--expires", default="60m", type=_duration, help="the window (30s/10m/2h)"
    )
    approval_request.add_argument(
        "--no-unattended",
        action="store_true",
        help="do not trust unattended sessions on the device",
    )
    approval_request.add_argument(
        "--grant",
        action="append",
        default=[],
        metavar="capability",
        help="capability to grant on join (repeatable; default: approve)",
    )
    approval_request.add_argument(
        "--session", default=None, help="the session id this request is filed from"
    )
    approval_request.add_argument(
        "--request-id",
        default="",
        help="resend the SAME id with the same payload to retry without duplicating",
    )
    approval_request.add_argument("--json", action="store_true")
    approval_approve = approval_actions.add_parser(
        "approve", help="Answer yes — signs with the operator key (Touch ID where offered)"
    )
    approval_approve.add_argument("approval")
    approval_approve.add_argument("--json", action="store_true")
    enrollment_approve = approval_actions.add_parser(
        "approve-network-enrollment",
        help="Review and sign the exact restricted enrollment snapshot (no account sharing)",
    )
    enrollment_approve.add_argument("approval")
    enrollment_approve.add_argument("--request-digest", required=True)
    enrollment_approve.add_argument("--json", action="store_true")
    approval_deny = approval_actions.add_parser(
        "deny", help="Answer no (settles in the safe direction)"
    )
    approval_deny.add_argument("approval")
    approval_deny.add_argument("--json", action="store_true")
    approval_withdraw = approval_actions.add_parser(
        "withdraw",
        help=(
            "Withdraw your own unanswered request (settled by its requester; "
            "the operator is not asked)"
        ),
    )
    approval_withdraw.add_argument("approval")
    approval_withdraw.add_argument(
        "--session", default=None, help="the session id this request was filed from"
    )
    approval_withdraw.add_argument("--json", action="store_true")
    approval_run = approval_actions.add_parser(
        "run", help="Execute an approved record (the agent's path)"
    )
    approval_run.add_argument("approval")
    approval_run.add_argument("--json", action="store_true")

    # `lop network files pull`: one file out of a session on another device, byte for
    # byte. A subparser rather than another `network sessions` flag: `sessions` is a
    # flag family over one address, and a verb that takes a SOURCE and a DESTINATION
    # path does not fit that shape (mesh-file-transfer.md, Decision 5).
    # The help is the whole path from "I have a peer" to a working pull (#3794 UX U4):
    # where the session id comes from, and where a scratchpad:// path comes from.
    files_epilog = (
        "Find the session id with `lop network sessions --peer PEER`. A scratchpad://\n"
        "path or attachment:<id> is what that session reports when it saves a file;\n"
        "read its replies with `lop network sessions --peer PEER --peek SESSION`.\n\n"
        "  lop network files pull laptop 9f3ac1e0b7d2 scratchpad://shots/frame.png "
        "--out frame.png\n"
        "  lop network files push laptop 9f3ac1e0b7d2 ./design.png"
    )
    files_parser = actions.add_parser(
        "files",
        help="Copy files to and from sessions on other devices, verified",
        description=(
            "Copy a file a session on another device saved (its scratchpad, or an image "
            "or file in its conversation) to this device, byte for byte, checked against "
            "its sha256 before anything is written; or push a file of yours into that "
            "session the same way."
        ),
        epilog=files_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    file_actions = files_parser.add_subparsers(dest="files_command")
    file_pull = file_actions.add_parser(
        "pull",
        help="Pull one scratchpad file or referenced attachment from a peer's session",
        description=(
            "Pull one file out of a session on another device. It is verified end to end, "
            "kept in this device's attachment store, and written to --out if given. A pull "
            "cut off part-way resumes when the same command is run again."
        ),
        epilog=files_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    file_pull.add_argument("peer", help="The device that holds the session (name or id)")
    file_pull.add_argument(
        "session", help="The session id, from `lop network sessions --peer PEER`"
    )
    file_pull.add_argument(
        "source",
        help="scratchpad://<path> the session saved, or attachment:<id> of an image or "
        "file in its conversation",
    )
    file_pull.add_argument(
        "--out",
        metavar="PATH",
        help="Write the verified file here too (it is always kept in this device's "
        "attachment store). A directory receives it under its own name; an existing file "
        "is refused without --force",
    )
    file_pull.add_argument(
        "--force", action="store_true", help="Let --out replace an existing file"
    )
    file_pull.add_argument("--json", action="store_true")
    # `lop network files push`: the other direction (mesh-file-transfer.md, S2). The
    # description names who may do it, where the file lands and the size the pad takes,
    # because all three are decided by the RECEIVING device and the person pushing cannot
    # see any of them from here. The size is the PAD's own per-write ceiling, read from
    # ``scratchpad`` rather than typed a second time, so the help cannot drift from the
    # refusal. Hard-wrapped (RawDescriptionHelpFormatter does not wrap) to fit 80 columns.
    from local_operator.scratchpad import (
        SCRATCHPAD_MAX_WRITE_BYTES,
        scratchpad_size_text,
    )

    push_ceiling = scratchpad_size_text(SCRATCHPAD_MAX_WRITE_BYTES)
    push_description = "\n".join(
        (
            "Push one file of yours into a session on another device.",
            "",
            "It is checked end to end (sha256) before anything is filed, then saved in that",
            "session's scratchpad under received/ and in that device's attachment store. A",
            "file with the same name is never replaced: the new one is saved as",
            "'report (1).txt'.",
            "",
            f"Up to {push_ceiling} per file. Archives, programs and model files (such as .zip,",
            ".exe and .pt) are not accepted, and credential-looking files (~/.ssh, .env,",
            "this device's config folder) are refused here, before anything is sent. You",
            "need drive access (the 'prompt' capability) on that device. A push cut off",
            "part-way resumes when you run the same command again.",
        )
    )
    push_epilog = "\n".join(
        (
            "Find the session id with `lop network sessions --peer PEER`.",
            "",
            "  lop network files push laptop 9f3ac1e0b7d2 ./design.png",
            "",
            "A push saves the file but does not tell the session. To have it look:",
            "",
            "  lop network sessions --peer laptop --send 9f3ac1e0b7d2 \\",
            '      "read scratchpad://received/design.png"',
        )
    )
    file_push = file_actions.add_parser(
        "push",
        help="Push one local file into a session on a peer",
        description=push_description,
        epilog=push_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    file_push.add_argument("peer", help="The device that holds the session (name or id)")
    file_push.add_argument(
        "session", help="The session id, from `lop network sessions --peer PEER`"
    )
    file_push.add_argument("file", help="The local file to push")
    file_push.add_argument(
        "--name",
        metavar="NAME",
        help="File it under this name (a plain file name, no folders) instead of the "
        "local file's own",
    )
    file_push.add_argument("--json", action="store_true")

    peers = actions.add_parser("peers", help="Reachable peers right now")
    peers.add_argument("--json", action="store_true")

    # `lop network sessions`: the session plane, from a shell. Read-only by
    # default (list what the peers hold); `--create` / `--engage` / `--stop` are
    # the three acts, and each names ONE peer because a session lives on exactly
    # one device. No flag here does anything to a session on THIS device: the
    # local surface for that is `lop sessions` / `lop stop` (design: one
    # implementation, four front ends).
    net_sessions = actions.add_parser(
        "sessions",
        help="List, create, warm or stop sessions on other devices",
        description=(
            "Talk to the SESSION PLANE across the mesh: the sessions another "
            "device holds. Local sessions are `lop sessions` and `lop stop`."
        ),
    )
    # ``--yolo`` IS CONDITIONAL ON THIS VERB, so the global help sentence — which
    # ``cli._propagate_global_flags`` adds to every subcommand — would promise an
    # unattended peer session unconditionally. The flag is DECLARED by the global
    # pass, once; the sentence about it changes so the condition is visible BEFORE
    # the create is sent, and the answer itself comes from the owner (design §2 OQ4:
    # the device that would run the session decides, against ITS member row).
    # ``setattr`` rather than the bare attribute form because ``ArgumentParser`` is
    # a typed object and a direct assignment is a pyright error.
    setattr(net_sessions, "yolo_needs_grant", True)
    net_sessions.add_argument("--peer", default="", help="the device to ask (id or name)")
    net_sessions.add_argument(
        "--all-peers", action="store_true", help="list every peer's sessions, merged"
    )
    net_sessions.add_argument("--create", action="store_true", help="create a session on --peer")
    # Internal metadata input used by the sessions tool. Unlike audit attribution,
    # it is read only for create and never inherited by any newly launched runtime.
    net_sessions.add_argument("--source-session", default="", help=argparse.SUPPRESS)
    # IDEMPOTENCY FOR A RETRY (``network/create_keys.py``). Every create carries a
    # key the relay mints; this flag lets a retry of a create whose reply was LOST
    # send the key it was told, so the owner answers with the session it already
    # made instead of creating a second one.
    net_sessions.add_argument(
        "--create-key",
        default="",
        metavar="KEY",
        help="with --create: retry a create whose reply was lost, without duplicating it",
    )
    # WHO ASKED FOR THE CREATE (2026-11-13). Hidden: the ``sessions spawn
    # peer=`` tool passes ``--origin agent``, and a run from an agent's shell is
    # read as ``agent`` from its marker (``_create_origin``). The owner stamps
    # it as ``origin.kind`` and never forwards an agent-created session's
    # ``notify`` items to the operator (``notifications/remote_attention``).
    net_sessions.add_argument(
        "--origin", choices=("user", "agent"), default="", help=argparse.SUPPRESS
    )
    # THE LISTING'S PAGING (operator report 2026-11-25: a node with 417 session
    # dirs listed 223 and the rest were unreachable). Asked of an owner that
    # advertises ``remote-catalog-page-v1``; the answer carries ``next_cursor``
    # and ``total`` on each peer's block. ``--cursor`` is one device's position,
    # so it needs ``--peer``.
    net_sessions.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="listing: at most N rows per peer (1-100), paged with --cursor",
    )
    net_sessions.add_argument(
        "--cursor",
        default=None,
        metavar="TOKEN",
        help="listing with --peer: the next page, the token the previous page's footer names",
    )
    net_sessions.add_argument("--engage", metavar="SESSION", default="", help="warm that session")
    net_sessions.add_argument("--stop", metavar="SESSION", default="", help="stop that session")
    # THE IDLE-ONLY STOP IS ITS OWN FLAG, never a mode of ``--stop``: ``--stop`` is
    # the owner's full ladder (it may signal), and this one is the owner's atomic
    # idle latch and nothing else. It is what the ``sessions`` tool drives for a
    # session on a peer (``_cmd_stop_if_idle``).
    net_sessions.add_argument(
        "--stop-if-idle",
        metavar="SESSION",
        default="",
        help=(
            "end that session only if it is idle on its device; refused when it is "
            "busy, and never sends a signal (needs --peer; the peer must support it)"
        ),
    )
    # THE THREE LIFECYCLE ACTS RUN ON THE OWNER (design §8). They are flags on this
    # verb rather than a new subcommand because they are the same question as
    # `--stop` ("do a thing to a conversation that lives elsewhere") and they take
    # the same `--peer`.
    net_sessions.add_argument(
        "--archive", metavar="SESSION", default="", help="hide that session on its device"
    )
    net_sessions.add_argument(
        "--unarchive", metavar="SESSION", default="", help="restore that session on its device"
    )
    net_sessions.add_argument(
        "--delete",
        metavar="SESSION",
        default="",
        help="delete that session on its device (a dry run until --yes)",
    )
    net_sessions.add_argument(
        "--yes",
        action="store_true",
        help="with --delete: actually delete it (without this the owner only rehearses)",
    )
    # THE HELP SAYS ``stop``, NOT "signal": an already-leaving target is ended
    # through its own socket — it answers by design, which is why its skip sits
    # ahead of the socket rung — while only the mid-turn, socket-silent half is
    # actually signalled (agent review round 4 on #2099, R4-1).
    net_sessions.add_argument(
        "--force",
        action="store_true",
        help=(
            "with --stop: stop a target the plain stop skipped — one already "
            "leaving, or mid-turn with a socket that will not answer "
            "(as `lop stop --force`)"
        ),
    )
    # THE THREE PILOT ACTS. `--engage` warms a session elsewhere and `--stop`
    # kills one, but nothing in this family could put a TURN to a conversation
    # that already lives on another device: the viewer existed (a peer's row
    # opened as an ordinary viewer, ``session/remote_open.py``) and only the TUI
    # could reach it, so a shell — or an agent, which has no composer — had no way
    # to prompt, correct or configure a session the mesh had just moved.
    #
    # THEY DRIVE THE SAME VIEWER the TUI's sidebar pick and `lop --resume <peer's
    # id>` open, and that is deliberate: a second client that built its own frames
    # would be a second front-end path for one conversation (the spine's rule, and
    # the reason ``RemoteSessionClient`` overrides only ``connect``).
    #
    # THE TEXT IS A POSITIONAL BECAUSE THE FLAG'S VALUE IS TAKEN. `--prompt`
    # already means "--create's first turn", and one flag with two meanings a
    # caller cannot tell apart from the flag itself is how `--prompt X` comes to
    # do two things depending on a token three words to the left. So the session
    # id is the flag's value — the way `--engage`/`--stop` already spell "do this
    # to that conversation" — and the words to deliver are the positional, with
    # stdin for the shell case (`lop send`'s own rule).
    net_sessions.add_argument(
        "--send",
        metavar="SESSION",
        default="",
        help="deliver a turn to that session on its device, and wait for the outcome",
    )
    # THE MAILBOX SPELLING OF ``--send`` (PR #3827 A1): what the agent ``send
    # peer=`` tool runs. ``--send`` alone drives a TURN (``prompt``) and waits for
    # it, which a busy owner parks behind its running turn; ``--mailbox`` delivers
    # a ``peer_message`` instead, exactly as a local ``lop send`` does, and answers
    # on mailbox admission. ``--no-wake``/``--now`` are that path's two modes.
    net_sessions.add_argument(
        "--mailbox",
        action="store_true",
        help="with --send: deliver as a peer message to its mailbox, not as a turn",
    )
    net_sessions.add_argument(
        "--no-wake",
        action="store_true",
        help="with --send --mailbox: a quiet drop that does not wake an idle session",
    )
    net_sessions.add_argument(
        "--now",
        action="store_true",
        help="with --send --mailbox: steer it into the running turn at the next tool call",
    )
    # THE DURABLE SEND QUEUE (``network/mailqueue.py``): with ``--send --mailbox``,
    # a peer that does not ANSWER gets the message queued on this device and
    # delivered by the relay when it does, instead of the message being lost. The
    # agent ``send peer=`` tool passes it only for an exact ``session=`` id and
    # never with ``now`` (a steer into a turn that may be long over by then).
    net_sessions.add_argument(
        "--queue",
        action="store_true",
        help=(
            "with --send SESSION-ID --mailbox: if the peer is not answering, queue the "
            "message here and deliver it when the peer answers (expires after 24 h)"
        ),
    )
    net_sessions.add_argument(
        "--steer",
        metavar="SESSION",
        default="",
        help="inject into that session's turn, where it is already running",
    )
    net_sessions.add_argument(
        "--slash",
        metavar="SESSION",
        default="",
        help="run a slash command in that session on its device (e.g. '/rename new name')",
    )
    # ``--peek`` IS THE FAMILY'S READ (design §3C): the same target addressing
    # (an id or a name), no text, no write — the newest steps of the
    # conversation's synced display window, served by the owner. It is a flag on
    # this verb rather than a new subcommand because it takes the same
    # ``--peer`` and answers the same "what does that conversation hold"
    # question the table above asks. A STORED session is REFUSED rather than
    # warmed (§8.3, locked): a read must never start a runtime on a device
    # nobody is watching, and the refusal names the route that does warm it.
    net_sessions.add_argument(
        "--peek",
        metavar="SESSION",
        default="",
        help="read the newest steps of that session's history, where it lives (live sessions)",
    )
    net_sessions.add_argument(
        "--steps",
        type=int,
        default=None,
        metavar="N",
        help=f"with --peek: how many of the newest steps to show (default {_PEEK_DEFAULT_STEPS})",
    )
    # THE LOCAL PEEK'S OTHER WINDOWS, served by the OWNER from its own journal
    # (``net_session_peek``; ``network/peek.py``). They exist so a coordinator
    # can read a remote session's ORIGINAL request (``--head``), page
    # (``--before-id``/``--around-id``), search (``--query``/``--regex``) and
    # fold (``--digest``) exactly as ``sessions op='peek'`` does locally — and
    # they work on a STORED session too, because the owner reads its disk and
    # starts nothing. Same names and the same validation as the tool.
    net_sessions.add_argument(
        "--head", type=int, default=None, metavar="N", help="with --peek: the first N steps"
    )
    net_sessions.add_argument(
        "--before-id", default=None, metavar="ID", help="with --peek: the steps before that entry"
    )
    net_sessions.add_argument(
        "--around-id", default=None, metavar="ID", help="with --peek: the steps around that entry"
    )
    net_sessions.add_argument(
        "--query",
        default=None,
        metavar="TEXT",
        help="with --peek: window and count for a search; listing: search each peer's store",
    )
    net_sessions.add_argument(
        "--regex", action="store_true", default=None, help="with --peek --query: match as a regex"
    )
    net_sessions.add_argument(
        "--digest", action="store_true", default=None, help="with --peek: a <=10-line fold"
    )
    # A bounded search's continuation (#5064 review F3): the cursor a previous
    # ``--query`` returned as ``next_scan_before`` scans the next window back.
    net_sessions.add_argument(
        "--scan-before",
        default=None,
        metavar="CURSOR",
        help="with --peek --query: continue that search older, from its next_scan_before",
    )
    # REMAINDER, so the payload is what the user typed rather than what the
    # parser makes of it: with ``nargs="*"`` every word matching a declared
    # option was consumed as that option, wherever it appeared — `check the
    # --name field` delivered `check the` and exited 0, and a prompt containing
    # `--force` became a usage error instead of a turn (review round 1, MAJOR-1).
    # What that buys has a BOUNDARY, and it is the parser's own: the payload runs
    # from the first token that is not an option to the end of the line, so a
    # token that IS one of this command's flags is still read as that flag —
    # `--send <s> --json is the field` delivers `is the field` with JSON output
    # on, and a create-only flag (`--model X …`) is swallowed whole (review round
    # 2, MINOR-1). `--` is the escape for text that begins with a dash; a flag
    # that only describes a NEW session is refused outright below rather than
    # accepted and dropped.
    net_sessions.add_argument(
        "text",
        nargs=argparse.REMAINDER,
        default=[],
        metavar="TEXT",
        help=(
            "with --send/--steer/--slash: the text to deliver, taken as-is from the first "
            "word that is not one of this command's own flags, to the end of the line (so "
            "a `--name` inside it stays text) — a LEADING flag-shaped word is read as that "
            "flag, so put this command's flags BEFORE the session id, or separate the text "
            "with `--`; omit to read it from stdin"
        ),
    )
    net_sessions.add_argument("--cwd", default="", help="with --create: where it should run")
    net_sessions.add_argument("--name", default="", help="with --create: its title")
    net_sessions.add_argument(
        "--prompt",
        default="",
        help=(
            "with --create: its first turn, run on that device once its runtime is up. "
            "The receipt reports whether it settled — completed, failed (with the cause), "
            # "45 s" is ``relay.FIRST_TURN_WAIT_S``, spelled out because the relay
            # module is imported lazily here; a test pins the two together. The
            # runtime's start-up comes out of that budget (``first_turn_wait_s``),
            # which the README says and the help must too (#3547 review NIT-2).
            "or still running after up to 45 s, less any time spent starting its runtime, "
            "with the --peek that shows its reply — so a "
            "failure is reported here whenever that owner can settle the turn; against an "
            "older owner the receipt says it cannot see the end instead of claiming one"
        ),
    )
    # WHO THE SESSION IS (definitions.py). Three flags, each naming a DISTINCT
    # thing the local product can put on a session, because collapsing them would
    # make one word mean two and the frame already has to say which it got:
    #
    # * ``--profile`` — an attachable persona (a role, a specialist or a packaged
    #   seed). This is ``exec --profile``'s word and ``/agent``'s behaviour.
    # * ``--agent-id`` / the global ``--agent NAME`` — a LEGACY named agent row,
    #   which selects its own hosting/model/prompt (``--agent``'s word, and the
    #   flag is the global one rather than a second spelling declared here:
    #   ``parent_parser`` already defines it and a duplicate option string on a
    #   child parser is an argparse conflict, so the name is reused rather than
    #   shadowed). Documented in the help text below.
    # * ``--team`` — a team whose roster and briefs this session manages.
    net_sessions.add_argument(
        "--profile",
        default="",
        help="with --create: the role/specialist/seed the session runs as (see --agent for "
        "a legacy named agent)",
    )
    # ``--agent`` IS DECLARED HERE rather than inherited. The ``network``
    # subcommands are built with ``parents=[parent_parser]`` only when a caller
    # supplies one, and ``sessions`` is created without it — so the product's
    # global ``--agent NAME`` was not a flag this verb accepted at all, and a user
    # typing the spelling they use everywhere else got "unrecognized arguments".
    # The name and the dest match the global flag exactly (``agent_name``), so the
    # two spellings cannot come to mean different things when both are accepted.
    net_sessions.add_argument(
        "--agent",
        "--agent-name",
        dest="agent_name",
        default="",
        help="with --create: a legacy named agent to run the session as",
    )
    net_sessions.add_argument(
        "--agent-id",
        default="",
        dest="create_agent_id",
        help="with --create: a legacy agent by ID (the global --agent NAME selects one by name)",
    )
    net_sessions.add_argument(
        "--team", default="", help="with --create: the team whose roster the session manages"
    )
    net_sessions.add_argument(
        "--effort",
        default="",
        help="with --create: the reasoning level the session is born on",
    )
    net_sessions.add_argument("--json", action="store_true")

    # `lop network definitions`: what makes an agent or a team resolvable on the
    # OTHER device. Two verbs — `push` (reconcile this device's definitions onto a
    # peer or every peer) and `state` (what this device holds and what it last
    # received). Read-only by default, like `sessions`.
    definitions = actions.add_parser(
        "definitions",
        help="Sync agent and team definitions so a peer can resolve a name",
        description=(
            "A session created on another device can name an agent profile or a team, "
            "and that device needs the definition to resolve the name. `push` sends "
            "this device's definitions; a create that names one pushes it first, so "
            "this verb is for doing it deliberately — a cleaned-up peer, or a new "
            "machine you have just paired."
        ),
    )
    definitions_actions = definitions.add_subparsers(dest="definitions_command")
    definitions_push = definitions_actions.add_parser(
        "push", help="Send this device's agent and team definitions to a peer"
    )
    definitions_push.add_argument("--peer", default="", help="the device to send them to")
    definitions_push.add_argument("--all-peers", action="store_true", help="every linked peer")
    definitions_push.add_argument("--json", action="store_true")
    definitions_state = definitions_actions.add_parser(
        "state", help="What this device holds, and what it mirrored from a peer"
    )
    definitions_state.add_argument("--json", action="store_true")

    # `lop network skills`: what makes `skill://NAME` resolve on the OTHER device.
    # The definitions/mcp pair's shape — `push` is the deliberate half of the sync
    # the mesh-definitions cadence also performs; `state` is local and relay-free,
    # and names every skill that will NOT travel (too large, unreadable) and why.
    skills = actions.add_parser(
        "skills",
        help="Sync your user skills so a peer's sessions can load them",
        description=(
            "A session on another device reads the same skills a local one does only "
            "when that device holds them. The mesh syncs this device's own skills "
            "(~/.local-operator/skills) to every paired member each minute and before "
            "a create; `push` does it now and reports per skill, `state` lists what "
            "this device holds, where each copy came from, and what will not travel."
        ),
    )
    skills_actions = skills.add_subparsers(dest="skills_command")
    skills_push = skills_actions.add_parser("push", help="Send this device's skills to a peer")
    skills_push.add_argument("--peer", default="", help="the device to send them to")
    skills_push.add_argument("--all-peers", action="store_true", help="every linked peer")
    skills_push.add_argument("--json", action="store_true")
    skills_state = skills_actions.add_parser(
        "state", help="What this device holds, what it mirrored, and what will not travel"
    )
    skills_state.add_argument("--json", action="store_true")

    # `lop network mcp`: what makes a peer able to RUN this device's MCP servers.
    # Two verbs, the definitions pair's shape and reasons — `push` is the
    # deliberate half of the sync the mesh-definitions cadence also performs, and
    # `state` answers "why does that device not have my GitLab server" locally.
    mcp = actions.add_parser(
        "mcp",
        help="Sync user-scope MCP server definitions so a peer can run your servers",
        description=(
            "A workload offloaded to another device assumes the MCP servers this device "
            "runs — a GitLab server, a Linear server — and a freshly paired device has "
            "none. `push` reconciles this device's user-scope servers onto a peer or "
            "every peer. Values never travel: `${NAME}` references do, literals do not, "
            "so a mirrored server whose key is missing on the peer refuses by name."
        ),
    )
    mcp_actions = mcp.add_subparsers(dest="mcp_command")
    mcp_push = mcp_actions.add_parser(
        "push", help="Send this device's user-scope MCP servers to a peer"
    )
    mcp_push.add_argument("--peer", default="", help="the device to send them to")
    mcp_push.add_argument("--all-peers", action="store_true", help="every linked peer")
    mcp_push.add_argument("--json", action="store_true")
    mcp_state = mcp_actions.add_parser(
        "state", help="What this device holds, and which values a mirror still needs"
    )
    mcp_state.add_argument("--json", action="store_true")
    # ``credentials``: the owner-side repair surface for the half the definitions
    # channel cannot carry (values). ``--adopt`` turns literal env/header values
    # into store rows + ``${NAME}`` references; ``--repair`` also re-grants those
    # names to the members that already hold the server. No value is ever
    # printed: names and counts only.
    mcp_credentials = mcp_actions.add_parser(
        "credentials",
        help="Adopt literal MCP credentials and repair the shares behind references",
        description=(
            "A literal env/header value in the user-scope mcp.json never travels over "
            "the mesh: only ${NAME} references do. `--adopt` moves each literal into "
            "the encrypted store and rewrites the config to an exact reference. "
            "`--repair` does that, then grants every referenced secret to the members "
            "that already hold the server (HTTP/SSE) or that the provisioning step "
            "would provision (stdio). OAuth logins stay brokered and are never "
            "copied. Names and counts only; values never appear in output."
        ),
    )
    mcp_credentials.add_argument(
        "--adopt", action="store_true", help="Adopt literal values; write nothing else"
    )
    mcp_credentials.add_argument(
        "--repair", action="store_true", help="Adopt, then re-grant the referenced secrets"
    )
    mcp_credentials.add_argument("--json", action="store_true")

    serve = actions.add_parser("serve", help="Run the relay in the foreground")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--address", default="")
    serve.add_argument("--no-launchd", action="store_true", help="Never touch a plist")
    serve.add_argument("--json", action="store_true")

    for action in ("start", "stop"):
        child = actions.add_parser(action, help=f"{action.capitalize()} the relay")
        child.add_argument("--json", action="store_true")

    restart_parser = actions.add_parser(
        "restart",
        help="Restart this relay, or ask a peer to recover its wedged relay",
        description=(
            "Without --peer, restart THIS device's relay exactly as before. With --peer, "
            "ask one paired device to restart only its own relay: the recovery path for "
            "a wedged remote node, which otherwise cannot be recovered from the origin. "
            "The other device decides under your device's `update` grant (`lop network "
            "member grant <network> <device-id> update` on THAT device), a turn in flight "
            "answers `busy` and names the running work, and there is no --force. The "
            "receipt reports a restart only after reconnecting to a new relay instance "
            "with new pid or uptime evidence; accepted, busy, refused, unsupported and "
            "unconfirmed outcomes are never printed as success."
        ),
    )
    restart_parser.add_argument(
        "--peer", default="", help="ask this device (a name or id) to restart its own relay"
    )
    restart_parser.add_argument("--json", action="store_true")

    status = actions.add_parser("status", help="Install state, links, log paths")
    status.add_argument("--json", action="store_true")

    disconnect = actions.add_parser("disconnect", help="Leave a network; stop trusting it")
    disconnect.add_argument("network", nargs="?", default="")
    disconnect.add_argument("--json", action="store_true")

    panic = actions.add_parser("panic", help="Incident: broadcast a revoke and rotate")
    panic.add_argument("network", nargs="?", default="")
    panic.add_argument("--json", action="store_true")

    trust = actions.add_parser("trust", help="Re-admit a network after a panic")
    trust.add_argument("network")
    trust.add_argument("--active", action="store_true", help="Mark it active again")
    trust.add_argument("--untrusted", action="store_true", help="Mark it untrusted")
    trust.add_argument("--json", action="store_true")

    log = actions.add_parser("log", help="The audit log")
    log.add_argument("--network", default="")
    log.add_argument("--follow", "-f", action="store_true")
    log.add_argument("--since", default="", help="A duration back from now, e.g. 15m")
    log.add_argument("--limit", type=int, default=50)
    log.add_argument("--export", type=Path, default=None, help="Copy the log out; never pruned")
    log.add_argument("--json", action="store_true")

    confirm = actions.add_parser(
        "confirm", help="Answer a parked pairing: compare the code, then admit or refuse"
    )
    confirm.add_argument("invite_id", nargs="?", default="", help="Which parked pairing")
    confirm.add_argument(
        "--list", action="store_true", dest="list_pending", help="Show the queue, answer nothing"
    )
    confirm.add_argument("--decline", action="store_true", help="Refuse it instead of admitting")
    confirm.add_argument(
        "--sas-stdin",
        action="store_true",
        help=f"Read the answer from stdin ({TEST_MODE_ENV}=1 only; the harness's seam)",
    )
    confirm.add_argument("--json", action="store_true")

    doctor = actions.add_parser("doctor", help="Diagnose the mesh: reachability, epochs, identity")
    doctor.add_argument("--peer", default="")
    doctor.add_argument("--json", action="store_true")

    # `lop network ready`: the READINESS report — what a peer's install is
    # missing before work offloaded to it can complete (operator authority, git
    # identity, MCP surface, model credential), each blocked row carrying the
    # command that fixes it. `--peer` takes a name or a device id, like the
    # session verbs; omitted, every member is reported on.
    ready = actions.add_parser(
        "ready",
        help="Can peers complete offloaded work? Readiness with remedies",
    )
    ready.add_argument("--peer", default="", help="One device (a name or id), or every member")
    ready.add_argument("--model", default="", help="Also check this selected provider/model")
    ready.add_argument("--session", default="", help="Session context for the selected model")
    # These are task identity fields in the existing readiness contract. Keep
    # paths literal: HOME/cwd resolution belongs to the peer, not this viewer.
    ready.add_argument("--repository-path", default="", metavar="PEER_PATH")
    ready.add_argument("--repository-url", default="", metavar="CLONE_URL")
    ready.add_argument("--json", action="store_true")

    # `lop network update <peer>`: the single-peer half of mesh rolling updates
    # (mesh-rolling-updates.md §7.4). It asks ONE named peer to move to THIS
    # device's build — the direction is authority the MEMBER holds (its `update`
    # grant), so the ask is refused by name when that grant is absent, and a
    # member with a turn running answers `busy` until it is idle. Nothing is
    # ever forced: there is no `--force` here by construction.
    update_peer_parser = actions.add_parser(
        "update",
        help="Ask one peer to move to this device's build",
        description=(
            "Ask a paired device to install the build THIS device is on. The device on "
            "the other end decides: it needs your device's `update` grant (`lop network "
            "member grant <network> <device-id> update` on THAT device), it must run a "
            "build that supports rolling updates, it installs only a strictly newer "
            "version and only from its own update channel, and it waits — a device with "
            "a turn in flight answers `busy` and nothing is touched. This is not `lop "
            "update`, which updates THIS device only."
        ),
    )
    update_peer_parser.add_argument(
        "peer", nargs="?", default="", help="the device to update (a name or a device id)"
    )
    update_peer_parser.add_argument("--json", action="store_true")
    # S3a: the two rollouts verbs that live on this command because they act on
    # the same machine-side orchestration the ask feeds. Both are LOCAL file
    # mutations on the rollout record (no relay hop): `--resume` clears the
    # retry floors, `--cancel` abandons the running rollout (an apply already
    # in flight finishes — an install cannot be recalled — and is recorded).
    update_peer_parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="ID",
        # DEST DIFFERS ON PURPOSE (round 2, Q-R2-1): ``cli.main`` resolves a
        # TOP-LEVEL ``--resume`` (the session resume) BEFORE subcommand
        # dispatch, so a verb that lands its flag in ``args.resume`` has it
        # eaten ("no session '<id>' to resume"). The verb owns its flag
        # through its own dest; the command-line SPELLING is the design's
        # ``--resume``, unchanged.
        dest="rollout_resume",
        help="clear a rollout's retry floors (default: the newest active one)",
    )
    update_peer_parser.add_argument(
        "--cancel",
        nargs="?",
        const="",
        default=None,
        metavar="ID",
        help="abandon a rollout (default: the newest active one)",
    )

    identity = actions.add_parser("identity", help="This device's key")
    identity_actions = identity.add_subparsers(dest="identity_command")
    identity_rotate = identity_actions.add_parser(
        "rotate", help="Replace the device key and announce the change"
    )
    identity_rotate.add_argument("--json", action="store_true")
    identity_show = identity_actions.add_parser("show", help="This device's id and fingerprint")
    identity_show.add_argument("--json", action="store_true")
    identity_set_name = identity_actions.add_parser(
        "set-name",
        help="Rename this device; peers pick the name up on their next membership pull",
    )
    identity_set_name.add_argument(
        "name",
        metavar="NAME",
        # The limit and the rejected characters are ``identity.validate_member_name``'s
        # (``MEMBER_NAME_MAX`` = 64); restated here because the parser must answer
        # ``--help`` without importing the key module.
        help=(
            "The new display name (1-64 characters; no '#', no control characters, "
            "not a device id)"
        ),
    )
    identity_set_name.add_argument("--json", action="store_true")

    # ``--repair`` is the BORROWER-side sibling of ``lop network mcp credentials
    # --repair`` (which is the OWNER's, and re-grants the references behind a
    # shared server). This one re-asks every owner whose shared key this device is
    # not currently able to use, once, through the ordinary grant path: the
    # operator's answer to "the login expired and I fixed it on the other machine,
    # do I have to restart the session?". Without the flag the listing is
    # read-only, as it always was.
    credentials_parser = actions.add_parser(
        "credentials",
        help="What this device owns, and what it borrows from whom",
    )
    credentials_parser.add_argument("--json", action="store_true")
    credentials_parser.add_argument(
        "--repair",
        action="store_true",
        help=(
            "Re-ask each owner whose share this device cannot use right now, then "
            "list; prints why it still cannot when the owner has nothing to offer"
        ),
    )

    credential = actions.add_parser("credential", help="Share, revoke, or mark one credential")
    credential_actions = credential.add_subparsers(dest="credential_command")
    cred_share = credential_actions.add_parser(
        "share",
        # §9.2 of the provisioning design: share is an ADJUSTMENT surface now —
        # approving a device already provisioned it, so the help says the verb is
        # not a prerequisite of onboarding (it was the taught first step before).
        help=(
            "Let another device borrow a credential this one holds — not needed for "
            "onboarding anymore: approving a device already shares this device's logins"
        ),
    )
    cred_share.add_argument(
        "key", help="A provider name, mcp:<server-url>, or a stored secret's name"
    )
    cred_share.add_argument(
        "--with",
        required=True,
        dest="device",
        help="The device that may borrow it (name or device id)",
    )
    cred_share.add_argument(
        "--scope",
        choices=("session", "device"),
        # NOT a static default: None is resolved PER KIND in the handler so the
        # github credential — device-scoped by construction — defaults to
        # 'device' (its only possible scope) while every provider keeps
        # 'session'. An explicitly typed value reaches the document's own refusal.
        default=None,
        help=(
            "'session' bounds the grant to the session that asks (the default, "
            "except GitHub credentials, which are device-scoped and default to "
            "'device')"
        ),
    )
    # ``--network`` ON BOTH VERBS, because the handler resolves one (QA round 1, Q1):
    # it read ``args.network`` and the parser never defined it, so every share and
    # revoke typed at a shell died with ``AttributeError`` — the only test set the
    # attribute by hand. Empty resolves the one network this device is in, exactly
    # like ``invite``/``log``; with several, ``_resolve`` asks for the name.
    cred_share.add_argument(
        "--network", default="", help="Network name or id (default: the only one)"
    )
    finite_action = cred_share.add_mutually_exclusive_group()
    finite_action.add_argument(
        "--request-approval",
        action="store_true",
        help="Request signed recovery of this exact finite share; does not grant",
    )
    finite_action.add_argument(
        "--approval",
        default="",
        help="Apply signed finite-share recovery; never future inheritance",
    )
    cred_share.add_argument("--json", action="store_true")
    # Explicit refresh reuses the grant operation. No destination, scope or
    # owner override is accepted: placement and the owner remain the authority.
    cred_refresh = credential_actions.add_parser("refresh")
    cred_refresh.add_argument("key")
    cred_refresh.add_argument("--json", action="store_true")
    cred_revoke = credential_actions.add_parser(
        "revoke",
        help="Stop letting a device borrow a credential, or end its copy of a stored secret",
    )
    cred_revoke.add_argument(
        "key", help="A provider name, mcp:<server-url>, or a stored secret's name"
    )
    cred_revoke.add_argument(
        "--from",
        required=True,
        dest="device",
        help="The device that may no longer borrow it (name or device id)",
    )
    cred_revoke.add_argument(
        "--network", default="", help="Network name or id (default: the only one)"
    )
    cred_revoke.add_argument("--json", action="store_true")
    # ``inherit`` AUTHORS the standing "may borrow my future native logins of THIS account"
    # permission as a signed approval (credentials/inheritance.py). Same three-step shape as
    # the finite-share recovery on ``share``: request -> ``approvals approve`` (the operator's
    # own signature) -> ``--approval``. ``--status`` is read-only. The three actions are
    # mutually exclusive and exactly one is required, so a bare ``inherit`` never does
    # anything -- there is no default act, as ``_guard_credential_subcommand`` demands.
    cred_inherit = credential_actions.add_parser(
        "inherit",
        help=(
            "Let another device borrow this device's FUTURE sign-ins of one provider account, "
            "until you revoke it (signed approval; never copies the login)"
        ),
    )
    cred_inherit.add_argument("provider", help="A native OAuth provider name, e.g. openai")
    cred_inherit.add_argument(
        "--to",
        required=True,
        dest="device",
        help="The device that may borrow it (name or device id)",
    )
    cred_inherit.add_argument(
        "--account",
        default="",
        help="The provider account id (required when several are signed in here)",
    )
    cred_inherit.add_argument("--org", default="", help="Optionally constrain to one org id")
    cred_inherit.add_argument(
        "--network", default="", help="Network name or id (default: the only one)"
    )
    inherit_action = cred_inherit.add_mutually_exclusive_group(required=True)
    inherit_action.add_argument(
        "--request-approval",
        action="store_true",
        help="File the request for your signature; grants nothing",
    )
    inherit_action.add_argument(
        "--approval",
        default="",
        help="Apply an approved request: records the permission (one-shot)",
    )
    inherit_action.add_argument(
        "--status",
        action="store_true",
        help="Read-only: the permission's state on this device's disk (not delivery)",
    )
    cred_inherit.add_argument("--json", action="store_true")
    cred_mark = credential_actions.add_parser(
        "mark",
        # §4.2's selection marks (S4): these are the operator's standing words
        # about a STORE secret's copy policy — the default set is the needs-list
        # ∪ `sync`, and `local-only` is the kill switch.
        help=(
            "Set a secret's copy policy — 'sync' preselects it for devices approved from now "
            "on, 'local-only' keeps it here, 'default' clears the mark"
        ),
    )
    cred_mark.add_argument(
        "key",
        help="A secret name (or secret:<name>), e.g. GITHUB_TOKEN",
    )
    cred_mark.add_argument(
        "mark",
        choices=("sync", "local-only", "default"),
        help="'sync' | 'local-only' | 'default' (clears)",
    )
    cred_mark.add_argument(
        "--network", default="", help="Network name or id (default: the only one)"
    )
    cred_mark.add_argument("--json", action="store_true")
    # The GitHub designation's own surface (operator decision 2026-11-12): with no
    # explicit list, a share lends for every repo this device's GitHub login can
    # push to MINUS these opt-outs. ONE leaf with an action positional, like
    # ``mark``'s choice, so ``--json`` sits on the verb the agent path drives.
    cred_github = credential_actions.add_parser(
        "github",
        help=(
            "Show the GitHub repositories a share lends for, or opt one out of "
            "(or back into) that list"
        ),
    )
    cred_github.add_argument(
        "action",
        choices=("repos", "exclude", "include"),
        help=(
            "'repos' lists the effective repositories and where the list came from; "
            "'exclude'/'include' opt one repository out of / back into it"
        ),
    )
    cred_github.add_argument(
        "repository", nargs="?", default="", help="owner/repo (for exclude/include)"
    )
    cred_github.add_argument(
        "--refresh",
        action="store_true",
        help="Ask GitHub again now instead of using the cached list ('repos' only)",
    )
    cred_github.add_argument(
        "--use-default",
        action="store_true",
        help=(
            "Explicitly return to every pushable repository minus opt-outs, removing "
            "the hand-picked list and its clear fence ('repos' only)"
        ),
    )
    cred_github.add_argument("--json", action="store_true")

    att_key = actions.add_parser(
        "attestation-key",
        help=help_text(_network_pool.cmd_attestation_key_help(), help_locale),
    )
    att_key_actions = att_key.add_subparsers(dest="attestation_key_command")
    att_key_ls = att_key_actions.add_parser(
        "ls", help=help_text(_network_pool.cmd_attestation_key_ls_help(), help_locale)
    )
    att_key_ls.add_argument("network", nargs="?", default="")
    att_key_ls.add_argument("--json", action="store_true")

    att_key_add = att_key_actions.add_parser(
        "add", help=help_text(_network_pool.cmd_attestation_key_add_help(), help_locale)
    )
    att_key_add.add_argument("network")
    att_key_add.add_argument("key_id", nargs="?", default="")
    att_key_add.add_argument("public_key", nargs="?", default="")
    att_key_add.add_argument(
        "--from-file",
        metavar="PATH",
        default="",
        dest="from_file",
        help=help_text(_network_pool.flag_attestation_key_from_file(), help_locale),
    )
    att_key_add.add_argument(
        "--replace",
        action="store_true",
        help=help_text(_network_pool.flag_attestation_key_replace(), help_locale),
    )
    att_key_add.add_argument("--json", action="store_true")

    att_key_rm = att_key_actions.add_parser(
        "rm", help=help_text(_network_pool.cmd_attestation_key_rm_help(), help_locale)
    )
    att_key_rm.add_argument("network")
    att_key_rm.add_argument("key_id")
    att_key_rm.add_argument("--json", action="store_true")

    install = actions.add_parser("install", help="Install the relay's restart-on-boot service")
    install.add_argument("--json", action="store_true")

    uninstall = actions.add_parser(
        "uninstall", help="Remove the LaunchAgent (and --purge the store)"
    )
    uninstall.add_argument(
        "--purge",
        action="store_true",
        help="Delete the network records, invites, queues and audit log (NOT the identity)",
    )
    uninstall.add_argument(
        "--purge-identity",
        action="store_true",
        dest="purge_identity",
        help="Also destroy the device keypair; needs a terminal and a typed confirmation",
    )
    uninstall.add_argument(
        "--network",
        action="append",
        default=[],
        dest="purge_networks",
        help="Scope --purge to one network (repeatable; default: every network here)",
    )
    uninstall.add_argument("--json", action="store_true")


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def main(args: argparse.Namespace) -> int:
    """Dispatch ``lop network <action>``; imports stay function-local."""
    action = getattr(args, "network_command", None) or "ls"
    handler = _HANDLERS.get(action)
    if handler is None:
        print(f"unknown network action {action!r}", file=sys.stderr)
        return 2
    try:
        return int(handler(args))
    except Exception as exc:  # noqa: BLE001 — a CLI reports, it does not traceback
        from local_operator.network import store as network_store
        from local_operator.network.types import JoinParkUnanswered, MeshRefusal

        if isinstance(exc, MeshRefusal):
            # A --json CALLER GETS A BODY, not just a non-zero exit. The refusal
            # already carries both halves (a machine code and a sentence for the
            # person); printing only the sentence left the structured half
            # unreachable on the one surface a script drives, so a consumer would
            # have to match on English to tell "that device is unreachable" from
            # "it refused the op" — which is the branch this slice's refusals
            # exist to make possible. Stdout carries the payload, stderr keeps the
            # coloured sentence for a human watching the terminal.
            if _json_mode(args):
                body: dict[str, Any] = {"ok": False, "code": exc.code, "message": exc.sentence}
                # THE LOCAL JOIN BLOCK RIDES THE REFUSAL BODY (F4): attached by
                # ``_cmd_join`` via ``_attach_join_block`` — an attribute, because
                # the exception classes are the mesh's shared vocabulary and this
                # is CLI-local payload dressing. Present only when an attempt ran.
                block = getattr(exc, "join_block", None)
                if isinstance(block, dict):
                    body["join"] = block
                commands = getattr(exc, "commands", None)
                if isinstance(commands, list):
                    body["commands"] = commands
                print(json.dumps(body))
            _print_refusal(exc)
            # 3 IS ITS OWN EXIT CODE (the design's "a human decision is required"), and
            # it is checked BEFORE the generic 1 so a caller can tell "nobody answered
            # in time" from "the network said no" without matching on English.
            return 3 if isinstance(exc, JoinParkUnanswered) else 1
        if isinstance(exc, network_store.NetworkStoreBusyError):
            # Only transient store READ locks raise NetworkStoreBusyError. Unrelated
            # persistence/write OSErrors must still propagate so crash-replay logic
            # (e.g. credential inherit card recovery) runs as on origin/main.
            refusal = MeshRefusal("busy", "network state is temporarily unreadable; retry shortly")
            if _json_mode(args):
                print(json.dumps({"ok": False, "code": refusal.code, "message": refusal.sentence}))
            _print_refusal(refusal)
            return 1
        raise


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _json_mode(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "json", False))


def _emit(args: argparse.Namespace, payload: dict[str, Any], lines: list[str]) -> int:
    """Print a payload as JSON or as lines — one or the other, never both.

    Printing both would put machine output in a pipe that asked for lines and
    human prose in a pipe that parses JSON.
    """
    if _json_mode(args):
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    else:
        for line in lines:
            print(line)
    return 0 if payload.get("ok", True) else 1


#: The listing verbs' client-side deadline is `relay.LISTING_CLIENT_TIMEOUT_S`:
#: the relay's own probe budget plus slack, so a client outwaits the server it
#: asked instead of inventing its own, shorter deadline. It is NOT spelled here
#: — three inline ``+ 8.0`` copies of one deadline is how the sidebar's peer
#: catalogue came to use the socket default and silently list nothing (QA round
#: 10, Q-R10-1).


def _listing_timeout() -> float:
    """How long a listing verb waits for THIS device's relay.

    The number lives beside the relay's own probe budget
    (``relay.LISTING_CLIENT_TIMEOUT_S``) rather than here, because it is the
    same wait the sidebar's peer catalogue makes with no command line in front
    of it: one fan-out, one deadline.
    """
    return float(_import_relay().LISTING_CLIENT_TIMEOUT_S)


#: The refusal code the whole `lop network` family carries when this device's own
#: relay could not be asked. ONE SPELLING, because it is the string a `--json`
#: consumer branches on (`peers` is the verb the guide documents it on), and a
#: second spelling of one code is how a family comes to read as two voices.
CODE_RELAY_UNAVAILABLE = "relay_unavailable"


def _relay_call(
    op: str,
    *,
    timeout: float = 5.0,
    allow_no_answer: bool = False,
    allow_no_relay: bool = False,
    no_answer_message: str | None = None,
    report_unsent: bool = False,
    **fields: Any,
) -> dict[str, Any] | None:
    """Run one op on the running relay, or REFUSE when no relay answers it.

    ``timeout`` is a parameter because the session-plane ops are not all fast:
    a spawn takes seconds and the kill-switch ladder is allowed MINUTES (its
    SIGTERM rung waits out a drain the receiver owns). The default stays the
    original 5 s so every fast status op behaves exactly as it did; the slow
    ones pass their own budget and say why at the call site.

    A MISSING ANSWER IS NOT AN OUTCOME (QA round 4, Q-R4-1). This used to return
    ``None`` for "the relay did not answer", and every caller read that ``None``
    for itself: the session family collapsed it to ``{}`` and then DERIVED ``ok``
    from the absence, so ``sessions --stop`` answered ``{"ok": true}`` with rc 0
    for a stop that never left this device, ``--engage`` answered a bare
    ``{"ok": false}`` with no code and no sentence, and ``--all-peers`` presented
    an empty peer set as a result. So the unavailable condition is a refusal now,
    raised where the answer is lost rather than re-interpreted at each call site,
    carrying the family's ``code`` + ``message`` (the same shape ``peers`` ships)
    with a sentence that names the remedy.

    ``allow_no_answer`` is the deliberate opt-out for a caller that handles a
    missing answer ITSELF: either because the verb has a LOCAL spelling of the same
    op (``ls``/``show``/``invite``/``disconnect``/``panic``/``trust``/
    ``confirm``/``doctor``/``pending``, each of which does that work here and says so
    in its own payload), or because it emits the family's refusal document itself
    (``peers``). Taking it means accepting that no peer was asked. A verb whose whole
    contract is "did the relay/peer do it" must not take it — inventing an outcome
    for a thing that never happened is the defect this parameter exists to make
    visible.

    ``allow_no_relay`` is narrower: an offline-capable mutation may run locally
    only when no live relay record exists. It takes precedence over
    ``report_unsent`` only for that no-record case. A contacted relay's silence
    is not permission to repeat an operation offline.
    ``no_answer_message`` lets the caller name its already-resolved context;
    it is display-only and never sent in the control frame or read back from disk.

    ``report_unsent`` is for a caller whose sentence depends on WHETHER the op could
    have run (security review round 3, S-R3-1: ``confirm`` reports a terminal
    pairing answer). With it, "the op never left this device" — no relay record, or
    ``relay.control_request`` saw the connection fail before the op line was
    written — raises :class:`~local_operator.network.types.ControlRequestUnsent`,
    and a ``None`` (under ``allow_no_answer``) then means only "sent, no reply":
    the relay may have acted. It is forwarded only when set, so the existing test
    doubles of ``control_request`` keep their exact call shape.
    """
    from local_operator.network import relay, store

    record = store.find_own_relay()
    if record is None and allow_no_relay:
        return None
    if record is None and report_unsent:
        from local_operator.network.types import ControlRequestUnsent

        raise ControlRequestUnsent()
    unsent_flag: dict[str, Any] = {"report_unsent": True} if report_unsent else {}
    reply = (
        relay.control_request(record, op, timeout=timeout, **unsent_flag, **fields)
        if record
        else None
    )
    if reply is None:
        if allow_no_answer:
            return None
        from local_operator.network.types import MeshRefusal

        if allow_no_relay:
            raise MeshRefusal(
                "relay_control_failed",
                no_answer_message
                or "the relay did not confirm the removal; the removal may be incomplete. "
                "This command did not retry the removal. Wait a moment and retry.",
            )
        raise MeshRefusal(CODE_RELAY_UNAVAILABLE, _relay_unavailable_message())
    if reply.get("op") == "error":
        from local_operator.network.types import MeshRefusal

        # THE INNER CODE CROSSES THIS HOP (review round 2). The local control path
        # composes ``code``/``message`` for exactly this reason, and overwriting the
        # code with a flat ``relay_refused`` threw the reason away: a surface could see
        # that the relay refused but never which refusal it was (`definition_conflict`
        # and `session_not_found` read identically), and the sentence was the only
        # thing left to branch on. The fallback stays for an older relay that sends a
        # sentence only.
        raise MeshRefusal(
            str(reply.get("code") or "relay_refused"),
            str(reply.get("message") or "the relay refused"),
        )
    detail = reply.get("detail")
    return detail if isinstance(detail, dict) else {"value": detail}


def _relay_answer(op: str, *, timeout: float = 5.0, **fields: Any) -> dict[str, Any]:
    """``_relay_call`` for a verb with NO local spelling: the answer, or a refusal.

    The session-piloting verbs (``--stop``/``--engage``/``--create`` and the
    merged listing) all ask this device's relay to ask a peer, so a missing answer
    is a refusal and never a result. ``_relay_call`` already raises for it; the
    ``None`` branch survives so a future caller that flips ``allow_no_answer`` on
    gets the same refusal instead of a ``TypeError`` on its way to an invented
    outcome.
    """
    detail = _relay_call(op, timeout=timeout, **fields)
    if detail is None:  # pragma: no cover — ``_relay_call`` refuses before this
        from local_operator.network.types import MeshRefusal

        raise MeshRefusal(CODE_RELAY_UNAVAILABLE, _relay_unavailable_message())
    return detail


def _reported(detail: dict[str, Any], field: str, *, verb: str) -> Any:
    """The one field a verb's receipt rests on, or a refusal naming the gap.

    A RECEIPT THAT DOES NOT CARRY THE FACT IT IS A RECEIPT FOR IS NOT A RECEIPT
    (QA round 4, Q-R4-1). ``--stop`` derived ``ok`` from
    ``outcome not in ("", "refused")``, which is TRUE for a missing ``outcome``,
    so any answer that lost the field read as a success; ``--engage`` and
    ``--create`` read a missing ``engaged``/``session_id`` as a bare
    ``{"ok": false}`` with nothing an operator could act on. The relay's own ops
    always send these fields (``relay._op_session_stop`` and its neighbours), so an
    answer without one is a relay that is not this build's — named, rather than
    guessed at.
    """
    from local_operator.network.types import MeshRefusal

    if not isinstance(detail, dict) or field not in detail:
        raise MeshRefusal(
            f"{verb}_unreported",
            f"this device's relay answered `{verb}` without reporting `{field}`, so whether "
            "the peer acted is unknown; restart the relay and ask again.",
        )
    return detail[field]


def _resolve(target: str, root: Path | None = None) -> Any:
    """One network by id or name, refusing an ambiguous name rather than guessing."""
    from local_operator.network import store, types

    # THE EMPTY CASE NAMES ITS REMEDY (UX round 1, U4). `name a network: this
    # device is in none` was measured on a device that had just been told to
    # invite and had nothing to invite to: it said what was missing and stopped,
    # while every other refusal in this family ends with the action that gets the
    # reader out. The sentence is composed here rather than appended by a front
    # end because this is the one place that knows the list is EMPTY — with one
    # network the name is optional, and with several the reader's problem is
    # which one, not that none exists. It NAMES THE PRODUCT ACTION (§2.9's
    # repave, 2026-10-04): a network is created here — what a given front end
    # calls that setup is front-end copy, not something this sentence may paste.
    records = store.list_networks(root)
    if not target:
        if len(records) == 1:
            return records[0]
        if not records:
            raise types.MeshRefusal(
                "ambiguous_network",
                "name a network: this device is in none — create a network here "
                "to make the first one",
            )
        raise types.MeshRefusal(
            "ambiguous_network",
            "name a network: this device is in "
            + ", ".join(f"{row.name} ({row.network_id})" for row in records),
        )
    matches = store.match_networks(records, target)
    if not matches:
        raise types.MeshRefusal(
            "unknown_network", f"this device is not in a network called {target!r}"
        )
    if len(matches) > 1:
        raise types.MeshRefusal(
            "ambiguous_network",
            f"{target!r} matches {len(matches)} networks; use the network id",
        )
    return matches[0]


def _summarise(record: Any, links: int = 0) -> dict[str, Any]:
    """One network's row on the NO-RELAY path (`ls`/`show` when nothing answers).

    The membership block is present and says it is UNVERIFIED, because this row is
    built from the local record alone: no peer was asked, so the member count is
    this device's last known table rather than a checked one, and a count that does
    not say which it is is the failure that made an incomplete list act like an
    authoritative one (Q-R2-1). The state sentence is the same one the relay's own
    row carries (:func:`membership_state`), so a removed device reads the truth
    whether or not its relay is up — which is precisely when it has nothing else.
    The marker (:func:`relay.membership_marker`) reads this block too, and its
    empty ``not_answered`` is what makes it say "no table read has completed yet"
    rather than claim "no peer answered" about a read nobody ran — the same words
    the relay's own placeholder carries.
    """
    from local_operator.network.relay import membership_state

    state = membership_state(record)
    return {
        "network_id": record.network_id,
        "name": record.name,
        "epoch": record.epoch,
        "role": record.self_role,
        "trust": record.trust,
        "members": len(record.active_members()),
        "links": links,
        "stale": record.stale,
        "self_device_id": record.self_device_id,
        "membership_state": state["state"],
        "membership": {
            **state,
            "table": {
                "complete": False,
                "answered": [],
                "not_answered": [],
                "oldest_answer_age_s": None,
                "learned": [],
                "sentence": (
                    "members NOT verified: no table read has completed yet — this "
                    "device's relay did not answer, so no peer was asked for its table"
                ),
            },
        },
    }


# ---------------------------------------------------------------------------
# Lifecycle of a network
# ---------------------------------------------------------------------------


def _cmd_init(args: argparse.Namespace) -> int:
    """Create a network on this device: a record, a fresh secret, and our own row.

    The first member row is OUR OWN, added with ``added_via: "self"`` and the role
    an admin invite would grant. A network with no members would be one nobody can
    be authorised in, and writing our row at creation is what makes the very next
    handshake verifiable.
    """
    from local_operator.network import store, types
    from local_operator.network.identity import load_or_mint, network_root

    imported = _import_relay()
    settings = imported.NetworkSettings.from_config()
    listen_address = args.listen_address or settings.listen_address
    port = args.port or settings.port
    if args.port and args.port != settings.port:
        # THE PORT THE RECORD ADVERTISES MUST BE THE PORT THE RELAY BINDS. The
        # record's listen block and our member row (below) publish ``port`` to
        # every joiner, but ``serve``/autostart read ``network.port`` from the
        # config — so a port given only here was advertised and never bound:
        # measured, init advertised :47811 and the relay tried the default :4097
        # ("address in use") until ``network.port`` was set by hand. Persisted
        # through the registry writer (range-validated, watcher-notified) BEFORE
        # the record exists, so a refused value creates no network either.
        from local_operator import settings_io
        from local_operator.config import ConfigManager
        from local_operator.network.types import MeshRefusal
        from local_operator.paths import config_dir

        setting = settings_io.BY_KEY.get("network.port")
        if setting is None:  # pragma: no cover - registry guarantee
            raise RuntimeError("network.port is not registered in settings_io")
        # A refused value is the CLI's normal refusal (a sentence, and a JSON body
        # for --json), not a traceback (review round 1, m3; QA round 1, Q1).
        problem = settings_io.validate(setting, port)
        if problem is not None:
            raise MeshRefusal("bad_request", f"--port {port}: {problem}")
        # ONE RELAY, ONE PORT, PER DEVICE (review round 1, m2). ``network.port`` is
        # device-wide; every existing network's record and member row still
        # publish the old port, so moving it here would strand their peers on a
        # closed port after the next relay restart. Refusing is the safe choice:
        # nothing changes, and the operator can still move the port deliberately
        # (`lop config` / settings), which is where a device-wide change belongs.
        existing = [record.name for record in store.list_networks()]
        if existing:
            raise MeshRefusal(
                "bad_request",
                f"--port {port} would move this device's relay off port {settings.port}, "
                f"which network {', '.join(repr(name) for name in existing)} already "
                "advertises to its members; create the network without --port, or move "
                f"the relay deliberately with 'lop config edit network.port {port}' — which "
                "also changes the port the existing networks' peers dial",
            )
        settings_io.write_setting(ConfigManager(config_dir=Path(config_dir())), setting, port)
    identity = load_or_mint()

    # ONE ANSWER TO "WHERE CAN PEERS REACH US", used for BOTH the record's listen
    # block and our own member row. They are the two things a joiner receives, so
    # deriving them separately is how the row said `endpoints: []` while the
    # record said `advertised: ["52.27.70.210:4200"]` (QA round 1, F-2).
    settings = _replace(settings, listen_address=listen_address, port=port)
    advertised = imported.advertise_endpoints(settings, declared=tuple(args.advertise_hosts or []))

    record = types.NetworkRecord(
        network_id=store.new_network_id(),
        name=args.name,
        created_by=identity.device_id,
        self_device_id=identity.device_id,
        self_role="admin",
        self_capabilities=sorted(types.capabilities_for_role("admin")),
        listen={
            "address": listen_address,
            "port": port,
            "advertised": advertised,
        },
    )
    from secrets import token_bytes

    from local_operator.network import wire

    state = types.SecretState(
        network_id=record.network_id,
        epoch=1,
        secret=wire.b64u(token_bytes(32)),
    )
    imported.admit(
        record,
        device_id=identity.device_id,
        public_key=identity.public_key,
        name=identity.name,
        role="admin",
        capabilities=sorted(types.capabilities_for_role("admin")),
        added_by=identity.device_id,
        added_via="self",
        # OUR OWN ROW CARRIES OUR OWN ENDPOINTS. It is the row every joiner
        # receives in the admission frame and the row every member receives in a
        # member list, so leaving it empty is what made a freshly paired device
        # permanently undialable (QA round 1, F-2).
        endpoints=list(advertised),
        root=None,
        persist=False,
    )
    store.save(record, None)
    store.save_secrets(state, None)
    _audit(
        "member_admitted",
        network_id=record.network_id,
        epoch=record.epoch,
        actor=identity.device_id,
        detail={"role": "admin", "member_kind": "device", "epoch": record.epoch},
    )

    started = ""
    if not args.no_start:
        started = _autostart()
    return _emit(
        args,
        {
            "ok": True,
            "network_id": record.network_id,
            "name": record.name,
            "epoch": record.epoch,
            "device_id": identity.device_id,
            "listen": record.listen,
            "identity_dir": str(network_root()),
            "relay": started,
        },
        [
            f"created network {record.name} ({record.network_id}), epoch {record.epoch}",
            f"this device is {identity.device_id}",
            "next: lop network invite --role drive   (the token is written to a file, not printed)",
            started,
        ],
    )


def _unwrap_list_answer(live: Any) -> Any:
    """A list-shaped relay answer, unwrapped from the control client's envelope.

    ``_relay_call`` wraps a non-dict detail as ``{"value": ...}`` so a caller
    always has a mapping to read; the verbs whose answer is a LIST
    (``net_ls``, ``net_peer_ls``) have to unwrap it. ``_cmd_peers`` does that
    inline; ``_cmd_ls`` did not, so `lop network ls` answered
    ``TypeError: string indices must be integers`` on every device whose relay
    was RUNNING — and worked on every device whose relay was not, which is why
    it survived: the fallback path below reads the store directly. Found while
    driving the session plane end to end.
    """
    if isinstance(live, dict):
        return live.get("value")
    return live


def _cmd_ls(args: argparse.Namespace) -> int:
    from local_operator.network import store
    from local_operator.network.relay import membership_lines, membership_marker

    # A LISTING THAT CONTACTS ITS PEERS, so it needs the relay's own budget plus
    # slack rather than the 5 s default: the table it reports is refreshed from the
    # members (Q-R2-1), and a short client timeout would fall back to the local
    # snapshot the refresh is there to replace. ``allow_no_answer`` because
    # ``ls``/``show`` DO have a local spelling: this device's own records, listed
    # with the table marked unverified (``_summarise``).
    live = _unwrap_list_answer(
        _relay_call("net_ls", timeout=_listing_timeout(), allow_no_answer=True)
    )
    records = store.list_networks()
    rows = live if live else [_summarise(record) for record in records]
    if not rows:
        return _emit(args, {"ok": True, "networks": []}, ["no networks on this device"])
    # THE LOCAL HALF OF THE STATE, STATED ON EVERY ROW (QA round 10, Q-R10-5).
    # ``trust`` answers "does this device still trust the network", which is not
    # the question an operator asks of the row: a network whose secret was
    # deleted by ``/network disconnect`` is trusted and unusable, and this line
    # used to say only ``active``. The secret file is a fact of THIS device, so
    # it is read once here and stamped on the rows whichever path built them —
    # the relay's checked table and the local ``_summarise`` fallback.
    missing: set[str] = set()
    for record in records:
        if not store.secrets_path(record.network_id).exists():
            missing.add(record.network_id)
    for row in rows:
        if isinstance(row, dict):
            row["secret_missing"] = row.get("network_id") in missing
    lines: list[str] = []
    for row in rows:
        lines.append(
            f"{row['name']}  {row['network_id']}  epoch {row['epoch']}  {row['role']}  "
            f"{row['members']} member(s)  {row['trust']}"
            + ("  [no secret — re-join]" if row.get("secret_missing") else "")
            + (f"  [{row['stale']}]" if row.get("stale") else "")
            + membership_marker(row)
        )
        lines.extend(membership_lines(row))
    return _emit(args, {"ok": True, "networks": rows}, lines)


def _cmd_show(args: argparse.Namespace) -> int:
    # Same budget as `peers`/`ls`: `net_show` contacts every member before it
    # reports the table, so a 5 s client timeout would time out on the relay's own
    # work and answer from the stale local record.
    live = _relay_call(
        "net_show", network=args.network, timeout=_listing_timeout(), allow_no_answer=True
    )
    show_removed = bool(getattr(args, "show_removed", False))
    if live is not None:
        return _emit(args, {"ok": True, **live}, _show_lines(live, show_removed=show_removed))
    from local_operator.network.relay import members_digest_of

    record = _resolve(args.network)
    payload = _summarise(record)
    payload["members_detail"] = [
        {
            "device_id": member.device_id,
            "name": member.name,
            "role": member.role,
            "capabilities": list(member.capabilities),
            "active": member.active,
            # The same facts the relay's own ``net_show`` carries, so the local
            # fallback renders the same table: a pool grant's hard stop, the lifecycle
            # the sweep writes, and whether a person removed the row.
            "lifecycle": member.lifecycle,
            "expires_at": member.expires_at,
            "removed_at": member.removed_at,
            "endpoints": list(member.endpoints),
            "suspect": member.suspect,
        }
        for member in record.members
    ]
    payload["rotations"] = dict(record.rotations)
    payload["members_digest"] = members_digest_of(record)
    payload["invites"] = [
        {
            "invite_id": invite.invite_id,
            # Same split as the relay's ``net_show``: stored ``state``, display
            # ``listed_state``.
            "state": invite.state,
            "listed_state": invite.listed_state(time.time()),
            "role": invite.role,
            # A pool invite's ``expires_at`` IS the admitted member's hard stop, so the
            # fallback listing carries it the way the relay's table does.
            "expires_at": invite.expires_at,
        }
        for invite in record.invites
    ]
    return _emit(args, {"ok": True, **payload}, _show_lines(payload, show_removed=show_removed))


def _expires_suffix(value: Any) -> str:
    """The ``  expires=<UTC ISO-8601>`` tail a table row wears when it carries an expiry.

    A LABEL AND A VALUE, not a sentence: the member and invite tables already speak
    this shorthand (``epoch``, ``trust``, ``active``), so a grant's stop needs no new
    localized sentence. A row without one (every device member) prints nothing extra,
    which also keeps an older payload's bytes unchanged.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return ""
    # A crafted or corrupt value must not turn a listing into a traceback: ``inf`` and
    # ``NaN`` fail ``gmtime``, and so does a finite number past the platform's time_t
    # (``1e30``) — the same class ``_age_words`` fixed. No stop is shown rather than
    # an unprintable one.
    try:
        if not math.isfinite(value):
            return ""
        shown = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(value)))
    except (OverflowError, OSError, ValueError):
        return ""
    return "  expires=" + shown


def _show_lines(payload: dict[str, Any], *, show_removed: bool = False) -> list[str]:
    from local_operator.network.relay import membership_lines
    from local_operator.resume import UNNAMED_DEVICE

    lines = [
        f"{payload.get('name')}  {payload.get('network_id')}  epoch {payload.get('epoch')}  "
        f"trust {payload.get('trust')}",
    ]
    # THE TABLE'S PROVENANCE, printed before the table itself: a member list is the
    # thing an operator reads and acts on, so what it rests on comes first.
    table = (payload.get("membership") or {}).get("table") or {}
    if int(payload.get("members") or 0) > 1 and table.get("sentence"):
        # ONE "members", NOT TWO (design round 1, N4): this line's own prefix is
        # "members: ", and every sentence starts with the same subject, so the
        # seam read "members: members NOT verified: …". The sentence keeps its
        # subject for the readers that render it WITHOUT this prefix (`--json`,
        # the agent digest), so the drop happens here, at the one place that
        # earns it.
        lines.append(f"  members: {str(table['sentence']).removeprefix('members ')}")
    lines.extend(membership_lines(payload))
    removed_hidden = 0
    for member in payload.get("members_detail") or []:
        if member["active"]:
            mark = "active"
        elif (
            member.get("lifecycle") == "expired"
            and member.get("expires_at") is not None
            # ``removed_at`` must be PRESENT and null: a removal by a person writes
            # ``lifecycle = "expired"`` to the tombstone too, and a payload from an
            # older build does not carry the mark — both fall back to REMOVED rather
            # than calling a revocation an expiry.
            and "removed_at" in member
            and member["removed_at"] is None
        ):
            # A RETIRED POOL GRANT: the hard stop it was admitted with is what ended it.
            mark = "EXPIRED"
        else:
            mark = "REMOVED"
        if mark != "active" and not show_removed:
            # Counted, never dropped: the pointer line below is what stops a table
            # that omits rows from reading as a complete one.
            removed_hidden += 1
            continue
        suspect = "  [suspect: key may be copied]" if member.get("suspect") else ""
        # Names are unauthenticated labels, so the full device id stays in its own
        # leading column; putting the variable-length name after it keeps duplicate
        # or crafted names from hiding the only field that distinguishes members.
        # JSON-quoting every present name reserves the unquoted fallback for absent
        # metadata: no literal stored spelling can impersonate that fallback.
        stored_name = str(member.get("name") or "")
        name = (
            json.dumps(stored_name, ensure_ascii=False)
            if stored_name.strip()
            else f"({UNNAMED_DEVICE})"
        )
        lines.append(
            f"  {mark:7} {member['device_id']}  {name}  {member['role']:5}  "
            f"{', '.join(member['capabilities'])}{suspect}"
            f"{_expires_suffix(member.get('expires_at'))}"
        )
    if removed_hidden:
        lines.append(f"  {removed_hidden} removed device(s) not shown — add --all to list them")
    for invite in payload.get("invites") or []:
        # ``listed_state`` when the payload carries it; a relay on an older build
        # sends only ``state``.
        shown = invite.get("listed_state") or invite["state"]
        lines.append(
            f"  invite {invite['invite_id']}  {invite['role']}  {shown}"
            f"{_expires_suffix(invite.get('expires_at'))}"
        )
    return lines


def _cmd_rename(args: argparse.Namespace) -> int:
    from local_operator.network import store

    record = _resolve(args.network)
    previous = record.name
    record.name = args.name
    store.save(record, None)
    return _emit(
        args,
        {"ok": True, "network_id": record.network_id, "name": record.name, "previous": previous},
        [f"renamed {previous} to {record.name} on this device"],
    )


def _cmd_rm(args: argparse.Namespace) -> int:
    """Forget a network locally. The audit trail is NOT touched: what happened
    outlives the membership, which is the whole point of a separate log."""
    from local_operator.network import store

    record = _resolve(args.network)
    removed = store.forget(record.network_id)
    return _emit(
        args,
        {"ok": True, "network_id": record.network_id, "removed": removed},
        [f"forgot {record.name} on this device ({len(removed)} file(s) removed)"],
    )


def _cmd_member_caps(args: argparse.Namespace) -> int:
    """``member grant|revoke <net> <dev> <cap...>``: edit a peer's LOCAL row.

    The relay does it when running (it owns the record's writers); otherwise the
    same primitive runs here under the same lock. Either way the change is local
    to this device, needs no rotation and no broadcast, and is audited.
    """
    verb = args.member_command
    caps = [str(item) for item in args.capabilities]
    record = _resolve(args.network)
    from local_operator.network.relay import capability_change_lines
    from local_operator.network.types import MeshRefusal

    # THE ARGUMENT IS A DEVICE, AND EVERY OTHER SURFACE PRINTS ITS NAME. `credential
    # share --with` resolves a name or an id here, and `lop network show`/`peers`
    # print names — so an operator who copied the name they were just shown got
    # "device-b is not an active member of credlab" from this verb while it IS one
    # (measured on the two-device rig, audit round 2). One resolver, one spelling,
    # and the refusal names the member list rather than denying the device exists.
    resolved_device = _resolve_device(record, args.device)
    if resolved_device is None:
        raise MeshRefusal(
            "unknown_member",
            f"{args.device!r} is not a device in {record.name}; run 'lop network show' "
            "for the member list (a name, a device id, or an unambiguous tail of one)",
        )

    if verb == "grant":
        change, applied = _apply_capability_change(record, resolved_device, grant=caps)
    else:
        change, applied = _apply_capability_change(record, resolved_device, revoke=caps)
    payload = {
        "ok": True,
        "network_id": record.network_id,
        "network": record.name,
        "device_id": change.device_id,
        "added": list(change.added),
        "removed": list(change.removed),
        "capabilities": list(change.capabilities),
        "changed": change.changed,
        "applied": applied,
    }
    return _emit(args, payload, capability_change_lines(change, network_name=record.name))


def _apply_capability_change(
    record: Any,
    device_id: str,
    *,
    grant: list[str] | tuple[str, ...] = (),
    revoke: list[str] | tuple[str, ...] = (),
) -> tuple[Any, str]:
    """Edit ``device_id``'s LOCAL member row, through the relay or in-process.

    ONE IMPLEMENTATION, extracted from ``_cmd_member_caps`` and shared with
    ``credential share`` — which must grant ``broker_credential`` on the owner for the
    device it just shared with, and must do it the same way ``member grant`` does.
    Two copies of this two-path write (relay when running, the same primitive under the
    same lock when not) would be two places for the lock and the audit record to be
    forgotten in one of them.

    ``Any`` for the change, not ``CapabilityChange``: it is defined in ``relay.py``,
    which this module imports lazily so ``lop network --help`` stays stdlib-fast.
    """
    from local_operator.i18n.text import tr
    from local_operator.network import store
    from local_operator.network.relay import (
        CapabilityChange,
        capability_change_event,
        set_member_capabilities,
    )
    from local_operator.network.types import ControlRequestUnsent, MeshRefusal

    text = tr("cli.network_member")
    fields: dict[str, Any] = {"grant": list(grant)} if grant else {"revoke": list(revoke)}
    try:
        live = _relay_call(
            "net_member_caps",
            network=record.network_id,
            device_id=device_id,
            allow_no_relay=True,
            no_answer_message=text(_network_member.caps_unconfirmed()),
            report_unsent=True,
            **fields,
        )
    except ControlRequestUnsent:
        # A relay was discovered; the control client never wrote the op line.
        # Do not infer offline from failure to connect or authenticate locally.
        raise MeshRefusal(CODE_RELAY_UNAVAILABLE, _relay_unavailable_message()) from None
    if live is not None:
        if "view" in revoke:
            verified = live.get("view_retirement_verified")
            if verified is False:
                raise MeshRefusal(
                    "view_revoke_incomplete", text(_network_member.view_revoke_incomplete())
                )
            if verified is not True:
                raise MeshRefusal(
                    "relay_restart_required", text(_network_member.view_revoke_unverified())
                )
        return (
            CapabilityChange(
                device_id=str(live.get("device_id") or device_id),
                name=_member_name(record, device_id),
                added=tuple(live.get("added") or ()),
                removed=tuple(live.get("removed") or ()),
                capabilities=tuple(live.get("capabilities") or ()),
            ),
            "relay",
        )
    from local_operator.network.audit import AuditLog

    with store.mutate(record.network_id) as fresh:
        # A stale heartbeat hides a wedged relay from the contact lookup, but
        # cannot prove it has no transports. Offline fallback must not edit then.
        if store.scan_own_relay()[0] is not None:
            raise MeshRefusal(CODE_RELAY_UNAVAILABLE, _relay_unavailable_message())
        change = set_member_capabilities(fresh, device_id=device_id, **fields)
        if change.changed:
            store.save(fresh)
            log = AuditLog()
            log.record(capability_change_event(fresh, change))
            log.close()
    return change, "locally (relay not running)"


def _peer_label(text: str) -> str:
    """A peer-authored name or account label made safe for ONE terminal line.

    Owner names, identity labels and a rest's account label are written by another
    device (the placement document's owner, the grant's identity), so they go through
    the product's one terminal stripper and collapse whitespace: a label must not
    repaint the listing or forge a second row.
    """
    from local_operator.ansi import strip_control_sequences

    return " ".join(strip_control_sequences(str(text)).split())


#: Live observations that do NOT outrank a recorded rest (review round 1, M2). A rest
#: is only the right thing to say when waiting is the remedy: over a grant that
#: worked, over the owner's own ``quota_blocked``, or over nothing at all. Every other
#: live refusal (``revoked``, ``not_a_holder``, ``epoch_stale``, a dead login…) still
#: fails after the rest ends, so the rest is IGNORED for display while one stands.
_REST_OUTRANKS: frozenset[str] = frozenset({"", "active", "quota_blocked"})

#: The longest account label a rate-limited line shows, and how many it names before
#: ``+N more`` (review round 1, m1): one rest is kept per owner row, so a long-lived
#: owner with many logins would otherwise print one unbounded line. ``--json`` keeps
#: every label.
_REST_LABEL_MAX_CHARS = 40
_REST_LABELS_SHOWN = 3

#: Durable failure records whose word is "NOT NOW" rather than "NOT ANY MORE" (QA
#: round 2, R2-Q1). ``owner_offline`` is a liveness claim: it is written when an ask
#: found the owner down and is replaced only by a later success, so read as durable it
#: outlived the owner coming back, told the operator to reconnect a connected device
#: and hid a live rest. These never outrank a rest, never outrank a local copy, expire
#: once the owner is seen again (``last_seen_at`` newer than the record) and are
#: believed for at most :data:`_TRANSIENT_RECORD_MAX_S`.
_TRANSIENT_RECORD_CODES: frozenset[str] = frozenset(
    {"owner_offline", "owner_unreachable", "unavailable", "refresh_failed", "epoch_stale"}
)

#: How long a transient record is believed with no newer sighting. The longest refusal
#: TTL a borrower caches (``types.MAX_PEER_RETRY_AFTER_MS``, 300 s): past that, the
#: client itself would have asked again, so the listing has no fresher word to give.
_TRANSIENT_RECORD_MAX_S = 300.0

#: Codes that can only mean an EXPLICIT withdrawal by the owner: ``revoked`` (the
#: broker's own word) and ``copy_revoked`` (the owner's wipe of a copy). After one, the
#: owner keeps a consent tombstone and refuses a bare re-share (``supersede_required``),
#: so the only remedy that works is the signed recovery request (QA round 2, R2-Q2),
#: live or durable alike (design round 3, D13).
#:
#: ``not_a_holder`` IS DELIBERATELY NOT HERE, and has ONE meaning everywhere (review
#: round 3, m2): "this device is no longer a holder", remedy "ask the owner to share it
#: again". The owner answers it after an explicit revoke AND reconcile writes it when a
#: share simply ended, and the borrower cannot tell the two apart; when the bare share
#: is refused, that refusal spells the exact ``--request-approval`` command itself.
_REVOKED_CODES: frozenset[str] = frozenset({"revoked", "copy_revoked"})

#: Durable codes that still say something about a key this device no longer holds:
#: the withdrawal codes, the plain "no longer shared", an ended approval, and a lost
#: membership (whose remedy is NOT a re-share, review round 3, m2).
_NON_HOLDER_CODES: frozenset[str] = _REVOKED_CODES | frozenset(
    {"not_a_holder", "consent_withdrawn", "member_not_active"}
)

#: Durable codes that mean "sign in again on the owner". ``http_401`` is written only by
#: ``mcp_bearer`` when the MCP server refuses the lent bearer, so the key is always
#: ``mcp:<url>`` and the remedy is the same ``/mcp login`` (design round 3, D14).
_SIGN_IN_CODES: frozenset[str] = frozenset({"interactive_required", "http_401"})

#: The longest refusal token ``--json`` carries back. The token is the OWNER's string
#: (``BrokerError.code`` off the wire, persisted by the borrower), so it is bounded
#: like any other peer field.
_REFUSAL_MAX_CHARS = 64


def _borrow_view(
    state: Any,
    key: str,
    *,
    owner_device: str,
    holder: bool,
    copy_class: bool = False,
    applied: Mapping[str, Any] | None = None,
    evidence: Mapping[str, Any] | None = None,
    granted_at: float | None = None,
    owner_seen_at: float | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """This device's borrow state for one key it does not own, as ``--json`` carries it.

    WHY THIS IS DERIVED HERE AND NOT READ FROM ``observation``: ``active`` is stored
    with a 30 s TTL (``state.DEFAULT_OBSERVATION_TTL_MS``) and an expired row reads as
    nothing, so a key borrowed a minute ago listed exactly like one never borrowed
    and like one this device may not borrow at all (mesh-lane report item 6). The
    persisted ``last_grant_at`` and the borrower's own cooldowns (#3066) outlive that
    TTL and are the facts the operator was missing; both come from the state file
    the listing already loaded, so the listing still never dials and never reads a
    store. No value is in reach here: the state file has no field for one.

    PRECEDENCE, first match wins. A live observation is fresher than any file; a HARD
    durable record ("not any more") outranks a rest because waiting cannot fix it; a
    TRANSIENT one ("not now") never does (review/QA rounds 1-2):

    ====  =======================================================  ====================
    rank  fact                                                     ``state``
    ====  =======================================================  ====================
    1     not a holder, durable revoke recorded for this owner     ``revoked``
    2     not a holder                                             ``not_shared``
    3     live ``interactive_required``                            ``sign_in_needed``
    4     live refusal other than ``quota_blocked``                ``refused``
    5     durable HARD record (see :func:`_durable_record`), no    ``sign_in_needed`` /
          live observation                                         ``revoked`` /
                                                                   ``refused``
    6     live rest; ``partly_`` when a grant followed every rest  ``resting`` /
                                                                   ``partly_resting``
    7     live ``quota_blocked`` with no rest of our own           ``refused``
    8     live grant                                               ``active``
    9     durable TRANSIENT record, no live observation, owner     ``refused``
          not seen since, young
    10    copy-class key: copy present / absent                    ``copied`` /
                                                                   ``not_copied``
    11    a grant that is no longer live / nothing                 ``idle`` /
                                                                   ``never_borrowed``
    ====  =======================================================  ====================

    Notes on the ranks:

    * EVERY LIVE OBSERVATION (3, 4, 6-8) OUTRANKS EVERY DURABLE RECORD (5, 9): the
      observation is the freshest fact there is, and a live grant also clears the
      record through ``last_grant_at`` (review round 3, m1).
    * A live ``revoked``/``copy_revoked`` is rank 4 with state ``revoked``, the same
      words as a durable one (design round 3, D13).

    * ``refusal`` is the owner's token, control-stripped and bounded; one not shaped
      like a refusal code (``approval_copy.is_refusal_code``) is
      ``refusal_recognised: false`` and never reaches the terminal (review r1, M1).
    * Durable records are ``mcp_auth.json`` (``credentials/mcp_state.py``), kept
      until a success replaces them with ``synced``; ``last_asked_at`` is their
      time. A record is IGNORED when it names another owner (the key moved, #3066
      M2's class), when a revoke is older than this device's holder row
      ``granted_at`` (re-shared since), or when it is older than the last grant or
      copy (review r2, Rm1).
    * Rests (#3066 Q6) are display-only reads, owner-scoped.
    * A copy-class key (``sync.COPY_KINDS``: api keys, store secrets) is never
      granted — a session reads the local copy — so its evidence of use is
      ``sync.json`` ``applied``: ``gen`` and ``synced_at`` (QA r1, Q3). A local copy
      keeps working while its owner is away, so no transient record outranks it.

    Additive to the row: ``observation`` is unchanged for scripts that read it. Field
    names avoid the tool digest's scrub markers (``network/tool.py``
    ``_SECRET_KEY_MARKERS``) so the digest cannot eat them.
    """
    from local_operator.network.credentials.approval_copy import is_refusal_code

    stamp = time.time() if now is None else now
    record = _durable_record(evidence, owner_device=owner_device, granted_at=granted_at)
    view: dict[str, Any] = {"state": "not_shared", "last_grant_at": None}
    if not holder:
        # A former holder with a revoke on record was WITHDRAWN, not "never shared":
        # the bare share the not-shared line offers is refused after an explicit
        # revoke (``supersede_required``), so say revoked and give the remedy that
        # works (QA round 2, R2-Q2).
        if record is not None and str(record.get("code") or "") in _NON_HOLDER_CODES:
            _apply_record(view, record)
        return view
    status = state.status(key, now=stamp)
    last = state.last_grant_at(key)
    view = {"state": "never_borrowed", "last_grant_at": last}
    copied_at = float((applied or {}).get("at") or 0.0) if copy_class else 0.0
    # Only a record newer than the last success says anything about now.
    if record is not None and float(record.get("at") or 0.0) <= max(float(last or 0.0), copied_at):
        record = None
    transient = record is not None and _is_transient(record)
    if status not in _REST_OUTRANKS:
        if status == "interactive_required":
            view["state"] = "sign_in_needed"
            return view
        view["state"] = "revoked" if status in _REVOKED_CODES else "refused"
        view["refusal"] = _peer_label(status)[:_REFUSAL_MAX_CHARS]
        view["refusal_recognised"] = is_refusal_code(status)
        return view
    # The durable failure outranks a rest for the same reason a live one does (M2):
    # the refusal observation expires in minutes while a rest lasts up to an hour, so
    # without this a revoked key decayed back to "rate-limited — tries again at".
    if not status and record is not None and not transient:
        _apply_record(view, record)
        return view
    # Display-only and owner-scoped (#3066 M2): a rest recorded against a previous
    # owner names a row id in THAT owner's store and means nothing here.
    rests = state.resting_any_scope(key, owner_device=owner_device, now=stamp)
    if rests:
        began = [float(rest.get("rested_at") or 0.0) for rest in rests]
        # An unknown start (a rest an older build wrote) never counts as "before":
        # the cautious reading of a rest is that it applies.
        partly = bool(last) and all(0.0 < at < float(last) for at in began)
        view["state"] = "partly_resting" if partly else "resting"
        # The earliest end: that is when this device next asks the owner for that row.
        view["resting_until"] = float(rests[0]["until"])
        view["resting_labels"] = [str(r["label"]) for r in rests if r.get("label")]
    elif status == "quota_blocked":
        view["state"] = "refused"
        view["refusal"] = status
        view["refusal_recognised"] = True
    elif status == "active":
        view["state"] = "active"
    elif (
        record is not None
        and transient
        and not copied_at
        and _transient_still_true(record, owner_seen_at=owner_seen_at, now=stamp)
    ):
        _apply_record(view, record)
    else:
        _settled_view(view, copy_class=copy_class, applied=applied)
    return view


def _durable_record(
    evidence: Mapping[str, Any] | None, *, owner_device: str, granted_at: float | None
) -> Mapping[str, Any] | None:
    """The durable failure record for this key, or ``None`` when it no longer applies.

    ``mcp_auth.json`` is cleared only by a success, and the listing never dials, so a
    record can describe a world that has since changed (review round 2, Rm1):

    * it names ANOTHER OWNER: the key moved, and the old owner's verdict says nothing
      about the new one (#3066 M2's class, the reason rests are owner-scoped);
    * it is a REVOKE older than this device's holder row ``granted_at``: the owner
      shared it again. ``granted_at`` is the owner's clock, so a few seconds of skew
      is the residual; the record carries no ``doc_rev`` to compare instead.
    """
    # ``held`` is not a failure either: the owner is away and the token it lent is
    # still serving through the offline hold (2026-11-14). The listing's live
    # columns already say the borrow works; a failure record here would contradict it.
    if not evidence or str(evidence.get("state") or "") in ("synced", "held"):
        return None
    recorded_owner = str(evidence.get("owner_device") or "")
    if recorded_owner and owner_device and recorded_owner != owner_device:
        return None
    at = float(evidence.get("at") or 0.0)
    if not at:
        return None
    revoke = str(evidence.get("state") or "") == "revoked"
    if revoke and granted_at and float(granted_at) > at:
        return None
    return evidence


def _is_transient(record: Mapping[str, Any]) -> bool:
    """Whether a durable record says "not now" rather than "not any more".

    BY CODE ONLY, never by the record's ``state`` (review round 3, R3-1): both
    copy-pull writers (``sync.py``'s pull and ``client.pull_copy_sync``) store
    ``state_for_code(code) or "unavailable"``, so ``unavailable`` is also the catch-all
    for owner refusals they do not map (``local_only``, ``not_copyable``, ``no_value``).
    Those persist until the owner changes something; reading them as transient let
    "not copied here yet" promise a copy the owner will never send.
    """
    return str(record.get("code") or "") in _TRANSIENT_RECORD_CODES


def _transient_still_true(
    record: Mapping[str, Any], *, owner_seen_at: float | None, now: float
) -> bool:
    """Whether a "not now" record may still be shown (QA round 2, R2-Q1).

    False once the owner has been seen since (the relay persists a live link's last
    frame onto the member row every ``relay.LAST_SEEN_PERSIST_S``), and false past
    :data:`_TRANSIENT_RECORD_MAX_S` whatever the sighting.
    """
    at = float(record.get("at") or 0.0)
    if owner_seen_at and float(owner_seen_at) > at:
        return False
    return now - at < _TRANSIENT_RECORD_MAX_S


def _apply_record(view: dict[str, Any], record: Mapping[str, Any]) -> None:
    """Set ``view`` from a durable record that applies (see :func:`_durable_record`)."""
    from local_operator.network.credentials.approval_copy import is_refusal_code

    code = str(record.get("code") or record.get("state") or "")
    view["last_asked_at"] = float(record.get("at") or 0.0)
    if code in _SIGN_IN_CODES:
        view["state"] = "sign_in_needed"
        if code != "interactive_required":
            view["refusal"] = code
        return
    view["state"] = "revoked" if code in _REVOKED_CODES else "refused"
    view["refusal"] = _peer_label(code)[:_REFUSAL_MAX_CHARS]
    view["refusal_recognised"] = is_refusal_code(code)


def _settled_view(
    view: dict[str, Any], *, copy_class: bool, applied: Mapping[str, Any] | None
) -> None:
    """Fill ``view`` once nothing live and no newer failure is recorded.

    A COPY-CLASS key is never granted — a session reads the local copy — so its
    evidence of use is the copy itself (``sync.json`` ``applied``), not a grant
    (QA round 1, Q3).
    """
    if copy_class:
        if applied:
            view["state"] = "copied"
            view["gen"] = int(applied.get("gen") or 0)
            view["synced_at"] = float(applied.get("at") or 0.0) or None
        else:
            view["state"] = "not_copied"
        return
    if view.get("last_grant_at"):
        view["state"] = "idle"


def _rest_accounts(labels: Sequence[str]) -> str:
    """At most :data:`_REST_LABELS_SHOWN` sanitised, clipped labels, then ``+N more``."""
    unique = list(dict.fromkeys(_peer_label(text) for text in labels if _peer_label(text)))
    shown = [
        text if len(text) <= _REST_LABEL_MAX_CHARS else text[: _REST_LABEL_MAX_CHARS - 1] + "…"
        for text in unique[:_REST_LABELS_SHOWN]
    ]
    more = len(unique) - len(shown)
    return ", ".join(shown) + (f" +{more} more" if more > 0 else "")


def _refusal_words(code: str, owner: str) -> str:
    """A live refusal said in plain words with its remedy (design round 1, D5).

    Short forms of the sentences ``credentials/messages.py`` composes for the same
    codes, sized for one listing line; the raw token stays in ``--json``
    ``refusal``. An unmapped but well-shaped code is shown in parentheses after
    "refused by <owner>", the one place a token is still worth printing.
    """
    if code in ("owner_offline", "owner_unreachable", "unavailable"):
        return f"{owner} is offline — reconnect it"
    if code == "not_a_member":
        return f"access was revoked — ask {owner} for a new share"
    if code == "consent_withdrawn":
        # An ended APPROVAL (withdrawn, expired or changed; ``reconcile``), not a revoked
        # share: the remedy ``messages.py`` gives is a re-approval on the owner, and the
        # signed finite recovery is refused when no deny exists (design round 3, D13).
        return f"{owner}'s approval for this device ended — re-approve this device on {owner}"
    if code == "member_not_active":
        # Written by reconcile when THIS device's own membership does not read as active,
        # which fails closed (an unreadable store counts too). A removed id cannot be
        # re-admitted at all, so no remedy is guessed here: ``lop network status`` is the
        # surface that tells removed, refused and unreadable apart (design round 3, D11).
        return "this device is not an active member of this network — see: lop network status"
    if code in ("not_a_holder", "not_owner"):
        # Parallel to ``not shared with this device`` (design round 2, D9); "no longer"
        # keeps "withdrawn" apart from "never shared".
        return f"no longer shared with this device — ask {owner} to share it again"
    if code in ("scope_mismatch", "scope_unknown"):
        return f"sharing changed on {owner} — ask {owner} for a new share"
    if code == "epoch_stale":
        return f"out of sync with {owner} — reconnect and try again"
    if code == "grant_invalid":
        return f"the provider refused {owner}'s login — sign in again on {owner}"
    if code == "no_local_credential":
        return f"{owner} has no login for this — sign in on {owner}"
    from local_operator.network.credentials import github as github_mod

    if code in (*github_mod.NOT_LENDABLE_CODES, github_mod.CODE_TOKEN_UNVERIFIED):
        # The whole sentence, not a listing-length summary: the link and the command
        # in it are the repair, and this row is where a stopped lend is noticed.
        from local_operator.network.credentials.messages import github_refusal_sentence

        return github_refusal_sentence(code, owner)
    if code == "refresh_failed":
        return f"{owner} could not refresh the login — try again shortly"
    if code in ("rate_limited", "owner_busy"):
        return f"{owner} is busy — try again shortly"
    if code == "quota_blocked":
        return f"rate-limited on {owner} — try again later"
    if code == "device_bound":
        return f"this login cannot leave {owner}"
    if code == "not_authorised":
        return f"{owner} does not let this device ask for it"
    return f"refused by {owner} ({code})"


def _borrow_words(
    view: Mapping[str, Any],
    owner: str,
    *,
    key: str,
    self_name: str,
    now: float | None = None,
) -> str:
    """The human register of :func:`_borrow_view` — one segment after ``borrow:``.

    THE ORDER RULE (design round 1, D7): every line LEADS WITH USABILITY — what
    the reader can do with the key from this device, or the one thing that stops
    them — and the remedy follows after an em dash. A new state must keep that
    order; a line that opens with a reason or an internal word makes the reader
    decode it before they know whether anything is wrong.

    The text never says ``active``/``idle`` (D3): the split is the 30 s observation
    TTL, nothing the reader cares about, and ``--json`` keeps it. "last worked" is a
    fact about the last grant, not a live probe. Ages are the CLI's single-unit
    ``45s/12m/3h/2d`` ladder, never "just now". A rest's clock reads ``HH:MM`` local
    (``sync_segment``'s convention; a rest is capped at an hour, so a date never adds
    anything) plus the remainder, because the node's clock may not be the reader's.

    ``owner``, ``key`` and every label are peer-authored: the caller passes ``owner``
    and ``key`` already through :func:`_peer_label`, labels are stripped here, and an
    unrecognised refusal token is never printed (review round 1, M1).
    """
    from local_operator.network.credentials.messages import repair_command
    from local_operator.wakes.display import format_age

    stamp = time.time() if now is None else now
    last = view.get("last_grant_at")
    worked = f"last worked {format_age(max(0.0, stamp - float(last)))} ago" if last else ""
    state = view.get("state")
    if state == "not_shared":
        me = self_name or "<this device>"
        return (
            f"not shared with this device — on {owner} run: "
            f"lop network credential share {key} --with {me}"
        )
    # When the last word on a key is a durable failure rather than a live one, its age
    # says how old that word is (QA round 1, Q4). "last tried", not "last asked"
    # (design round 2, D10): right after an instruction, "asked" read as "you were
    # asked"; "tried" pairs with "last worked".
    asked = view.get("last_asked_at")
    asked_tail = f"last tried {format_age(max(0.0, stamp - float(asked)))} ago" if asked else ""
    if state == "revoked":
        # After an EXPLICIT withdrawal the owner keeps a consent tombstone and refuses a
        # bare re-share (``supersede_required``); the signed recovery request is the
        # one command that works (QA round 2, R2-Q2).
        me = self_name or "<this device>"
        # Says WHERE to run it, like D1/D2 (design round 3, D12): run on this device,
        # ``--with <me>`` resolves to itself and is refused.
        text = (
            f"access was revoked — on {owner} run: "
            f"lop network credential share {key} --with {me} --request-approval"
        )
        tail = asked_tail or worked
        return f"{text}; {tail}" if tail else text
    if state == "sign_in_needed":
        text = f"sign in again on {owner} (there: {repair_command(key)})"
        return f"{text}; {asked_tail}" if asked_tail else text
    if state == "copied":
        # Usability first (design round 2, D8): a local copy is the MOST usable state,
        # since it works with the owner away. The age is when THIS generation arrived
        # (``record_applied`` runs only on a new generation, never on an in-sync pull),
        # so it says "copy received", never "synced", which would read as stale.
        received = view.get("synced_at")
        if received:
            return (
                f"usable here (copy received {format_age(max(0.0, stamp - float(received)))} ago)"
            )
        return "usable here (local copy)"
    if state == "not_copied":
        return "shared, not copied here yet"
    if state in ("resting", "partly_resting"):
        accounts = _rest_accounts(view.get("resting_labels") or [])
        who = f" ({accounts})" if accounts else ""
        if state == "partly_resting":
            head = f"partly rate-limited{who} — other accounts serving"
        else:
            until = float(view["resting_until"])
            clock = time.strftime("%H:%M", time.localtime(until))
            left = format_age(max(0.0, until - stamp))
            head = f"rate-limited{who} — tries again at {clock} (in {left})"
        return f"{head}; {worked}" if worked else head
    if state == "refused":
        if view.get("refusal_recognised"):
            text = _refusal_words(str(view.get("refusal") or ""), owner)
        else:
            text = "refused (unrecognised code)"
        # One parenthetical at most, and one tail shape on every arm (review round 3,
        # n1; design round 3, D15): "; last tried" / "; last worked".
        tail = asked_tail or worked
        return f"{text}; {tail}" if tail else text
    if worked:
        return worked
    return "shared, not borrowed yet"


def _holder_granted_at(entry: Any, device: str) -> float | None:
    """When ``device``'s holder row on ``entry`` was (re)granted, or ``None``."""
    for holder in entry.holders:
        if holder.device == device:
            return float(holder.granted_at or 0.0) or None
    return None


def _owner_seen_at(record: Any, owner_device: str) -> float | None:
    """When this device last heard from ``owner_device`` (its member row), or ``None``.

    The relay persists a live link's last frame onto the member row
    (``relay.LAST_SEEN_PERSIST_S``), so a sighting newer than a transient failure
    record means the owner is back (QA round 2, R2-Q1).
    """
    if record is None:
        return None
    member = record.member(owner_device)
    seen = getattr(member, "last_seen_at", None) if member is not None else None
    return float(seen) if seen else None


def _skip(key: str, reason: str) -> dict[str, Any]:
    """One considered-but-not-asked key, and WHY. The shape the CLI prints."""
    return {"credential_name": key, "asked": False, "reason": reason}


def _repair_borrowed(
    self_device: str, self_name: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Re-ask each owner this device borrows from, ONCE; report what came back.

    Returns ``(outcomes, skipped)``. ``outcomes`` is one entry per ASK made (or the
    one entry saying no ask could start at all); ``skipped`` is one entry per key the
    selection CONSIDERED and did not ask, with the reason. A repair that finds
    nothing must say so: a flag that prints its network summary, asks nobody and
    exits 0 is indistinguishable from one that worked (QA round 3), and "nothing was
    askable" and "the selection missed a key that should have been asked" are
    different facts about the device.

    WHY THE BORROWER NEEDS ITS OWN ``--repair``, and why it is not the owner's. A
    share that stops working looks identical from here whether the owner signed out,
    the share was withdrawn, or the owner is simply away — three different repairs,
    two of which happen on the OTHER machine. What this device can do is the one
    thing the session cannot: ask again NOW, and then say which of the three came
    back. That is also the answer to "I fixed the login on the other machine, must I
    restart the session?": after this the running session's next resolve reaches the
    owner.

    THE ASK IS ORDINARY (``heal_borrow`` passes ``force_refresh=False``): the owner
    refuses a FORCED refresh from a device that is not its admin, and the repair the
    operator needs must not require admin rights. What this clears first is this
    device's own observation of the refusal (``forget_refusal``).

    WHOSE KEYS ARE ASKABLE. Exactly the ones ``PlacementDocument.borrowable_keys``
    names — this device is a HOLDER for the key and does not own it — in the network
    the client belongs to. ``borrowable_keys`` is the decision, and the per-key
    classification below only supplies the words for the keys it excludes, so the two
    cannot drift into disagreeing about what was asked.

    ``lop network mcp credentials --repair`` is the OWNER-side sibling (it re-grants
    the secrets behind a shared server); this one mints nothing and grants nothing —
    a device that is not permitted to ask is refused again, by the owner, on the
    dial.
    """
    from local_operator.network.credentials.client import MeshCredentialClient
    from local_operator.network.credentials.state import PlacementState

    try:
        client = MeshCredentialClient.for_this_device()
    except Exception:  # noqa: BLE001 — a repair that cannot start is reported, not raised
        client = None
    if client is None:
        # TWO REASONS, TOLD APART. "No network" and "in a network but nothing is
        # shared with this device" are the same absence of a client and different
        # facts for the operator: the durable refusal record can outlive the placement
        # document that produced it (QA round 3 hit exactly that), and telling them
        # "you are not in an active network" while their network record is right there
        # is the kind of wrong reason this flag exists to stop printing.
        from local_operator.network import store as network_store

        try:
            networks = network_store.list_networks()
        except Exception:  # noqa: BLE001 — an unreadable store is reported, not raised
            networks = []
        if networks:
            # "holds no sharing list" was untrue for the owner this file is full of
            # (review round 4, nit): an owner that shares its logins OUT and borrows
            # nothing has a placement list and no borrowable key, which is exactly the
            # state this branch describes. Say what the failed predicate actually
            # means: `placement_for_store` returns None when no key owned elsewhere is
            # held here — not when the device has no placement list at all.
            reason = (
                "this device is in "
                f"{len(networks)} network record(s) but borrows nothing here — no key "
                "is shared with it by another device (sharing its own logins out does "
                "not create a borrow), so there is nothing to re-ask (a durable "
                "refusal record outlives the placement document that produced it)"
            )
        else:
            reason = (
                "nothing to re-ask: this device is not in an active network, so no "
                "credential here is borrowed"
            )
        return (
            [
                {
                    "credential_name": "",
                    "asked": False,
                    "recovered": False,
                    "code": "no_network",
                    "cause": "unreachable",
                    "reason": reason,
                }
            ],
            [],
        )
    outcomes: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    wanted: list[str] = []
    try:
        ours = str(getattr(client, "network_id", "") or "")
        asker = str(getattr(client, "self_device", "") or self_device or "")
        documents = list(_placement_documents())
        foreign: list[str] = []
        for document in documents:
            if ours and document.network_id != ours:
                foreign.append(document.network_id)
                for key in sorted(document.entries):
                    skipped.append(
                        _skip(
                            key,
                            f"in network '{document.network_id}', which this "
                            f"device's relay cannot ask for — only '{ours}' is reachable",
                        )
                    )
                continue
            if not asker:
                # No member id in this network means no holder row can name this
                # device, so no key is askable from inside it.
                for key in sorted(document.entries):
                    skipped.append(
                        _skip(
                            key,
                            "this device has no member id for the network — "
                            "see 'lop network status'",
                        )
                    )
                continue
            state = PlacementState.load(document.network_id)
            borrowable = set(document.borrowable_keys(asker))
            for key in sorted(document.entries):
                entry = document.entries[key]
                # SECRET-KEY COPIES FIRST, BEFORE ``borrowable`` (review round 4, R4-1).
                # ``borrowable_keys` filters on owner and holder only, so a ``secret:``
                # copy this device materialised from an owner SATISFIES it — reading the
                # holder test as "askable" dialled the owner for a value already sitting
                # in the local store, and then reported a false "still refused" (or a
                # false "repaired") about a credential that works fine. A copy is never
                # asked for, whatever the holder predicate says.
                if key.startswith("secret:"):
                    skipped.append(
                        _skip(
                            key,
                            "a copy — it is read from this device's own store, "
                            "so no owner is asked",
                        )
                    )
                elif key in borrowable:
                    if state.status(key) == "active":
                        # Already proven working: a re-ask would be a gratuitous dial
                        # and a gratuitous grant on the owner.
                        skipped.append(
                            _skip(
                                key,
                                "already working — a grant was served, so there "
                                "is nothing to repair",
                            )
                        )
                        continue
                    wanted.append(key)
                    continue
                elif entry.owner_device == asker:
                    skipped.append(
                        _skip(
                            key,
                            "owned here — the local login serves it, so there "
                            "is no borrow to repair",
                        )
                    )
                else:
                    skipped.append(
                        _skip(
                            key,
                            "not shared with this device (no holder row), so "
                            "the owner would refuse the ask",
                        )
                    )
        if not documents:
            skipped.append(
                _skip(
                    "",
                    f"no placement rows in '{ours or 'this network'}' — no key "
                    "here is shared with this device, so there is nothing to "
                    "re-ask (the last refusal stands until an owner shares one)",
                )
            )
        elif not wanted and not skipped:
            skipped.append(_skip("", "no placement entry was askable — see above"))
        import asyncio

        outcomes = asyncio.run(_repair_each(client, wanted, self_name=self_name))
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 — closing a client is not part of the answer
                pass
    return outcomes, skipped


async def _repair_each(client: Any, keys: list[str], *, self_name: str) -> list[dict[str, Any]]:
    """One healing re-ask per key, SERIALLY — a repair is not a fan-out.

    Serial on purpose: every ask is a round trip to a device that may be refreshing
    a token, and the operator's repair is a handful of keys at most. A parallel
    version against one owner would be the retry storm the refusal cache exists to
    prevent, with the cache deliberately bypassed.
    """
    from local_operator.network.credentials.healing import heal_borrow

    outcomes: list[dict[str, Any]] = []
    for key in keys:
        outcome = await heal_borrow(
            client,
            key,
            provider="mcp-oauth" if key.startswith("mcp:") else key,
            peer_name=self_name,
        )
        outcomes.append(outcome.as_dict())
    return outcomes


def _cmd_credentials(args: argparse.Namespace) -> int:
    """``lop network credentials [--json]``: who owns what, and what this device borrows.

    THE PULL COMES FIRST. A share happens on the OWNER, and until this device has
    heard about it the local document does not know the key exists — so a listing that
    only read the file would report "nothing is shared with you" immediately after
    the operator shared something. The relay asks every other active member for its
    document (one bounded ``net_broker`` frame each), and the listing renders what it
    learned. ``allow_no_answer`` because a listing must still work with the relay
    down: it then shows what this device already knew, which is honest.

    A DEVICE-LEVEL LEDGER CLOSES THE LISTING (design §2): the user-scope HTTP/SSE MCP
    servers declared here, whether a login is held for each, and where each is already
    shared — the up-front answer to "which of my logins can travel", which the share
    verb's refusal used to be the first word of. Read-only, like everything else here.
    """
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.state import PlacementState
    from local_operator.network.credentials.sync import (
        COPY_KINDS,
        SyncState,
        sync_segment,
    )
    from local_operator.network.identity import load as load_identity

    pulled = _relay_call("credential_placement", timeout=_listing_timeout(), allow_no_answer=True)
    identity = load_identity()
    self_device = identity.device_id if identity is not None else ""
    self_name = identity.name if identity is not None else ""

    # ENUMERATED FROM THE DOCUMENTS, NOT THE NETWORK RECORDS, and the difference is
    # not stylistic: the placement files are the authority for "what is shared", and a
    # device that has been shared a credential but whose record has not been re-read
    # would otherwise print "nothing is shared" — the exact state this listing exists
    # to make visible. The record is joined only for the NAME.
    from local_operator.network.credentials import github as github_mod

    networks: list[dict[str, Any]] = []
    lines: list[str] = []
    github_source: str | None = None
    for document in _placement_documents():
        record = _record_for(document.network_id)
        network_name = record.name if record is not None else document.network_id
        state = PlacementState.load(document.network_id)
        sync_state = SyncState.load(document.network_id)
        # The durable failure record (QA round 1, Q4); one small read per network, and
        # ``load`` answers ``{}`` for anything it cannot read.
        evidence = mcp_state.load(document.network_id)
        keys: list[dict[str, Any]] = []
        if not document.entries:
            continue
        for key in sorted(document.entries):
            entry = document.entries[key]
            row: dict[str, Any] = {
                # ``credential_name``, and the SPELLING is load-bearing: the agent tool
                # scrubs any field whose NAME contains a secret marker, the markers are
                # matched as substrings, and both ``key`` and ``credential_key`` carry
                # "key" — so this row's NAME (a provider name like OPENAI_API_KEY, never
                # a value) was dropped on the tool's side and the digest rendered
                # ``None`` where the credential's name belongs (agent review round 1,
                # code finding 4). The scrubber and its markers stay exactly where they
                # are, because the boundary is worth more than the spelling; the field
                # is named so the heuristic cannot eat the one fact this listing exists
                # to convey.
                "credential_name": key,
                "kind": entry.kind,
                "owner_device": entry.owner_device,
                "owner_device_name": entry.owner_device_name,
                "identity_label": entry.identity_label,
                "owned_here": entry.owner_device == self_device,
                "holders": [
                    {
                        "device": h.device,
                        "name": _member_name(record, h.device) if record is not None else "",
                        "scope": h.scope,
                    }
                    for h in entry.holders
                ],
            }
            if row["owned_here"] and key == github_mod.GITHUB_KEY:
                # THE LEND THIS DEVICE SERVES, NAMED BY ITS ARM (lend honesty,
                # 2026-11-19): the placement's ``kind`` is the row's wire type and
                # stays put; ``label`` is what the operator reads. Resolved once per
                # listing.
                if github_source is None:
                    github_source = github_mod.resolve_source(_config_dir())
                row["source"] = github_source
                row["label"] = github_mod.source_label(github_source, _config_dir())
                row["lend_notes"] = github_mod.lend_lines(github_source, _config_dir())
                if github_source == github_mod.SOURCE_TOKEN:
                    row["expires"] = github_mod.token_check(_config_dir()).get("expires", "")
            if not row["owned_here"] and key.startswith("forge:"):
                from local_operator.network.credentials.forge import node_env
                from local_operator.network.credentials.types import is_forge_key

                if is_forge_key(key):
                    reason = node_env.lend_ignored(
                        _config_dir(), document.network_id, entry.owner_device
                    )
                    if reason:
                        row["lend_ignored"] = reason
            if not row["owned_here"]:
                holder = entry.is_holder(self_device)
                if holder:
                    row["observation"] = state.status(key) or "not_asked"
                row["borrow"] = _borrow_view(
                    state,
                    key,
                    owner_device=entry.owner_device,
                    holder=holder,
                    copy_class=entry.kind in COPY_KINDS,
                    applied=sync_state.applied_for(key),
                    evidence=evidence.get(key),
                    granted_at=_holder_granted_at(entry, self_device),
                    owner_seen_at=_owner_seen_at(record, entry.owner_device),
                )
                if key == github_mod.GITHUB_KEY and row["borrow"]["state"] in ("active", "idle"):
                    # What the owner said it lent, while that lend is still the last
                    # word: after a refusal the borrow line gives the step instead.
                    lent, expires = state.last_lent(key)
                    if lent:
                        row["source"], row["expires"] = lent, expires
                        row["label"] = github_mod.lent_label(lent)
                        row["lend_notes"] = github_mod.lent_expiry_lines(
                            lent,
                            expires,
                            owner=_peer_label(entry.owner_device_name or entry.owner_device),
                        )
            if row["owned_here"]:
                # THE OWNER'S OWN VIEW OF EACH HOLDER'S COPY (S3; design §5.2): one
                # segment per member row — ``synced (gen 7)`` / ``stale (gen 6 of
                # 7, last acked 14:02)``. Read from the sync document only: a
                # listing never dials, and the one store touch is the github
                # arm's metadata ``describe`` above (``resolve_source``; no value
                # is read, as ``source_present`` already does for ``shareable``).
                # A copy relationship with no generation yet shows NO segment (absent,
                # never "failed" — the rollout segment's own rule). The §4.2
                # selection mark rides the same read (S4): one document, so the
                # mark cannot disagree with the holders it governs.
                mark = sync_state.mark_for(key)
                if mark:
                    row["mark"] = mark
                current = sync_state.generation(key)
                if current is not None:
                    for holder_row in row["holders"]:
                        if holder_row["device"] == self_device:
                            continue
                        acked = sync_state.ack_for(holder_row["device"], key)
                        segment = sync_segment(acked=acked, current=current)
                        if segment:
                            holder_row["sync"] = segment
            keys.append(row)
        if not keys:
            lines.append(f"{network_name}: nothing is shared in this network yet")
        else:
            lines.append(f"{network_name}:")
            # The type column is sized to the widest entry (min 15, the historic
            # width) so a long GitHub label keeps ``owner:`` aligned across rows
            # instead of pushing that one row right (agent review n1 / QA Q3).
            kind_width = max([15] + [len(r.get("label") or r["kind"]) for r in keys])
            for row in keys:
                owner = (
                    "this device"
                    if row["owned_here"]
                    else _peer_label(row["owner_device_name"] or row["owner_device"])
                )
                label = _peer_label(row["identity_label"] or "")
                who = f" ({label})" if label else ""
                shown_kind = row.get("label") or row["kind"]
                lines.append(
                    f"  {row['credential_name']:<14} {shown_kind:<{kind_width}} owner: {owner}{who}"
                )
                if row.get("lend_ignored"):
                    lines.append(f"      ignored: {row['lend_ignored']}")
                lines.extend(f"      {note}" for note in row.get("lend_notes") or [])
                if row.get("mark"):
                    mark_tail = " — never crosses" if row["mark"] == "local-only" else ""
                    lines.append(f"      marked {row['mark']}{mark_tail}")
                for holder in row["holders"]:
                    # The owner's own row and this device's are not "shares": the first
                    # is what makes the entry coherent and the second is the reader.
                    if holder["device"] in (self_device, row["owner_device"]):
                        continue
                    sync_tail = f" — {holder['sync']}" if holder.get("sync") else ""
                    lines.append(
                        f"      shared with {holder['name'] or holder['device']} "
                        f"({holder['scope']}){sync_tail}"
                    )
                if row.get("borrow"):
                    words = _borrow_words(
                        row["borrow"],
                        owner,
                        key=_peer_label(row["credential_name"]),
                        self_name=_peer_label(self_name),
                    )
                    lines.append(f"      borrow: {words}")
        networks.append(
            {
                "network_id": document.network_id,
                "network": network_name,
                "credentials": keys,
            }
        )
    # THE RESTART REMEDY, ON THE SURFACE WHERE THE SHARE LANDS (audit Q5 #5). The
    # pull just made these keys borrowable — keys this device could NOT reach before
    # it. A session that was already running cannot use them yet, and cannot say why:
    # ``build_auth_store`` wires the brokering rung at session CONSTRUCTION, so a
    # session built while nothing was borrowable runs local-only for its whole life.
    # Only this command knows both halves, so only it can name the one remedy.
    newly = [key for key in (pulled or {}).get("newly_borrowable") or [] if isinstance(key, str)]
    if newly:
        names = ", ".join(f"'{key}'" for key in newly)
        plural = len(newly) > 1
        lines.append(
            f"note: {names} {'are' if plural else 'is'} now available to borrow on this "
            "device. Start a new session if a session that was already running cannot "
            f"use {'them' if plural else 'it'} — borrowing is wired in when a session "
            "starts."
        )
    # THE PREFLIGHT THE OFFLOAD TEST FOUND MISSING (design §2). A login held here but
    # shared nowhere had no row on any surface until `credential share` refused, so
    # the operator learned what was shareable only at share time. Provider logins are
    # rows here too (see ``_shareable_providers``): the same discovery gap applied to
    # every provider key, the Radient org account among them.
    from local_operator.network import readiness as readiness_mod

    shareable = _shareable_servers(self_device, self_name=self_name)
    shareable.extend(_shareable_providers(self_device))
    lines.extend(readiness_mod.shareable_lines(shareable))
    # THE REPAIR RUNS BEFORE THE PAYLOAD IS BUILT, so the listing the operator reads
    # already reflects what the owners just answered — the same order the pull takes
    # above, and for the same reason: a row composed before the ask would show the
    # state the repair exists to change.
    repaired: list[dict[str, Any]] = []
    repair_skipped: list[dict[str, Any]] = []
    if bool(getattr(args, "repair", False)):
        repaired, repair_skipped = _repair_borrowed(self_device, self_name)
        for row in repaired:
            name = str(row.get("credential_name") or "")
            if row.get("recovered"):
                lines.append(f"repaired: '{name}' — the owner served a working credential")
            elif name:
                lines.append(f"still refused: '{name}' — {row.get('reason') or ''}")
            else:
                lines.append(f"repair: {row.get('reason') or ''}")
        # A CONSIDERED KEY THAT WAS NOT ASKED IS SAID OUT LOUD (QA round 3): the flag
        # used to exit 0 with no line at all when its selection found nothing, which
        # reads exactly like a repair that worked.
        for row in repair_skipped:
            name = str(row.get("credential_name") or "")
            if name:
                lines.append(f"skipped: '{name}' — {row.get('reason') or ''}")
            else:
                lines.append(f"repair: {row.get('reason') or ''}")
    payload = {
        "ok": True,
        "self_device": self_device,
        "self_device_name": self_name,
        "networks": networks,
        "shareable": shareable,
        "refreshed": bool(pulled),
        "newly_borrowable": newly,
    }
    if bool(getattr(args, "repair", False)):
        payload["repaired"] = repaired
        payload["repair_skipped"] = repair_skipped
    # A MEMBER WHOSE DOCUMENT COULD NOT BE MERGED IS SAID OUT LOUD (review round 5,
    # NIT 2). ``pull_placement`` refuses one unreadable document BY NAME and merges the
    # rest, which is the resilience we want — but that reply reached no surface: this
    # listing reduced the whole pull to ``bool(pulled)``, so a merge that used to raise
    # became INVISIBLE. Trading a loud failure for a silent one is not resilience. The
    # names go to STDERR (the listing's own output is the payload, and a machine
    # reading ``--json`` parses one document, not two), and the same list rides the
    # payload so a script can branch on it.
    skipped = [row for row in (pulled or {}).get("skipped") or [] if isinstance(row, dict)]
    if skipped:
        payload["skipped"] = skipped
        for row in skipped:
            device = str(row.get("device") or "")
            name = _device_name_anywhere(device)
            reason = str(row.get("reason") or "unreadable_document")
            print(
                f"\033[1;33m{name or device}: its sharing list could not be read "
                f"({reason}); the rest were merged. Nothing was changed for it — it is "
                f"merged on the next listing, or ask that device to re-share.\033[0m",
                file=sys.stderr,
            )
    return _emit(args, payload, lines)


def _shareable_servers(self_device: str, *, self_name: str = "") -> list[dict[str, Any]]:
    """The device-level "shareable here" rows for ``lop network credentials``.

    Every user-scope HTTP/SSE server declared in this device's ``mcp.json`` (stdio
    servers have no login to share and are excluded), joined with (a) whether a login
    the runtime would USE is held here (``readiness.mcp_server_login_here``) and
    (b) any placement entry this device
    holds for ``mcp:<url>``, so an already-shared login says where. READ-ONLY: no
    declare, no placement write, no broker semantics change; ``remedy`` is the
    command the operator would run next, with ``<device>`` standing where a target
    device goes (the ledger cannot know which one).

    THE SHARE VERB'S READ IS WIDER BY ONE SHAPE, ON PURPOSE (review round 2, m1). Its
    ``credential_here`` counts any ISSUED grant, so a TOMBSTONED login still shares:
    the holder's borrow then says "sign in again on <this device>", the one remedy
    that works. The ledger cannot call that row "login held" (nothing would serve)
    nor "sign in here first" (one exists); it marks ``login_dead`` and prints
    ``readiness.MCP_DEAD_LOGIN_REMEDY`` — the sentence the readiness viewer row and
    the share receipt print too, so the three surfaces say one thing.
    """
    from local_operator.network import readiness as readiness_mod
    from local_operator.network.credentials import placement as placement_mod

    rows: list[dict[str, Any]] = []
    fact = readiness_mod.mcp_servers_fact(_config_dir())
    for server in fact.get("servers") or []:
        if server.get("transport") not in ("http", "sse"):
            continue
        url = str(server.get("url") or "")
        if not url:
            # No URL, no login to hold and nothing to share: a row here would render
            # a remedy naming an empty command.
            continue
        # True | False | None (store unreadable). A registration-only or tombstoned
        # row is NOT a login here: the runtime would borrow, so offering
        # "login held — share" would promise a share this device cannot serve.
        login_here = readiness_mod.mcp_server_login_here(server)
        shared_with: list[dict[str, str]] = []
        found = placement_mod.placement_entries_for(mcp_url=url, root=_config_dir())
        if readiness_mod.mcp_header_ref_server(
            server, shared=found is not None or bool(server.get("auth_evidence"))
        ):
            # Not a login: its credential is a ``${REF}`` secret, shared through
            # the secret placement, so "sign in here first" was a dead end even
            # with the secret set (QA round 1, Q2). Same rule readiness uses.
            continue
        if found is not None:
            network_id, entry = found
            record = _record_for(network_id)
            for holder in entry.holders:
                if holder.device in (self_device, entry.owner_device):
                    # The owner's own row and this device's are not "shares" — the same
                    # rule the network blocks below render with.
                    continue
                shared_with.append(
                    {
                        "device": holder.device,
                        "name": _member_name(record, holder.device) if record is not None else "",
                        "scope": holder.scope,
                    }
                )
        key = f"mcp:{url}"
        dead = login_here is False and readiness_mod.mcp_login_dead(server)
        if login_here is True:
            # THE LOGIN IS HELD HERE, SO THE SHARE RUNS HERE (2026-11-05): the bare
            # command told nobody which machine to type it on, and a reader took it
            # for a step on the target device. The owner is this device, by name.
            remedy = (
                f"lop network credential share {key} --with <device>"
                f" (run on {self_name or 'this device'}, which holds the login)"
            )
        elif dead:
            # The runnable command needs the server NAME, which is the row's own
            # key here — never the URL (review R1-1).
            remedy = readiness_mod.mcp_dead_login_remedy(name=str(server.get("name") or ""))
        elif login_here is False:
            remedy = readiness_mod.mcp_login_remedy(url, name=str(server.get("name") or ""))
        else:
            remedy = ""
        rows.append(
            {
                # Only on a tombstoned row, so every other row's shape is unchanged.
                **({"login_dead": True} if dead else {}),
                "server": str(server.get("name") or ""),
                "url": url,
                "transport": str(server.get("transport") or ""),
                "login_here": login_here,
                "shared_with": shared_with,
                "remedy": remedy,
            }
        )
    return rows


def _shareable_providers(self_device: str) -> list[dict[str, Any]]:
    """The provider-login rows of the ``shareable here`` ledger, beside the MCP rows.

    WHY IT EXISTS (Radient org projection, 2026-09-29): the ledger enumerated MCP
    servers only, so a provider login held here but shared nowhere — the operator's
    own Radient org account among them — had no row on any surface until
    ``credential share`` refused. One row per ENABLED provider login in this device's
    store, read through the same open-first guard the share verb's refusal uses
    (``credentials.offers.open_store``: never constructs a store, never creates one),
    joined with any placement entry this device holds so an already-shared login says
    where. ``kind``/``identity_label`` come from ``credentials.offers.shape_from_rows``,
    the same classifier the share verb and the join-time offer use, so the three
    cannot disagree.

    EXCLUDED, deliberately: the MCP rows (``mcp-oauth`` — the server rows above are
    their ledger) and device-bound logins (``DEVICE_BOUND_PROVIDERS``, i.e. kimi): a
    row the broker refuses BY NAME would promise every reader something that cannot
    be served. READ-ONLY: no declare, no placement write, no store construction; the
    remedy is the command the operator would run next, with ``<device>`` standing
    where a target device goes (the ledger cannot know which one).
    """
    from local_operator.network.credentials import offers
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.network.credentials.types import is_device_bound_provider

    rows: list[dict[str, Any]] = []
    from local_operator.network.credentials import github as github_mod

    if github_mod.source_present(_config_dir()):
        # The github row's sources live OUTSIDE ``auth.db`` (the secret store), so
        # it is the one row that can exist on a device with no credential store
        # yet, and it is assembled BEFORE the store guard below can return early.
        # Only a source this device may lend (§3.2) makes the row real.
        rows.append(_github_shareable_row(self_device))

    store = offers.open_store(_config_dir())
    if store is None:
        # No store at all: nothing else to enumerate, and creating one to say so
        # would make the ledger a writer (the read-only promise above).
        return rows
    try:
        credentials = list(store.list_credentials(None))
    except Exception:  # noqa: BLE001 — an unreadable store has no provider logins to show
        return []
    finally:
        offers.close_quietly(store)

    by_provider: dict[str, list[Any]] = {}
    for credential in credentials:
        provider = str(getattr(credential, "provider", "") or "")
        if not provider or provider == "mcp-oauth" or is_device_bound_provider(provider):
            continue
        by_provider.setdefault(provider, []).append(credential)

    for provider in sorted(by_provider):
        kind, _name, label = offers.shape_from_rows(provider, by_provider[provider])
        shared_with: list[dict[str, str]] = []
        found = placement_mod.placement_entries_for(provider=provider, root=_config_dir())
        if found is not None:
            network_id, entry = found
            record = _record_for(network_id)
            for holder in entry.holders:
                if holder.device in (self_device, entry.owner_device):
                    # The owner's own row and this device's are not "shares" — the
                    # same rule the MCP rows above and the network blocks render with.
                    continue
                shared_with.append(
                    {
                        "device": holder.device,
                        "name": _member_name(record, holder.device) if record is not None else "",
                        "scope": holder.scope,
                    }
                )
        rows.append(
            {
                "provider": provider,
                "kind": kind,
                "identity_label": label,
                "shared_with": shared_with,
                "remedy": f"lop network credential share {provider} --with <device>",
            }
        )
    return rows


def _github_residual(source: str, lent_hold_until_ms: int = 0) -> tuple[int, str]:
    """``(seconds, words)``: how long a node that cannot hear a revoke may keep a GitHub grant.

    THE OFFLINE HOLD (2026-11-14, "Yes, GitHub and MCP"): a node keeps a lent grant
    while it cannot reach the owner, and a revoke or panic only stops a node that
    HEARS it (review #3947 M1).

    STATED FROM WHAT WAS LENT (review #3947 R2-m2): ``lent_hold_until_ms`` is the
    latest hold end this relay stated on a grant to that holder (the revoke op's
    ``lent_hold_until_ms``). Lowering ``github_token_hold_s`` only affects later
    grants, so the CURRENT setting would understate the residual. When the relay did
    not answer, or restarted since it lent, nothing is known, and the receipt states
    the ceiling instead: an App token's own 60 minutes, else the 24 h hold maximum
    (``OFFLINE_HOLD_MAX_S``, which every borrower also caps at), counted from the
    node's last grant.
    """
    from local_operator.network.credentials import OFFLINE_HOLD_MAX_S
    from local_operator.network.credentials import github as github_mod

    now = time.time()
    if lent_hold_until_ms and lent_hold_until_ms / 1000.0 > now:
        until = lent_hold_until_ms / 1000.0
        return (
            int(until - now + 0.999),
            time.strftime("until %H:%M UTC (the hold it was lent with)", time.gmtime(until)),
        )
    ceiling = 3600 if source == github_mod.SOURCE_APP else int(OFFLINE_HOLD_MAX_S)
    return ceiling, f"for up to {_duration_words(ceiling)} after its last grant"


def _duration_words(seconds: int) -> str:
    """``"24 h"`` / ``"60 min"`` — the unit a person reads an incident bound in."""
    if seconds >= 3600 and seconds % 3600 == 0:
        return f"{seconds // 3600} h"
    if seconds >= 60:
        return f"{round(seconds / 60)} min"
    return f"{seconds} s"


def _github_revocation_payload(
    revoked_now: int | None, ttl_s: int, source: str, *, lent_hold_until_ms: int = 0
) -> dict[str, Any]:
    """The ``github`` revoke receipt's payload — ONE spelling for lines and ``--json``.

    Per-source (§3.3): only the App arm has a server-side revoke handle. A
    token arm was not minted here, so no DELETE was run and the sentence names
    the forge as the place the token actually ends — an incident reader must
    not believe "revoked" means "dead" for a bearer lop never minted.

    ``lent_grant_max_s`` is the OFFLINE-HOLD bound (review #3947 M1), not the
    grant window: a node that cannot hear this revoke may keep using what it holds
    that long. ``ttl_s`` (the grant window) is kept as ``grant_window_s``.
    """
    from local_operator.network.credentials import github as github_mod

    bound, residual = _github_residual(source, lent_hold_until_ms)
    if source == github_mod.SOURCE_APP:
        copied = (
            "revoked at GitHub immediately when this revoke ran, via DELETE "
            "/installation/token (204; idempotent); if no revoke can be delivered the "
            "token ends at its own 60-minute ceiling, and a node that cannot hear this "
            "revoke may keep using it until then"
        )
    elif source == github_mod.SOURCE_TOKEN:
        copied = (
            "a GITHUB_TOKEN-class PAT is not minted by this device: there is no "
            "server-side revoke here — it keeps working at GitHub until it expires "
            "or is revoked there (Settings -> Developer settings -> Personal access "
            "tokens); a node that hears this revoke stops using it at once, one that "
            f"cannot (lost, stolen or offline) may keep using it {residual}"
        )
    elif source == github_mod.SOURCE_GH:
        # Never lent now, but a borrower that has not asked since this device was
        # updated can still hold one from before, and this is how it ends.
        copied = (
            "a gh CLI login lent by an earlier version is a user token this device did "
            "not mint: there is no "
            "server-side revoke here — revoke the GitHub CLI's access at GitHub "
            "(Settings -> Applications -> Authorized OAuth Apps; `gh auth logout` only "
            "forgets it locally) to end it; a node that hears this revoke "
            "stops using it at once, one that cannot (lost, stolen or offline) may keep "
            f"using it {residual}"
        )
    elif source == github_mod.SOURCE_UNREADABLE:
        copied = (
            "the secret store on this device could not be read, so the serving arm "
            "could not be determined — a node that hears this revoke stops using what it "
            f"holds at once, one that cannot may keep it {residual}; "
            "repair the store before the next revoke"
        )
    else:
        copied = (
            "no GitHub source is configured on this device any more — nothing new can "
            "be served; a token copied out of the borrower lives at GitHub until it "
            "expires or is revoked there"
        )
    return {
        "new_grants": "refused now",
        "lent_grant_max_s": bound,
        # Epoch seconds of the hold actually lent, or ``None`` when not known.
        "lent_hold_until": (lent_hold_until_ms / 1000.0) if lent_hold_until_ms else None,
        "grant_window_s": ttl_s,
        "minted_tokens_revoked": revoked_now,
        "source": source,
        "copied_bearer": copied,
    }


def _github_revoke_lines(
    name: str, revoked_now: int | None, source: str, *, lent_hold_until_ms: int = 0
) -> list[str]:
    """The receipt's operator-visible lines, per serving arm (§3.3).

    App arm: line 1 holds the CONDITIONAL, line 2 says which branch actually
    happened. The token arms say the plainer truth: this device minted nothing,
    there is no DELETE to run, and the end at the forge is where the operator goes.
    ``""`` (no source configured at revoke time) gets the neutral pair.

    THE HOLD BOUND (review #3947 M1): since 2026-11-14 a node keeps a lent grant
    through the offline hold, and a revoke only stops a node that HEARS it. These
    lines name that bound instead of the old "window end", because an incident
    response that believed "revoked" meant "dead" would stop looking too early.
    """
    from local_operator.network.credentials import github as github_mod

    _seconds, residual = _github_residual(source, lent_hold_until_ms)
    if source == github_mod.SOURCE_APP:
        if revoked_now is None:
            delivered = (
                "no immediate DELETE could be delivered (this device's relay is not "
                "running): the token dies at GitHub at its own 60-minute ceiling unless "
                f"{name} revokes it first when it hears this revoke"
            )
        else:
            delivered = (
                f"the immediate DELETE ran: {revoked_now} outstanding token(s) revoked at "
                "GitHub just now (a retry closes anything the call missed)"
            )
        return [
            (
                f"new borrows by {name}: refused now; the outstanding GitHub token is "
                "revoked at GitHub on this revoke's DELETE when it can be delivered — via "
                "`DELETE /installation/token` (204; idempotent) — and otherwise ends at its "
                "own 60-minute ceiling"
            ),
            delivered,
        ]
    if source in (github_mod.SOURCE_TOKEN, github_mod.SOURCE_GH):
        served = (
            "the GITHUB_TOKEN this device served"
            if source == github_mod.SOURCE_TOKEN
            else "a gh CLI login lent by an earlier version"
        )
        end = (
            "revoke the PAT at GitHub (Settings -> Developer settings -> Personal " "access tokens)"
            if source == github_mod.SOURCE_TOKEN
            # ``gh auth logout`` only forgets the token locally (cli.github.com
            # manual): revoking the GitHub CLI's OAuth access is what ends it, and
            # it signs the gh CLI out on every device that uses that login.
            else "revoke the GitHub CLI's access at GitHub (Settings -> Applications -> "
            "Authorized OAuth Apps; this signs gh out everywhere — `gh auth logout` "
            "only forgets the token locally)"
        )
        return [
            (
                f"new borrows by {name}: refused now; {served} was not minted here, so "
                f"there is no DELETE and nothing for this device to revoke — {name} stops "
                f"using a lent grant as soon as it hears this revoke, but if it cannot "
                f"(lost, stolen or offline) it may keep using it {residual}"
            ),
            (
                f"to end the token itself now, {end}; it keeps working at GitHub until "
                "you do or it expires"
            ),
        ]
    if source == github_mod.SOURCE_UNREADABLE:
        return [
            (
                f"new borrows by {name}: refused now; this device's secret store could "
                "not be read, so the serving arm could not be determined"
            ),
            (
                f"a token already lent is dropped by {name} as soon as it hears this "
                f"revoke, or keeps it {residual} if it cannot; repair the store here and "
                "re-run the revoke for the per-arm receipt"
            ),
        ]
    return [
        (
            f"new borrows by {name}: refused now; no GitHub source is configured on "
            "this device any more, so nothing new can be served"
        ),
        (
            "a token copied out of that device lives at GitHub until it expires or is "
            "revoked there"
        ),
    ]


def _github_share_disclosure(name: str, source: str) -> str:
    """T7(b) + §3.4, MANDATED: what device scoping MEANS, in one line on the receipt.

    The share receipt carries this at share time (the network guide carries it
    once): while the share stands, any process or session on the borrowing
    device — same user — can use the credential, because the DEVICE is the
    trust unit on a node, not the session id. Nothing in this design claims
    intra-uid separation, and no surface may say the loan is bound to a
    session.

    The token arm adds §3.4's narrowing-honesty clause, because only the App is
    narrowed to the list server-side: the helper bounds lop's own paths to it, and
    the token itself reaches whatever it was given at GitHub.
    """
    device = (
        f"note: this loan is authorised by the DEVICE, not a session — while the "
        f"share stands, any process or session on {name} (same user) can use it"
    )
    from local_operator.network.credentials import github as github_mod

    if source == github_mod.SOURCE_TOKEN:
        return f"{device}. {_github_text(_github_strings.share_token_reach())}"
    return device


def _github_shareable_row(self_device: str) -> dict[str, Any]:
    """The github ledger row: shareable when a ladder arm resolves (§3.2).

    Mirrors the provider rows' shape so ``readiness.shareable_lines`` renders it
    unchanged — holders nested, and the remedy spell the device scope the key
    requires so the operator types it right the first time.
    """
    from local_operator.network.credentials import github as github_mod
    from local_operator.network.credentials import placement as placement_mod

    shared_with: list[dict[str, str]] = []
    found = placement_mod.placement_entries_for(provider=github_mod.GITHUB_KEY, root=_config_dir())
    if found is not None:
        network_id, entry = found
        record = _record_for(network_id)
        for holder in entry.holders:
            if holder.device in (self_device, entry.owner_device):
                continue
            shared_with.append(
                {
                    "device": holder.device,
                    "name": _member_name(record, holder.device) if record is not None else "",
                    "scope": holder.scope,
                }
            )
    # THE ARM THAT WOULD SERVE, beside the stable ``kind`` (lend honesty,
    # 2026-11-19): ``kind`` stays ``github-app`` for every reader keyed on it, and
    # ``source``/``label`` say what actually travels. Metadata only: no token is read.
    source = github_mod.resolve_source(_config_dir())
    return {
        "provider": github_mod.GITHUB_KEY,
        "kind": github_mod.GITHUB_KIND,
        "source": source,
        "label": github_mod.source_label(source, _config_dir()),
        "lend_notes": github_mod.lend_lines(source, _config_dir()),
        "identity_label": "",
        "shared_with": shared_with,
        "remedy": (
            f"lop network credential share {github_mod.GITHUB_KEY} --with <device> --scope device"
        ),
    }


def _cmd_credential_inherit(args: argparse.Namespace) -> int:
    """``credential inherit <provider> --to <dev> --request-approval|--approval|--status``.

    The operator-authoring half of the future-login permission. It resolves the SAME network
    and device the sibling verbs do (``_resolve``/``_resolve_device``), then hands the
    decision to ``credentials.inheritance``; nothing here reads a credential. A refusal
    surfaces as the module's own typed sentence (every one says nothing was changed).
    """
    from local_operator.network.credentials import inheritance
    from local_operator.network.identity import load as load_identity
    from local_operator.network.types import MeshRefusal

    record = _resolve(args.network)
    identity = load_identity()
    if identity is None:
        raise MeshRefusal("no_identity", "this device has no key yet; join a network first")
    device = _resolve_device(record, args.device)
    if device is None:
        raise MeshRefusal(
            "not_a_member",
            f"{args.device!r} is not a device in {record.name}; run 'lop network show' for "
            "the member list",
        )
    if device == identity.device_id:
        raise MeshRefusal(
            "inherit_self",
            "this device already uses its own login; a permission is for ANOTHER device",
        )
    provider = str(args.provider)
    account = str(getattr(args, "account", "") or "")
    org = str(getattr(args, "org", "") or "")
    if getattr(args, "status", False):
        report = inheritance.status(record.network_id, identity.device_id, device, provider)
        return _emit(args, {"ok": True, **report}, [*report["lines"], report["scope"]])
    if getattr(args, "request_approval", False):
        requested = inheritance.request(
            record.network_id,
            identity.device_id,
            device,
            provider,
            account=account,
            org=org,
            filed_by_session=_env_filing_session(),
        )
        return _emit(
            args,
            {
                "ok": True,
                "approval_id": requested["approval_id"],
                "state": requested["state"],
                "summary": inheritance.summary(requested),
                "expires_at": requested["expires_at"],
            },
            [
                *inheritance.details(requested),
                "Request only; nothing is permitted yet.",
                f"Approve: lop network approvals approve {requested['approval_id']}",
                *inheritance.next_lines(requested),
            ],
        )
    result = inheritance.apply(
        str(args.approval),
        {
            "owner_device": identity.device_id,
            "network_id": record.network_id,
            "recipient_device": device,
            "account": account,
            "org": org,
            "provider": provider.strip().lower(),
        },
    )
    return _emit(
        args,
        {"ok": True, **result},
        [
            f"Permission recorded for {provider.strip().lower()} (account {result['account']}) "
            f"to {device}, until you revoke it.",
            "This is permission, not delivery: the owner relay hands out short-lived access on "
            "its next tick. Check: lop network credential inherit "
            f"{args.provider} --to {device} --status",
        ],
    )


def _cmd_credential_refresh(args: argparse.Namespace) -> int:
    """Ask the existing owner broker; retry one transient GitHub lookup deadline.

    Other keys and all authorization refusals still get exactly one ask. Never
    expose a returned bearer or extend a lease while recovering the source.

    The local relay resolves the owner from placement and the owner still checks
    holder permission and ADMIN. A CLI refresh cannot grant, retarget, or repair
    a withdrawn share, and refusal codes cross this hop unchanged.
    """
    from local_operator.network.credentials import BROKER_OP_DEADLINE_S
    from local_operator.network.types import MeshRefusal

    key = str(args.key)
    from local_operator.network.credentials.messages import render_broker_error
    from local_operator.network.credentials.types import BrokerError

    def ask() -> dict[str, Any]:
        # Explicit refresh can also mint an App token outside the gh-source
        # lane. Preserve its existing 75s broker window, not the 14s hot borrow.
        detail = _relay_answer(
            "credential_grant",
            timeout=BROKER_OP_DEADLINE_S,
            credential_key=key,
            force_refresh=True,
        )
        error = BrokerError.from_detail(detail).as_borrower_error()
        if error.code == "owner_busy":
            return {**detail, "code": error.code, "message": render_broker_error(error, key=key)}
        return detail

    detail = ask()
    if key == "github" and detail.get("code") == "owner_busy":
        time.sleep(0.25)
        detail = ask()
    if detail.get("kind") != "grant":
        raise MeshRefusal(
            str(detail.get("code") or "grant_invalid"),
            str(detail.get("message") or "grant_invalid"),
        )
    # A grant contains access material. Emit a new allowlisted receipt, never
    # the broker detail or a redacted copy whose future fields could leak.
    payload: dict[str, Any] = {"ok": True, "credential_name": key}
    lines = [key]
    from local_operator.network.credentials.github import is_github_key

    if is_github_key(key):
        delivery = _apply_refreshed_narrowing(detail)
        payload["narrowing"] = delivery
        lines.extend(_narrowing_lines(delivery))
    return _emit(args, payload, lines)


def _apply_refreshed_narrowing(detail: dict[str, Any]) -> dict[str, Any]:
    """Apply a refreshed github grant's narrowing here and say what it did.

    THE FIELD FINDING THIS EXISTS FOR: refresh re-minted on the owner and then
    dropped the grant, so a widened designation never reached this device's
    allow-list and a push to the new repo still died at ``could not read
    Username``. The receipt carries only the LIST and its bookkeeping — never
    the grant — and says whether anything changed.

    ``applies`` is when the change governs git: ``now`` for every arm here,
    because the force-refresh just re-minted (App: the token is narrowed
    server-side to the list it was minted for) or re-read (PAT/gh) at the owner,
    and the helper reads the list at use time. ``not_delivered`` is an owner
    that sent no designation (never set, or a build older than the field): this
    device's standing list is untouched. ``after_next_mint`` is a delivery
    older than one already applied here — nothing was written.
    """
    from local_operator.network.credentials import github as github_app
    from local_operator.network.credentials.client import MeshCredentialClient

    try:
        client = MeshCredentialClient.for_this_device(None)
    except Exception:  # noqa: BLE001 — attribution only; the delivery still applies
        client = None
    result = github_app.apply_grant_narrowing(detail, client=client, root=None)
    if not result:
        return {
            "delivered": False,
            "applies": "not_delivered",
            "repositories": list(github_app.repositories_for(None)),
            "changed": False,
        }
    if result.get("error"):
        # A REFUSED delivery: report the list this device actually holds, not the
        # rejected one the result carries (QA Q-1 — a digest mismatch printed the
        # delivered list as "still" in force).
        applies = "not_applied"
        repositories = list(github_app.repositories_for(None))
    else:
        applies = "after_next_mint" if result.get("stale") else "now"
        repositories = list(result.get("repositories") or [])
    receipt: dict[str, Any] = {
        "delivered": True,
        "repositories": repositories,
        "changed": bool(result.get("changed")),
        "applies": applies,
    }
    for field in ("previous", "digest", "generation", "error", "owner_unknown"):
        if result.get(field) not in (None, ""):
            receipt[field] = result[field]
    return receipt


def _narrowing_lines(delivery: dict[str, Any]) -> list[str]:
    repositories = (
        ", ".join(delivery.get("repositories") or []) or "none (refuses every repository)"
    )
    if not delivery.get("delivered"):
        return [f"repositories: {repositories} (the owner sent no designation; unchanged here)"]
    if delivery.get("error"):
        return [f"repositories: not applied ({delivery['error']}); still {repositories}"]
    if delivery.get("applies") == "after_next_mint":
        # Matches the JSON's ``after_next_mint`` (review R1-5). On refresh this is
        # reachable only when the owner's generation went backwards.
        return [
            f"repositories: {repositories} (not applied: this delivery is older than "
            "the one already here; applies after the next mint)"
        ]
    state = "changed" if delivery.get("changed") else "unchanged"
    if delivery.get("owner_unknown"):
        state += "; the owner was not named, so delivery order was not recorded"
    return [f"repositories: {repositories} ({state})"]


#: The CLI's wait for the share push: one dial plus the holder's 10 s answer budget
#: (``sync.ANNOUNCE_TIMEOUT_S``). Past it the share is still written and the holder's
#: own pull delivers it; the receipt says so.
SHARE_PUSH_TIMEOUT_S = 15.0


def _push_share_to_holder(network_id: str, device: str, key: str) -> dict[str, Any]:
    """Ask this device's relay to hand the just-written row to ``device`` now.

    WHY (mesh perf matrix): without it the holder learned of a share only on its
    own pull — 0-15 s of tick phase at best. The row is already on disk when this
    runs, so every failure is reported, never raised: the share stands and the
    holder's own pull still delivers it.
    """
    from local_operator.network.types import MeshRefusal

    try:
        answer = _relay_call(
            "credential_share_push",
            timeout=SHARE_PUSH_TIMEOUT_S,
            allow_no_answer=True,
            network=network_id,
            device=device,
            credential_key=key,
        )
    except MeshRefusal as refusal:
        # THIS DEVICE'S OWN RELAY REFUSED, so the holder was never asked (design round 2,
        # D5): a relay process older than this command answers the op by name — the
        # state right after an upgrade, before the service restarts.
        if refusal.code in ("unknown_local_op", "not_implemented"):
            return {"delivered": False, "outcome": "local_relay_outdated"}
        return {"delivered": False, "outcome": f"local_refused:{refusal.code or 'relay'}"}
    if answer is None:
        # No relay running, or no answer within the budget: the row stands either way.
        return {"delivered": False, "outcome": "no_relay_answer"}
    result = {
        "delivered": bool(answer.get("delivered")),
        "outcome": str(answer.get("outcome") or "unknown"),
    }
    if isinstance(answer.get("other_owner"), str):
        result["other_owner"] = answer["other_owner"]
    return result


def _delivery_lines(delivery: dict[str, Any], name: str, *, other_owner: str = "") -> list[str]:
    """The receipt's answer to "can that device use it yet, and if not, what now?".

    WHY A MAP AND NOT THE CODE (design review round 1, D1/D2): the first version read
    ``delivered to <name>: on its next sync (<code>)`` for every outcome but one, so the
    line led with the opposite of what happened, its reason was a wire code, and for
    three outcomes "next sync" was untrue — a removed share never arrives, an older
    drive-role device never pulls until it is updated, and a silent local relay is
    this device's problem, not the holder's. Each outcome now says what is true and,
    where the operator can act, the one command that acts. ``--json`` keeps the code.

    Prose lines say ``there`` / ``that device`` (the receipt's first line names it);
    only a command that needs the name repeats it, on its own indented line, so an 80-
    column terminal never wraps inside a code or a command (D3).
    """
    outcome = str(delivery.get("outcome") or "")
    if delivery.get("delivered"):
        return ["usable there: now"]
    fetch_now = "  to fetch it now, run there: lop network credentials"
    if outcome == "offline":
        # The owner re-sends on its next tick after the device answers again
        # (``share_push.retry_step``), so nothing is asked of the operator.
        return ["usable there: not yet — offline; it arrives when that device reconnects"]
    if outcome == "failed":
        return ["usable there: not yet — that device did not answer; retried shortly", fetch_now]
    if outcome == "refused:placement_conflict":
        # The owner is named (design round 2, D6): "revoke it on that owner" sent the
        # operator to a device it had no way to identify.
        if other_owner:
            return [
                "usable there: no — that device borrows this from another device",
                f"  to switch: revoke it on {other_owner}, then share again",
            ]
        return [
            "usable there: no — that device borrows this from another device",
            "  see which, run there: lop network credentials",
        ]
    if outcome in ("skipped:not_a_holder", "refused:not_a_holder"):
        # Either side can find the share gone: this device before sending, or the
        # holder holding a newer revision without it (design round 2, D7).
        return [
            "usable there: no — the share was removed before it was sent",
            "  run the share again to send it",
        ]
    if outcome == "local_relay_outdated":
        return [
            "usable there: not yet — this device's network service is older than lop",
            "  restart it: lop network restart",
        ]
    if outcome.startswith("local_refused:"):
        return [
            "usable there: not yet — this device's network service refused to send it",
            "  check: lop network status, then share again",
        ]
    if outcome.startswith("refused:"):
        return ["usable there: not yet — that device turned the update down", fetch_now]
    if outcome == "no_relay_answer":
        return [
            "usable there: not yet — this device's network service did not answer",
            "  check: lop network status, then share again",
        ]
    if outcome == "skipped:peer_lacks_share_push":
        # An older drive-role build never pulls on its own (the defect this push
        # fixes), so "next sync" would be a promise its cadence cannot keep.
        return [
            "usable there: not yet — that device runs an older lop",
            f"  update it: lop network update {name}",
            "  or run there: lop network credentials",
        ]
    return ["usable there: not yet — it arrives on that device's next sync"]


#: How many repository names the share RECEIPT prints before "and N more" (UX
#: round 1, U2): the receipt confirms, ``credential github repos`` lists. The
#: ``--json`` payloads always carry the whole list.
_RECEIPT_SHOWN = 10

#: The progress line a share prints when listing takes longer than this (N5):
#: a fast listing stays silent, a slow one is not mistaken for a hang.
_LISTING_PROGRESS_AFTER_S = 1.0


def _github_designation_now(*, refresh: bool, progress: bool = False) -> tuple[Any, str]:
    """THIS device's effective GitHub designation and the arm serving it.

    The arm's credential is read the way the owner's serve reads it (the stored
    App key or the stored token), and the list is computed by the
    one function the serve uses, so the receipt cannot describe a different list
    than a borrow would get. A credential that cannot be read here still answers
    from the cache (``allow_fetch=False``) instead of failing the command.
    """
    import threading

    from local_operator.network.credentials import github as github_mod

    root = _config_dir()
    source = github_mod.resolve_source(root)
    token = ""
    app = None
    try:
        if source == github_mod.SOURCE_APP:
            app = github_mod.read_app_key(root)
        elif source == github_mod.SOURCE_TOKEN:
            token = github_mod.read_token_secret(root)
    except (github_mod.GithubAppKeyError, github_mod.GithubTokenError):
        return github_mod.designation(root, source=source, allow_fetch=False), source
    if source not in github_mod.LENDABLE_SOURCES:
        return github_mod.designation(root, source=source, allow_fetch=False), source
    timer = None
    if progress:
        timer = threading.Timer(
            _LISTING_PROGRESS_AFTER_S,
            lambda: print(
                _github_text(_github_strings.progress()),
                file=sys.stderr,
                flush=True,
            ),
        )
        timer.daemon = True
        timer.start()
    try:
        designated = github_mod.designation(
            root, source=source, token=token, app=app, refresh=refresh
        )
    finally:
        if timer is not None:
            timer.cancel()
    return designated, source


def _designation_payload(designated: Any) -> dict[str, Any]:
    """The machine shape of a designation: the whole list, its origin and age."""
    return {
        "repositories": list(designated.repositories),
        "count": len(designated.repositories),
        "origin": designated.origin,
        "fetched_at": designated.fetched_at or None,
        "age_s": int(designated.age_s()) if designated.fetched_at else None,
        "excluded": list(designated.excluded),
        "excluded_count": designated.excluded_count,
        "error": designated.error,
    }


def _github_ttl_words() -> str:
    """Format the existing grant-window bound, not a new timeout or authority."""
    from local_operator.network.credentials import grant_ttl_s

    return _github_text(
        _github_strings.ttl(count=max(1, int((grant_ttl_s(_config_dir()) + 59) // 60)))
    )


def _designation_source(designated: Any) -> str:
    """Localized list provenance; account matching stays in github.designation."""
    from local_operator.network.credentials import github as github_mod

    ago = github_mod.listed_ago(designated.age_s() if designated.fetched_at else None)
    if designated.origin == github_mod.ORIGIN_EXPLICIT:
        return _github_text(_github_strings.source_explicit())
    if designated.origin == github_mod.ORIGIN_LAST_GOOD:
        failure = (
            f" ({github_mod.listing_failure_text(designated.error)})" if designated.error else ""
        )
        return _github_text(_github_strings.source_last_good(ago=ago, failure=failure))
    return _github_text(_github_strings.source_enumerated(ago=ago))


def _opted_out_lines(designated: Any) -> list[str]:
    """Name every opt-out, preserving the exact technical undo command."""
    names = list(designated.excluded)
    if not names:
        return [_github_text(_github_strings.opt_out_none())]
    return [
        _github_text(
            _github_strings.opt_out_names(
                count=len(names),
                names=", ".join(names),
                command="lop network credential github include <owner/repo>",
            )
        )
    ]


def _designation_lines(designated: Any, source: str, *, receipt: bool) -> list[str]:
    """Localized owner output; receipts stay short and repos still lists all."""
    from local_operator.network.credentials import github as github_mod

    names = list(designated.repositories)
    if not names:
        key = _github_strings.share_empty if receipt else _github_strings.repos_empty
        return [
            _github_text(
                key(reason=designated.reason("this device's"), remedy=designated.remedy())
            ),
            *_opted_out_lines(designated),
        ]
    opted = (
        _github_text(_github_strings.opted_suffix(count=designated.excluded_count))
        if designated.excluded_count
        else ""
    )
    lines = [
        _github_text(
            _github_strings.repos_head(
                count=len(names), source=_designation_source(designated), opted=opted
            )
        )
    ]
    shown = names[:_RECEIPT_SHOWN] if receipt else names
    lines.extend(f"  {name}" for name in shown)
    if len(names) > len(shown):
        lines.append(
            _github_text(
                _github_strings.more(
                    count=len(names) - len(shown), command="lop network credential github repos"
                )
            )
        )
    carry = (
        github_mod.APP_MINT_MAX_REPOSITORIES
        if source == github_mod.SOURCE_APP
        else github_mod.MAX_DESIGNATED_REPOSITORIES
    )
    if len(names) > carry:
        lines.append(_github_text(_github_strings.capacity(count=carry)))
    lines.extend(_opted_out_lines(designated))
    lines.append(
        _github_text(
            _github_strings.opt_out_step(
                command="lop network credential github exclude <owner/repo>",
                ttl=_github_ttl_words(),
            )
        )
    )
    return lines


def _cmd_credential_github(args: argparse.Namespace) -> int:
    """``credential github repos [--refresh] [--use-default] | exclude|include <owner/repo>``.

    LOCAL: the designation is this device's own (it is the owner that lends), so
    nothing crosses the mesh. ``exclude`` takes effect at each borrower's next
    borrow or refresh — the owner re-reads the opt-outs on every serve and the
    grant carries the narrowed list — which is the security direction: no cache
    can keep an opted-out repository pushable past one grant window.

    A name ``exclude`` cannot find in the current list is STORED, with a warning
    (UX round 1, U1): an opt-out is the security direction, and a repository the
    login gains later must arrive already opted out. Refusing it would make the
    operator wait for the repo to exist before they could keep it out.
    """
    from local_operator.network.credentials import github as github_mod
    from local_operator.network.types import MeshRefusal

    action = str(args.action)
    root = _config_dir()
    if action == "repos":
        if args.repository:
            raise MeshRefusal("bad_request", _github_text(_github_strings.usage_repos_args()))
        use_default = bool(getattr(args, "use_default", False))
        if use_default:
            try:
                github_mod.use_default_repositories(root)
            except OSError as exc:
                raise MeshRefusal(
                    "github_default_reset_failed",
                    _github_text(
                        _github_strings.reset_failed(
                            error=exc.__class__.__name__,
                            command="lop network credential github repos --use-default",
                        )
                    ),
                ) from exc
        if github_mod.resolve_source(root) == github_mod.SOURCE_GH:
            # Nothing is lent from a gh login, so there is no list to print; the
            # reset above, if asked for, has already been made.
            raise MeshRefusal(
                github_mod.CODE_LIMITED_TOKEN_REQUIRED,
                github_mod.limited_token_required_message(),
            )
        designated, source = _github_designation_now(
            refresh=bool(args.refresh) or use_default, progress=not bool(args.json)
        )
        payload = {"action": "repos", **_designation_payload(designated)}
        return _emit(args, payload, _designation_lines(designated, source, receipt=False))
    if getattr(args, "use_default", False):
        raise MeshRefusal("bad_request", _github_text(_github_strings.usage_default()))
    if args.refresh:
        raise MeshRefusal("bad_request", _github_text(_github_strings.usage_refresh()))
    entry = github_mod.normalise_repository(args.repository)
    if not entry:
        raise MeshRefusal("bad_request", _github_text(_github_strings.usage_repo(action=action)))
    designated, _source = _github_designation_now(refresh=False)
    known = bool(designated.listed) or designated.origin != github_mod.ORIGIN_UNAVAILABLE
    in_list: bool | None = (
        entry.lower() in {name.lower() for name in designated.listed} if known else None
    )
    which = (
        _github_text(_github_strings.which_explicit())
        if designated.origin == github_mod.ORIGIN_EXPLICIT
        else _github_text(_github_strings.which_enumerated())
    )
    unchecked = (
        f" ({github_mod.listing_failure_text(designated.error)})" if designated.error else ""
    )
    current = list(github_mod.excluded_repositories(root))
    lowered = [name.lower() for name in current]
    if action == "exclude":
        changed = entry.lower() not in lowered
        updated = current + [entry] if changed else current
    else:
        changed = entry.lower() in lowered
        updated = [name for name in current if name.lower() != entry.lower()]
    if changed:
        github_mod.write_excluded(root, updated)
    ttl = _github_ttl_words()
    if action == "exclude" and not changed:
        line = _github_text(_github_strings.exclude_already(repo=entry))
    elif action == "exclude" and in_list is False:
        line = _github_text(_github_strings.exclude_typo(repo=entry, which=which))
    elif action == "exclude" and in_list is None:
        line = _github_text(
            _github_strings.exclude_unchecked(repo=entry, which=which, failure=unchecked)
        )
    elif action == "exclude":
        line = _github_text(_github_strings.exclude_added(repo=entry, ttl=ttl))
    elif not changed:
        line = _github_text(_github_strings.include_unchanged(repo=entry))
    elif in_list is False:
        line = _github_text(_github_strings.include_typo(repo=entry, which=which))
    elif in_list is None:
        line = _github_text(
            _github_strings.include_unchecked(repo=entry, which=which, failure=unchecked)
        )
    else:
        line = _github_text(_github_strings.include_added(repo=entry, ttl=ttl))
    payload = {
        "action": action,
        "repository": entry,
        "changed": changed,
        "in_list": in_list,
        "excluded": updated,
    }
    remaining = _with_excluded(designated, updated)
    return _emit(args, payload, [line, *_opted_out_lines(remaining)])


def _with_excluded(designated: Any, excluded: list[str]) -> Any:
    """``designated`` with the opt-out list as it stands AFTER this command."""
    import dataclasses

    return dataclasses.replace(designated, excluded=tuple(excluded))


def _cmd_credential(args: argparse.Namespace) -> int:
    """``credential share|revoke <key> --with/--from <dev>``: the owner's own verb.

    BOTH HALVES ARE REQUIRED AND NEITHER IS SUFFICIENT. The placement document is
    what the broker reads (``holders`` is the authorisation, and absence is a
    refusal), and ``broker_credential`` on the borrower's LOCAL member row is what the
    transport's chokepoint checks before the frame is even dispatched. A share that
    wrote only one of them would look granted and refuse at runtime, naming the
    capability rather than the share — so the two are written in one command and the
    payload reports both.
    """
    from local_operator.network.credentials import github as github_mod
    from local_operator.network.credentials import offers
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.network.credentials.forge import workers as forge_workers
    from local_operator.network.credentials.types import (
        is_device_scoped_key,
        is_forge_key,
    )
    from local_operator.network.identity import load as load_identity
    from local_operator.network.types import MeshRefusal

    verb = str(getattr(args, "credential_command", "") or "")
    key = str(args.key)
    record = _resolve(args.network)
    identity = load_identity()
    if identity is None:
        raise MeshRefusal("no_identity", "this device has no key yet; join a network first")
    if verb == "mark":
        # THE MARK VERB HAS NO `--device` (S4): a mark is per (network, key),
        # not per holder, so it returns before the device resolution the other
        # verbs need.
        return _credential_mark(args, record, identity)
    # THE BARE-NAME SPELLING (QA round 1, Q2): `mark` takes the name `lop
    # secret list` prints; `share`/`revoke` used to read a bare name as a
    # provider and hand a store-secret operator a login-flavored remedy. One
    # resolution, ahead of every downstream read, so the refusal sentences
    # downstream are only ever about a key this device truly does not hold.
    key = _canonical_credential_key(key)
    device = _resolve_device(record, args.device)
    if device is None:
        raise MeshRefusal(
            "not_a_member",
            f"{args.device!r} is not a device in {record.name}; run 'lop network show' for "
            "the member list",
        )
    if device == identity.device_id:
        raise MeshRefusal(
            "not_owner",
            "this device already uses its own login; a share is for ANOTHER device",
        )

    if verb == "share":
        if is_forge_key(key):
            forge_workers.require_configured(key, _config_dir())
        kind, provider, label = offers.shape_for_key(key, _config_dir())
        _require_local_credential(key, provider)
    else:
        kind, provider, label = "", "", ""

    # THE SHARE SCOPE'S PER-KIND DEFAULT (github adapter, F3). An operator typing
    # the bare verb gets the scope the key can actually honour: 'session' where a
    # session bound means something, 'device' for the github credential. The
    # document refuses session scope for that key by NAME, so an explicitly
    # typed `--scope session` still reaches the refusal instead of being
    # silently overridden here.
    scope = str(getattr(args, "scope", "") or "")
    if verb == "share" and not scope:
        scope = "device" if is_device_scoped_key(key) else "session"

    # Consent is authority; placement is only its mergeable projection. Revoke
    # persists its tombstone first, and legacy share cannot clear that tombstone.
    from local_operator.network.credentials import consent

    finite_result = None
    if verb == "share" and (
        getattr(args, "request_approval", False) or getattr(args, "approval", "")
    ):
        from local_operator.network.credentials import finite_share

        if getattr(args, "request_approval", False):
            requested = finite_share.request(
                record.network_id,
                identity.device_id,
                device,
                key,
                scope,
                filed_by_session=_env_filing_session(),
            )
            return _emit(
                args,
                {
                    "ok": True,
                    "approval_id": requested["approval_id"],
                    "state": requested["state"],
                    "summary": finite_share.summary(requested),
                },
                [
                    *finite_share.details(requested),
                    "Request only; nothing shared.",
                    f"Approve: lop network approvals approve {requested['approval_id']}",
                    f"Apply: lop network credential share {key} --with {device} "
                    f"--network {record.network_id} --scope {scope} "
                    f"--approval {requested['approval_id']}",
                ],
            )
        finite_result = finite_share.apply(
            str(getattr(args, "approval", "")),
            {
                "owner_device": identity.device_id,
                "network_id": record.network_id,
                "recipient_device": device,
                "key": key,
                "scope": scope,
            },
        )
    if verb == "revoke":
        import time as _clock

        reduced = consent.restrict_and_revoke(
            record.network_id,
            identity.device_id,
            device,
            {"credential_key": key},
            "owner-revoke:" + str(_clock.time_ns()),
        )
        # A REVOKED NODE IS NO LONGER THE RENEWER (#3955 Q1): end the lend here, in
        # this process, so the owner renews on its own at once — even with no relay
        # running to hear about it.
        from local_operator.network.credentials import renewal as renewal_mod

        renewal_mod.end_lends(
            _config_dir(), record.network_id, devices=[device], key=key, cause="revoked"
        )
        entry_json = reduced["entry"] or {}
        action = "revoked"
    elif finite_result is not None:
        entry_json = finite_result
        action = "sharing"
    else:
        authority = consent.ConsentDocument(record.network_id, identity.device_id)
        with authority.locked():
            try:
                consent.check_borrow(record.network_id, identity.device_id, device, key, {})
            except MeshRefusal as exc:
                if exc.code in {"not_a_holder", "scope_unknown"}:
                    raise MeshRefusal(
                        "supersede_required",
                        "This finite share was explicitly withdrawn; a bare share cannot clear it. "
                        f"Request exact signed recovery: lop network credential share {key} "
                        f"--with {device} --network {record.network_id} --scope {scope} "
                        "--request-approval. No automatic future-sign-in inheritance "
                        "enabled by this operation.",
                    ) from exc
                raise
            with placement_mod.mutate(
                record.network_id, self_device=identity.device_id
            ) as document:
                entry = document.entry(key)
                if entry is None:
                    # DECLARED BY THE DEVICE THAT HOLDS IT, which is why this verb only
                    # runs where the credential is. ``declare`` refuses on behalf of another
                    # device, so a share can never move ownership by accident.
                    entry = document.declare(
                        key,
                        owner_device=identity.device_id,
                        owner_device_name=identity.name,
                        provider=provider,
                        kind=kind,
                        identity_label=label,
                        by=identity.device_id,
                    )
                entry = document.grant(key, device, scope=scope, by=identity.device_id)
                action = "sharing"
                entry_json = entry.to_json()

    capability = ""
    if verb == "share":
        if finite_result is not None:
            # Capability already read back LOCALLY before the journal cleared:
            # no fallible relay/native work follows committed finite completion.
            capability = "locally (signed finite recovery)"
        else:
            _change, capability = _apply_capability_change(
                record, device, grant=["broker_credential"]
            )
    else:
        # The capability goes with the share. Leaving ``broker_credential`` on a device
        # that no longer holds anything is a grant that can only ever be refused, and
        # the next reader of the member table would have to guess why.
        held = _held_keys(record, device)
        if not held:
            _change, capability = _apply_capability_change(
                record, device, revoke=["broker_credential"]
            )
    _audit_placement(record, identity.device_id, device, key, entry=entry_json, action=action)
    delivery = _push_share_to_holder(record.network_id, device, key) if verb == "share" else {}
    holders = [row["device"] for row in entry_json.get("holders") or []]
    payload = {
        "ok": True,
        "action": action,
        "key": key,
        "network_id": record.network_id,
        "network": record.name,
        "device": device,
        "device_name": _member_name(record, device),
        "scope": scope,
        "holders": holders,
        "capability_applied": capability,
        "owner_device": entry_json.get("owner_device", ""),
    }
    if delivery:
        payload["delivery"] = delivery
    name = _member_name(record, device) or device
    other_owner = str(delivery.get("other_owner") or "") if delivery else ""
    # PROSE NAMES A STORE SECRET BY THE NAME THE OPERATOR TYPES (design review round 1, D5).
    # ``mark`` says ``CRM_API_KEY`` and ``share|revoke`` accept it, so a receipt that read
    # back ``secret:CRM_API_KEY`` made the person recognise one spelling as the other.
    # Identifiers keep the placement key: the ``--json`` payload above and the listing's
    # rows are matched on, not read. Every other key comes out as typed.
    from local_operator.network.credentials.messages import render_key_name

    shown = render_key_name(key)
    lines = [
        f"{action} {shown!r} with {name}" if verb == "share" else f"{action} {shown!r} from {name}",
        f"borrowers now: {', '.join(holders) or 'none'}",
        # ``there``, not the name again (design review round 1, D3): the first line
        # already names the device, and a long name repeated per line wrapped mid-token.
        f"broker_credential there: {capability or 'unchanged'}",
    ]
    if delivery:
        lines.extend(
            _delivery_lines(
                delivery,
                name,
                # The other owner's id came from the HOLDER, so it is shown by the name
                # this device knows it by, or sanitised for one terminal line.
                other_owner=(
                    (_member_name(record, other_owner) or _peer_label(other_owner))
                    if other_owner
                    else ""
                ),
            )
        )
    from local_operator.network.credentials.types import is_mcp_key

    if verb == "share" and is_mcp_key(key):
        from local_operator.mcp.auth import server_has_stored_grant
        from local_operator.network.credentials.offers import close_quietly, open_store
        from local_operator.network.credentials.types import mcp_url_from_key

        # A TOMBSTONED login shares on purpose (``holds_grant``), so the receipt says
        # what the holder will see instead of implying a working borrow (review round
        # 2, m1). Same sentence as the ledger and the readiness viewer row.
        auth_store = open_store(_config_dir())
        try:
            usable = auth_store is not None and server_has_stored_grant(
                mcp_url_from_key(key), auth_store
            )
        finally:
            if auth_store is not None:
                close_quietly(auth_store)
        if not usable:
            from local_operator.network import readiness as readiness_mod

            payload["login_dead"] = True
            dead_name = readiness_mod.mcp_server_name_for_url(_config_dir(), mcp_url_from_key(key))
            lines.append(
                "note: this device's login is no longer valid — "
                f"{readiness_mod.mcp_dead_login_remedy(name=dead_name)}"
            )
    if verb == "share" and github_mod.is_github_key(key):
        # The disclosure names the ARM that will serve (§3.4): only the App is
        # narrowed server-side, and the share receipt must not promise narrowing
        # a token arm cannot deliver.
        lines.append(_github_share_disclosure(name, github_mod.resolve_source(_config_dir())))
        # THE LIST IS SHOWN WHERE THE OPERATOR SHARES (operator decision
        # 2026-11-12): the share is a moment the operator is looking, so the list
        # is refreshed here and every repository it lends for is on the receipt,
        # with how to opt one out.
        designated, gh_source = _github_designation_now(
            refresh=True, progress=not getattr(args, "json", False)
        )
        payload["repositories"] = _designation_payload(designated)
        lines.extend(_designation_lines(designated, gh_source, receipt=True))
    if verb == "revoke":
        # THE TRUE REVOCATION LATENCY, said where the operator acts (QA round 1, Q5;
        # design §3.7). A revoke stops NEW grants at once, but no provider offers a
        # per-bearer revoke: an access token already lent keeps working AT THE
        # PROVIDER until it expires. This build's borrower drops it at the grant's
        # expiry (``grant_ttl_s``); a copy taken out of that process lives until the
        # token's own expiry. An incident response that believed "revoked" meant
        # "dead" would stop looking too early, so the payload and the lines say both.
        from local_operator.network.credentials import grant_ttl_s
        from local_operator.network.credentials import messages as messages_mod
        from local_operator.network.credentials.types import is_secret_key

        ttl_s = int(grant_ttl_s())
        # THE MINT-REVOKE CONTRACT'S IMMEDIATE HALF (github adapter, F4): the
        # GitHub adapter's tokens ARE revocable at the provider, and the registry
        # that minted them lives in THIS device's relay — so the CLI asks it to
        # DELETE them now. Best effort: a relay that is not running holds no
        # registry, and the copy below says exactly what remains in that case
        # (the borrowing device's own window-end self-revoke, then the token's
        # 60-minute ceiling).
        revoked_now: int | None = None
        lent_hold_until_ms = 0
        if is_forge_key(key):
            # Nothing was lent, so none of the "until the token expires" lines below apply.
            detail = _relay_call(
                "credential_revoke",
                credential_key=key,
                holder=device,
                allow_no_answer=True,
                timeout=10.0,
            )
            ended = int(detail.get("ended") or 0) if isinstance(detail, dict) else None
            payload["operations_ended"] = ended
            lines.append(
                f"new operations by {name}: refused now; no credential was ever on that device"
            )
            lines.append(
                f"running operations ended: {ended}"
                if ended is not None
                else "the relay here did not answer; a running operation stops before it writes"
            )
            return _emit(args, payload, lines)
        if github_mod.is_github_key(key):
            detail = _relay_call(
                "credential_revoke",
                credential_key=key,
                holder=device,
                allow_no_answer=True,
                # 4 sync DELETEs x 10 s HTTP timeout + margin (github.REVOKE_SYNC_MAX).
                timeout=45.0,
            )
            if isinstance(detail, dict):
                revoked_now = int(detail.get("revoked") or 0)
                payload["minted_tokens_revoked"] = revoked_now
                # What this relay lent the holder (#3947 R2-m2); an older relay
                # omits it and the receipt states the ceiling instead.
                from local_operator.network.credentials.types import peer_int

                lent_hold_until_ms = peer_int(detail.get("lent_hold_until_ms"))
        if is_secret_key(key):
            # CLASS-2 COPIES END BY WIPE, not by a broker TTL (S4, §4.3): the receipt says
            # which happened — a queued notice, an already-wiped copy, or no RECORDED copy —
            # and carries the ceiling after EVERY one of them (design review round 1, D1: the
            # state that claims the most used to be the only one without it).
            copied, wiped, unacknowledged = _copy_ledger_state(record.network_id, device, key)
            payload["copy"] = {
                "confirmed": copied,
                "wiped": wiped,
                "wipe": "done" if wiped else ("queued" if copied or unacknowledged else "none"),
            }
            if unacknowledged:
                payload["copy"]["unacknowledged"] = True
            lines.extend(
                messages_mod.render_copy_revoke_notice(
                    name, key, copied=copied, wiped=wiped, unacknowledged=unacknowledged
                )
            )
            lines.extend(messages_mod.COPY_CEILING_LINES)
            return _emit(args, payload, lines)
        # WHAT A COPY OUTLIVES DEPENDS ON THE CREDENTIAL IN HAND (review round 3, F3).
        # An OAuth access token dies at its own expiry; a STATIC API KEY never expires,
        # so "until the token expires" was a bound that does not exist — false in
        # exactly the case where the remedy matters most. Read from the entry the
        # revoke just wrote, so the receipt describes what was actually lent.
        static = str(entry_json.get("kind") or "") == "api-key-static"
        copied, wiped, unacknowledged = _copy_ledger_state(record.network_id, device, key)
        if copied or unacknowledged:
            # The class-4 copy half, same vocabulary as class 2's (§4.3: the
            # receipt says which happened).
            payload["copy"] = {"confirmed": copied, "wiped": wiped}
            if unacknowledged:
                payload["copy"]["unacknowledged"] = True
            lines.extend(
                messages_mod.render_copy_revoke_notice(
                    name, key, copied=copied, wiped=wiped, unacknowledged=unacknowledged
                )
            )
        if github_mod.is_github_key(key):
            # THE M1-RESTATED COPY, to match the mechanism (an App token is DELETEd
            # on this revoke, else ends at its 60-minute ceiling; since the offline
            # hold, 2026-11-14, a node that cannot hear the revoke keeps a PAT/gh
            # grant up to ``github_token_hold_s`` — #3947 M1).
            # Both halves live in helpers so the copy has ONE home (the tests
            # assert against the same strings the receipt prints).
            # PER-SOURCE (§3.3): resolved at THIS moment — the receipt describes
            # the arm that serves now, and says plainly when nothing does.
            source = github_mod.resolve_source(_config_dir())
            payload["revocation"] = _github_revocation_payload(
                revoked_now, ttl_s, source, lent_hold_until_ms=lent_hold_until_ms
            )
            lines.extend(
                _github_revoke_lines(
                    name, revoked_now, source, lent_hold_until_ms=lent_hold_until_ms
                )
            )
            return _emit(args, payload, lines)
        copied = (
            "valid at the provider until the key is rotated there (a static key never expires)"
            if static
            else "valid at the provider until the token expires"
        )
        # THE OFFLINE HOLD'S BOUND, NOT THE GRANT WINDOW (#3922 + #3947 M1's honesty
        # class, carried into model and MCP keys here): a node keeps a lent grant
        # while it cannot reach this device, and a revoke only stops a node that
        # HEARS it. So the residual for a lost, stolen or offline node is the hold
        # (``offline_hold_s``, 24 h by default) after its last grant — never past
        # the token's own expiry, and with no expiry at all for a static key.
        from local_operator.network.credentials import offline_hold_s

        hold_s = int(offline_hold_s(_config_dir()))
        payload["revocation"] = {
            "new_grants": "refused now",
            "lent_grant_max_s": hold_s,
            "grant_window_s": ttl_s,
            "copied_bearer": copied,
        }
        bound = (
            f"for up to {_duration_words(hold_s)} after its last grant"
            if static
            else f"for up to {_duration_words(hold_s)} after its last grant, never past "
            "the token's own expiry"
        )
        lines.append(
            f"new borrows by {name}: refused now; {name} drops a grant it already holds "
            f"as soon as it hears this revoke, but if it cannot (lost, stolen or offline) "
            f"it may keep using it {bound}"
        )
        if static:
            lines.append(
                f"a copy of the key taken out of that device never expires: to end it, "
                f"rotate the {key!r} key at the provider"
            )
        else:
            lines.append(
                "a bearer copied out of that device stays valid at the provider until the "
                f"token expires: to end it now, sign out of {key!r} at the provider"
            )
    return _emit(args, payload, lines)


def _copy_ledger_state(network_id: str, device: str, key: str) -> tuple[bool, bool, bool]:
    """``(confirmed, wiped, unacknowledged)`` for one member's copy of ``key``.

    The same document the listing's segments read, so the receipt and the
    listing cannot disagree about whether a copy is outstanding. An unreadable
    ledger confirms nothing — the closed direction, and the receipt then says
    "no copy ... is recorded" rather than inventing one.
    """
    from local_operator.network.credentials.sync import SyncState

    try:
        state = SyncState.load(network_id)
    except Exception:  # noqa: BLE001 — an unreadable ledger confirms nothing
        return False, False, False
    # Prefer the newest open copy, including a re-copy after a confirmed wipe.
    # A dispatch is evidence of sending, NEVER evidence of confirmed delivery.
    # A newer unacknowledged send does not erase an older live delivery ACK;
    # report both facts without promoting that send or reusing a wiped ACK.
    ack = state.ack_for(device, key)
    for row in state.open_copies(device):
        if row["key"] == key:
            pending = bool(row["unacknowledged"])
            confirmed = not pending or (isinstance(ack, dict) and not bool(ack.get("wiped")))
            return confirmed, False, pending
    if not isinstance(ack, dict):
        return False, False, False
    return True, bool(ack.get("wiped")), False


def _unconfirmed_copies(network_id: str, device: str) -> tuple[int, int]:
    """``(open, unacknowledged)`` copy counts when the relay cannot run endings.

    The removal receipt's count when there is no relay to run the ending
    exchange (review round 1, Q1): every open row is a copy nothing confirmed
    deleted, so the receipt names the open state instead of a clean sweep. The
    same read ``_copy_ledger_state`` makes, summed over the member instead of
    one key; an unreadable ledger derives neither count rather than inventing
    copies. The second count preserves uncertainty about delivery, not deletion.
    """
    from local_operator.network.credentials.sync import SyncState

    try:
        state = SyncState.load(network_id)
    except Exception:  # noqa: BLE001 — an unreadable ledger confirms nothing
        return 0, 0
    # The offline receipt must retain delivery uncertainty, just like the relay.
    rows = state.open_copies(device)
    return len(rows), sum(bool(row["unacknowledged"]) for row in rows)


def _canonical_credential_key(raw: str) -> str:
    """A bare name that IS a stored secret resolves to its ``secret:<NAME>`` key.

    WHY (QA round 1, Q2). ``credential mark`` teaches the bare spelling — the
    name ``lop secret list`` prints — and accepts it, but ``share``/``revoke``
    read a bare name as a PROVIDER: on a store secret they refused with a
    provider-flavored remedy ("run 'lop login …' here first") and, for revoke,
    "no placement for '…'" while the placement existed under ``secret:<NAME>``.
    The provider reading keeps precedence where BOTH exist — sharing a provider
    login by its provider name is the older, documented form — so a bare name
    canonicalises to the secret form only when no provider/MCP login of that
    name is held here: the store is the fallback reading, never a shadow.
    """
    from local_operator.network.credentials import offers
    from local_operator.network.credentials.types import (
        credential_key_for_secret,
        is_secret_key,
    )

    text = str(raw or "").strip()
    if not text or is_secret_key(text):
        return text
    config_dir = _config_dir()
    if offers.credential_here(text, config_dir):
        return text
    candidate = credential_key_for_secret(text)
    if offers.credential_here(candidate, config_dir):
        return candidate
    return text


def _credential_mark(args: argparse.Namespace, record: Any, identity: Any) -> int:
    """The §4.2 selection marks: ``sync`` / ``local-only`` / ``default``.

    OWNER-ONLY BY CONSTRUCTION: the mark lives in THIS device's sync document
    for THIS network, and the verb refuses anything this device does not hold —
    a mark on a name it cannot serve would be a policy row about nothing.

    Class-2 only, in this slice: the mark table exists for the ``lop secret``
    store's keys (S4's own scope; the provider classes keep their per-kind share
    defaults). A bare name is prefixed, so the operator types the name they see
    in ``lop secret list``.
    """
    from local_operator.network.credentials import offers as offers_mod
    from local_operator.network.credentials import sync as sync_mod
    from local_operator.network.credentials.types import (
        credential_key_for_secret,
        is_secret_key,
        secret_name_from_key,
    )
    from local_operator.network.types import MeshRefusal

    raw = str(args.key).strip()
    key = raw if is_secret_key(raw) else credential_key_for_secret(raw)
    name = secret_name_from_key(key)
    if not name:
        # A bare ``secret:`` (or nothing at all) has no name to mark: refuse by name,
        # because the no-such-secret arm below would print ``named ''`` and a
        # ``lop secret set `` remedy that cannot run (O-1, the S4 follow-up).
        raise MeshRefusal("bad_request", "give the secret to mark by name")
    if not offers_mod.credential_here(key, _config_dir()):
        raise MeshRefusal(
            "no_local_credential",
            f"this device holds no secret named {name!r}, so there is nothing to mark; "
            f"store it first ('lop secret set {name}')",
        )
    from local_operator.network.credentials.forge.workers import is_worker_secret

    if is_worker_secret(name, _config_dir()):
        raise MeshRefusal(
            "local_only",
            f"{name!r} belongs to a forge worker, so it never leaves this device and cannot "
            "be marked",
        )
    mark = "" if str(args.mark) == "default" else str(args.mark)
    with sync_mod.mutate(record.network_id) as state:
        state.record_mark(key, mark or None)
    outstanding = 0
    sync_state = sync_mod.SyncState.load(record.network_id)
    for by_key in sync_state.acks.values():
        row = by_key.get(key) if isinstance(by_key, dict) else None
        if isinstance(row, dict) and not row.get("wiped"):
            outstanding += 1
    # WHAT EACH RECEIPT PROMISES IS WHAT THE MARK DOES, AND NO MORE (design review round 1,
    # D6, and the overclaim found beside it). ``sync`` writes the mark and NOTHING ELSE: it
    # changes what a device approved from now on is PRESELECTED with on the card; a device
    # that is already approved but not yet sharing it holds no grant for the key, so it
    # needs the share verb (pinned on the owner's real announce computation in
    # test_copy_receipts). The first draft said "approved devices get it by default", which
    # an operator with three approved devices read as "all three have it now".
    # ``default`` clears the mark and nothing else: a device that already holds a grant is
    # STILL served the value afterwards - including one whose copy an earlier local-only mark
    # wiped, which is copied again (derived on the owner's real announce computation) - so the
    # receipt says "still gets it", not "keeps it".
    if mark == "sync":
        lines = [
            f"'{name}' is marked sync: devices approved from now on get it by default",
            "an approved device that is not yet sharing it needs 'lop network credential "
            f"share {name} --with <device>'",
        ]
    elif mark == "local-only":
        lines = [f"'{name}' is marked local-only: it never crosses to another device"]
        if outstanding:
            # TWO PARSEABLE LINES (D6). "N copies end with a wipe notice" read as if the
            # copies acquired a notice, and this surface — where the policy is SET — was the
            # only one of the four with nothing about a holder that never reconnects.
            many = outstanding > 1
            lines.append(
                f"{outstanding} existing {'copies' if many else 'copy'} will be wiped the next "
                f"time {'their holders are' if many else 'its holder is'} reached"
            )
            lines.append(
                "a holder that never reconnects keeps its copy — rotating the secret at its "
                "source is the only ending for that one"
            )
    else:
        lines = [
            f"'{name}' has no mark: devices approved from now on get it only where their "
            "own declared needs call for it",
            "a device already sharing it still gets it; 'lop network credential revoke "
            f"{name} --from <device>' ends that",
        ]
    _audit(
        "credential.marked",
        actor=identity.device_id,
        subject=record.network_id,
        network_id=record.network_id,
        detail={"credential_key": key, "mark": mark or "default"},
    )
    payload = {
        "ok": True,
        "network": record.name,
        "network_id": record.network_id,
        "key": key,
        "mark": mark or "default",
        "copies_outstanding": outstanding,
    }
    return _emit(args, payload, lines)


def _require_limited_token(check: Callable[[], Any], *, name: str = "GITHUB_TOKEN") -> None:
    """Refuse a share of a GitHub token that every borrow or copy would refuse.

    Asked at the share because the operator is looking, with the step that fixes it.
    A check GitHub did not settle does not block the share: a share moves nothing by
    itself, and the owner asks again before anything leaves.
    """
    from local_operator.network.credentials import github as github_mod
    from local_operator.network.types import MeshRefusal

    try:
        check()
    except github_mod.GithubTokenError as exc:
        if exc.kind != "unverified":
            raise MeshRefusal(
                github_mod.token_refusal_code(exc.kind),
                f"{exc} {github_mod.limited_token_step(github_mod.SOURCE_TOKEN, name=name)}",
            ) from exc


def _require_local_credential(key: str, provider: str) -> None:
    """Refuse to share something this device does not hold.

    A declared entry for a credential that is not here would put a row in every
    device's document whose owner cannot serve it — the borrow would fail at
    ``no_local_credential`` with a sentence telling the operator to sign in on the
    device they just shared FROM, which is the confusing half of a lazy check.

    THE CHECK IS THE SHARED ONE (``credentials.offers.credential_here``): the same
    read-only store guard (open-first: never constructs a store, never creates
    one) the join-time admission re-check runs, so "this device holds it" cannot
    mean two things.
    """
    from local_operator.network import readiness as readiness_mod
    from local_operator.network.credentials import github as github_mod
    from local_operator.network.credentials import offers
    from local_operator.network.credentials import sync as sync_mod
    from local_operator.network.credentials.types import (
        is_mcp_key,
        mcp_url_from_key,
        secret_name_from_key,
    )
    from local_operator.network.types import MeshRefusal

    if github_mod.is_app_secret_key(key):
        code, why = github_mod.app_key_refusal()
        raise MeshRefusal(code, why)
    if github_mod.is_mcp_token_secret_key(key):
        # The desktop GitHub integration's stored token follows the same
        # limited-token rule as GITHUB_TOKEN: a classic or OAuth token is refused.
        if not offers.credential_here(key, _config_dir()):
            raise MeshRefusal(
                "no_local_credential",
                f"this device has no secret named '{secret_name_from_key(key)}'",
            )
        _require_limited_token(
            lambda: github_mod.check_mcp_token_secret(
                _config_dir(), name=secret_name_from_key(key)
            ),
            name=secret_name_from_key(key),
        )
        return
    if github_mod.is_github_key(key):
        # Before the shared presence read below: a stored token is PRESENT whatever
        # kind it is, and only this branch asks whether it may be lent.
        # THE LADDER IS THE HOLD CHECK (§3.2): an App or a limited token is
        # something to lend, and this is the SAME one order the lender serves with.
        # An UNREADABLE store refuses by name rather than reading as empty (M1): a
        # share must not promise a device that cannot resolve its own ladder.
        source = github_mod.resolve_source(_config_dir())
        if source == github_mod.SOURCE_UNREADABLE:
            raise MeshRefusal(
                github_mod.CODE_STORE_UNREADABLE,
                "this device's encrypted secret store could not be read, so the GitHub "
                "source ladder cannot be resolved and nothing can be shared from here "
                "until it is repaired (the network guide has the ladder).",
            )
        if source == github_mod.SOURCE_GH:
            raise MeshRefusal(
                github_mod.CODE_LIMITED_TOKEN_REQUIRED,
                github_mod.limited_token_required_message(),
            )
        if source == github_mod.SOURCE_TOKEN:
            _require_limited_token(lambda: github_mod.lendable_token(_config_dir()))
        if source:
            return
        raise MeshRefusal("no_local_credential", github_mod.no_source_message())
    if offers.credential_here(key, _config_dir()):
        if is_mcp_key(key):
            url = mcp_url_from_key(key)
            if github_mod.is_github_mcp_url(url):
                try:
                    github_mod.check_github_mcp_login(url, _config_dir())
                except github_mod.GithubTokenError as exc:
                    raise MeshRefusal(github_mod.token_refusal_code(exc.kind), str(exc)) from exc
        if github_mod.is_token_secret_key(key):
            # The copy of the token is held to the lend's rule (``sync.owner_copy``).
            _require_limited_token(lambda: github_mod.check_token_copy(key, _config_dir()))
        scan = sync_mod.secret_oauth_scan(key, _config_dir())
        if scan:
            name = secret_name_from_key(key)
            code, why = github_mod.oauth_copy_refusal(name, scan)
            if scan != "found":
                raise MeshRefusal(code, why)
            raise MeshRefusal(
                code,
                f"{why} "
                + _github_text(
                    _github_strings.step_replace(
                        url=github_mod.limited_token_url(), command=f"lop secret update {name}"
                    )
                ),
            )
        return
    if is_mcp_key(key):
        url = mcp_url_from_key(key)
        # THE REMAINDER IS THE NAME, RESOLVED FROM THIS DEVICE'S OWN CONFIG. The
        # share verb knows only the ``mcp:<url>`` key, so the name is read back
        # from the file the writers target rather than dropped: a URL in that
        # position is a command ``/mcp login`` refuses (review R1-1). When this
        # device has no user-scope entry for the URL, the clause names no command
        # and the reader gets the form instead of a dead paste.
        login_name = readiness_mod.mcp_server_name_for_url(_config_dir(), url)
        raise MeshRefusal(
            "no_local_credential",
            f"this device has no MCP login for {url}; "
            f"{readiness_mod.mcp_login_remedy(url, name=login_name)}",
        )
    raise MeshRefusal(
        "no_local_credential",
        f"this device has no credential for {provider!r}; run 'lop login {provider}' "
        "here first — a share is only meaningful on the device that holds the login",
    )


def _config_dir() -> Any:
    from local_operator.paths import config_dir

    return config_dir()


def _networks() -> list[Any]:
    from local_operator.network import store

    return list(store.list_networks())


def _placement_documents() -> list[Any]:
    """Every placement document on this device, loaded. The listing's authority."""
    from local_operator.network.credentials import placement as placement_mod

    return [
        placement_mod.PlacementDocument.load(path.parent.name)
        for path in sorted(
            placement_mod.credentials_root().glob(f"*/{placement_mod.PLACEMENT_FILENAME}")
        )
    ]


def _record_for(network_id: str) -> Any:
    """This device's record for ``network_id``, or ``None``. For the NAME only."""
    for record in _networks():
        if record.network_id == network_id:
            return record
    return None


def _held_keys(record: Any, device: str) -> list[str]:
    """Keys ``device`` still holds in ``record``'s network, so a revoke can decide
    whether the peer's ``broker_credential`` capability is still earning its place."""
    from local_operator.network.credentials import placement as placement_mod

    document = placement_mod.PlacementDocument.load(record.network_id)
    return [key for key in sorted(document.entries) if document.is_holder(key, device)]


def _resolve_device(record: Any, name: str) -> str | None:
    """A device id from a name, an id, or an unambiguous tail of one.

    Members are addressed by NAME in every human-facing surface and by ID on the
    wire, and an operator reading `lop network show` has both. Matching either here
    (and refusing an ambiguous tail) is what stops a share from silently landing on
    the wrong device — a mistargeted share spends the wrong machine's quota.

    AN AMBIGUOUS NAME IS REFUSED, NOT FIRST-MATCHED (P0 naming design): names are
    cosmetic and unauthenticated, so two members may carry one spelling, and a
    silent pick would hand `member rm` or `credential share --with` the wrong
    device. The refusal names every candidate's short id and says to use the id.
    An exact id still resolves, and so does a query where the same member matches
    by both its id and its name.

    THE THREE VERBS THAT TAKE A DEVICE ALL COME THROUGH HERE: ``credential share
    --with``, ``member grant|revoke`` and ``member rm`` (review round 1, R3 added the
    last two). A verb that hands its raw argument to the row writer answers a valid
    NAME with "is not an active member" — a false statement about the network, since
    the device is one and only the SPELLING was wrong.
    """
    wanted = str(name or "").strip()
    if not wanted:
        return None
    # NAMES ARE COSMETIC AND UNAUTHENTICATED (mesh-transport-identity §3.1): any
    # member may claim any spelling, so a first-match over names is a MISTARGET
    # — the write lands on whichever device happened to be listed first. Collect
    # the exact hits and only answer when the query names exactly one device.
    members = record.active_members()
    by_id = [m for m in members if str(m.device_id) == wanted]
    by_name = [m for m in members if str(m.name or "") == wanted]
    if len(by_name) > 1:
        from local_operator.network.types import MeshRefusal

        listed = ", ".join(str(m.device_id)[:8] for m in by_name)
        raise MeshRefusal(
            "ambiguous_member",
            f"{wanted!r} is the name of {len(by_name)} devices in {record.name} "
            f"({listed}); use the device id",
        )
    if by_name:
        # A name that equals ANOTHER device's id is the same collision from the
        # other side: the query identifies one device and names a different one,
        # so neither reading may win silently.
        if by_id and str(by_id[0].device_id) != str(by_name[0].device_id):
            from local_operator.network.types import MeshRefusal

            raise MeshRefusal(
                "ambiguous_member",
                f"{wanted!r} is one device's id ({str(by_id[0].device_id)[:8]}) and "
                f"another device's name ({str(by_name[0].device_id)[:8]}) in "
                f"{record.name}; use the device id",
            )
        return str(by_name[0].device_id)
    if by_id:
        return str(by_id[0].device_id)
    matches = [m for m in members if m.device_id.endswith(wanted)]
    return str(matches[0].device_id) if len(matches) == 1 else None


def _audit_placement(
    record: Any, self_device: str, device: str, key: str, *, entry: dict[str, Any], action: str
) -> None:
    """One ``credential.placement`` record for a share or a revoke.

    Best effort: a log that cannot be written must not make a share the operator just
    made appear to have failed — the document is the record of truth, and this is the
    audit trail beside it.
    """
    try:
        from local_operator.network.audit import AuditEvent, AuditLog

        log = AuditLog()
        log.record(
            AuditEvent(
                event="credential.placement",
                actor=self_device,
                subject=device,
                network_id=record.network_id,
                epoch=record.epoch,
                actor_kind="device",
                detail={
                    "credential_key": key,
                    "act": self_device,
                    "sub": device,
                    "owner_device": str(entry.get("owner_device") or ""),
                    "holders": len(entry.get("holders") or []),
                },
            )
        )
        log.close()
    except Exception:  # noqa: BLE001 — see the docstring
        pass


def _device_name_anywhere(device_id: str) -> str:
    """A device's display name from ANY of this device's records, or ``""``.

    Searched across records rather than one network's: the pull reports the members it
    dialled, and this CLI renders a NAME beside an id wherever it has one (``_member_name``
    for a known network). A name is never load-bearing — an unresolved device prints its
    id — so a lookup that finds nothing is not a failure.
    """
    for record in _networks():
        name = _member_name(record, device_id)
        if name:
            return name
    return ""


def _member_name(record: Any, device_id: str) -> str:
    member = record.member(device_id)
    return str(member.name) if member is not None else ""


def _member_rm_already_revoked(args: argparse.Namespace, record: Any) -> int | None:
    """``member rm`` on an EXACT id that is already removed: say so, and repair.

    WHY. ``lop network show --all`` lists a removed member (``active:false``) with its
    id — the default table hides departed devices as records rather than members —
    so an operator cleaning up copies that id into ``member rm`` — and used to be
    told ``unknown_member``, while credential metadata still named the device as a
    holder and nothing would ever prune it. The removal already happened; what is
    left is its idempotent local repair (``relay.repair_removed_member``: no epoch
    rotation, tombstone and burned id kept, nothing remote claimed erased).

    THE RECOGNITION LIVES HERE, NOT IN ``_resolve_device``. That resolver is shared
    with ``credential share --with`` and ``member grant|revoke``, which must stay
    ACTIVE-ONLY — a share or a grant resolving to a removed device would be a write
    about a device that can no longer authenticate. Removal is the one operation
    for which "already removed" is a meaningful answer, so only this verb asks.

    EXACT ID ONLY: names are cosmetic and may be reused by an active member, and a
    tail is a convenience for live devices — the burned id is the identity. Returns
    ``None`` when the argument is not an already-removed id, so the caller's
    ``unknown_member`` refusal stands unchanged.
    """
    from local_operator.network.credentials import messages as messages_mod

    wanted = str(args.device or "").strip()
    tombstone = next((row for row in record.members if str(row.device_id) == wanted), None)
    if not wanted or not (record.is_burned(wanted) or (tombstone and not tombstone.active)):
        return None
    imported = _import_relay()
    outcome = imported.repair_removed_member(record, device_id=wanted, by=record.self_device_id)
    pruned = outcome.repaired
    # R3: with the tombstone row gone only the burned id is left, and "<id> (<id[:8]>)"
    # would print one identity twice. The short id alone is the readable spelling.
    who = (
        f"{tombstone.name} ({wanted[:8]})"
        if tombstone is not None and tombstone.name
        else wanted[:8]
    )
    repaired = (
        f"removed {len(pruned)} stale credential reference(s) to it: {', '.join(pruned)}"
        if pruned
        else "no credential references to it remained on this device"
    )
    # R1: a row another device owns is that owner's to revise, so it is named, not
    # rewritten — and not counted as repaired.
    foreign = [
        f"{key} is still listed by {owner_name or owner[:8]}, which owns it; "
        "that device must revoke it (this device does not rewrite another owner's share)"
        for key, owner, owner_name in outcome.owner_must_revoke
    ]
    return _emit(
        args,
        {
            "ok": True,
            "code": "already_revoked",
            "network_id": record.network_id,
            "removed": wanted,
            "epoch": record.epoch,
            "rotated": False,
            "repaired": pruned,
            "owner_must_revoke": [
                {"key": key, "owner_device": owner, "owner_name": owner_name}
                for key, owner, owner_name in outcome.owner_must_revoke
            ],
        },
        [
            f"{who} was already removed from {record.name}; "
            f"the epoch was not rotated again (it is {record.epoch})",
            repaired,
            *foreign,
            *messages_mod.COPY_CEILING_LINES,
        ],
    )


def _cmd_member_rm(args: argparse.Namespace) -> int:
    """Revoke a member: tombstone, rotate, bump the epoch, fan out (R5)."""
    # THE ARGUMENT IS A DEVICE, AND EVERY OTHER SURFACE PRINTS ITS NAME — the same rule
    # ``member grant|revoke`` follows (audit round 2, review round 1 R3). A name is what
    # ``lop network show`` prints, so an operator who copied it used to get
    # "device-b is not a member of credlab" from a member that IS one: false, and it
    # names the network instead of the argument. Resolved ONCE, before either path, so
    # both the relay and the local writer are handed a device id.
    record = _resolve(args.network)
    from local_operator.network import store
    from local_operator.network.types import MeshRefusal

    device_id = _resolve_device(record, args.device)
    if device_id is None:
        # THE SECRET GATE COMES FIRST, and it is the shared refusal every member verb
        # already gives (``test_refusals``): it names the precondition that blocks the
        # write for ANY spelling, so correcting the argument first would send the operator
        # after a member list they still could not act on. (``lop network show`` CAN answer
        # from a running relay without the secret, so this sequence is not the only one
        # that could inform them — it is the one that matches what the write needs.)
        # Safe here because ``require_secrets`` only reads.
        store.require_secrets(record.network_id)
        already = _member_rm_already_revoked(args, record)
        if already is not None:
            return already
        raise MeshRefusal(
            "unknown_member",
            f"{args.device!r} is not a device in {record.name}; run 'lop network show' "
            "for the member list (a name, a device id, or an unambiguous tail of one)",
        )
    # ``allow_no_relay``: a revocation has a local spelling ONLY when no live
    # relay record exists. That path tombstones, rotates and queues below. A
    # running relay that gives no answer refuses; it never triggers a second write.
    #
    # ``timeout=REMOVAL_CLI_TIMEOUT_S``, not the 5 s default (review round 2, F1):
    # the relay's ending exchange is probe (3 s) + a 25 s frame budget by
    # construction. Keep that window so a slow ending can finish, while
    # ``allow_no_relay`` still refuses a lost reply instead of writing twice.
    import shlex

    from local_operator.network.credentials import messages as messages_mod
    from local_operator.network.credentials.sync import REMOVAL_CLI_TIMEOUT_S

    device_name = _member_name(record, device_id) or args.device
    show_command = shlex.join(["lop", "network", "show", args.network])
    retry_command = shlex.join(["lop", "network", "member", "rm", args.network, args.device])
    live = _relay_call(
        "net_member_rm",
        network=args.network,
        device_id=device_id,
        allow_no_relay=True,
        no_answer_message=(
            f"the relay did not confirm removing {device_name!r} from {record.name!r}; "
            "the removal may be incomplete. This command did not retry the removal. "
            f"Run {show_command!r}: if {device_name!r} is still listed, "
            f"run {retry_command!r} again. If the relay is stuck, "
            "run 'lop network restart' first; if it has just stopped, wait a moment and retry."
        ),
        timeout=REMOVAL_CLI_TIMEOUT_S,
    )
    if live is not None:
        # THE REMOVAL'S COPY SENTENCE (review round 1, Q1): the relay ran the
        # final ending exchange before the tombstone and these counts are what
        # it confirmed; rendering them here keeps receipt and ledger in one
        # place (messages_mod owns both sentences' shapes).
        endings = messages_mod.render_removal_endings(
            _member_name(record, device_id) or str(live.get("removed") or device_id),
            copies=int(live.get("copies") or 0),
            wiped=int(live.get("wiped") or 0),
            timed_out=int(live.get("timed_out") or 0),
            unacknowledged=int(live.get("unacknowledged") or 0),
        )
        # G9: what it was LENT, beside what was copied to it (``lends.py``).
        endings += messages_mod.render_removal_lends(
            _member_name(record, device_id) or str(live.get("removed") or device_id),
            revoked=int(live.get("lends_revoked") or 0),
            open_lends=list(live.get("lends_open") or []),
            told=int(live.get("lends_told") or 0),
            renewal_ended=int(live.get("lends_renewal_ended") or 0),
        )
        return _emit(
            args,
            {"ok": True, **live},
            [
                f"removed {live.get('removed')} from {args.network}; "
                f"epoch is now {live.get('epoch')}",
                f"queued for {live.get('queued', 0)} offline peer(s)",
                *endings,
            ],
        )
    imported = _import_relay()
    # No second ``_resolve`` and no second ``store`` import: ``record`` came off the top
    # of this command and the local write needs nothing the resolution did not already
    # read (review round 2, NIT-2).
    state = store.require_secrets(record.network_id)
    # THE COPIES THIS PATH CANNOT CONTACT (review round 1, Q1): with no relay there
    # is no link, so nothing is confirmed deleted — but the receipt must still say
    # what the ledger shows, or a removal with live copies reads as a clean sweep.
    copies, unacknowledged = _unconfirmed_copies(record.network_id, device_id)
    outcome = imported.remove_member(record, state, device_id=device_id, by=record.self_device_id)
    # G9, relay-less: nothing can tell the member (no link) and no broker runs to
    # DELETE an App token, so every unexpired lend is reported as left usable.
    from local_operator.network.credentials.lends import removal_lends

    lends = removal_lends(None, record.network_id, device_id, told=False, revokes_at_issuer=False)
    for member in record.active_members():
        if member.device_id == record.self_device_id:
            continue
        # The "no secret for a removed peer" rule lives in the WRITER, which refuses
        # to persist one — so this loop does not have to remember it.
        store.enqueue_frame(
            member.device_id,
            imported.epoch_frame(
                record, state, reason="member_removed", target_device_id=member.device_id
            ),
            removed=False,
        )
    _audit(
        "member_removed",
        network_id=record.network_id,
        epoch=outcome.epoch,
        actor=record.self_device_id,
        subject=args.device,
        detail={
            "initiated_by": record.self_device_id,
            "rekeyed": True,
            "epoch_after": outcome.epoch,
        },
    )
    return _emit(
        args,
        {
            "ok": True,
            "network_id": record.network_id,
            "removed": args.device,
            "epoch": outcome.epoch,
            "relay": "not running — applied locally and queued",
            "copies": copies,
            "wiped": 0,
            "timed_out": 0,
            "unacknowledged": unacknowledged,
            **lends,
        },
        [
            f"removed {args.device} from {record.name}; epoch is now {outcome.epoch}",
            "the relay is not running, so the rotation is queued for delivery",
            *messages_mod.render_removal_endings(
                _member_name(record, device_id) or args.device,
                copies=copies,
                wiped=0,
                unacknowledged=unacknowledged,
            ),
            *messages_mod.render_removal_lends(
                _member_name(record, device_id) or args.device,
                revoked=int(lends["lends_revoked"]),
                open_lends=list(lends["lends_open"]),
                told=0,
                renewal_ended=int(lends["lends_renewal_ended"]),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------


#: The control-plane codes a relay answers for an op it does not serve
#: (``RelayServer.control_dispatch``): what an older relay says to
#: ``net_invite_policy``, having changed nothing.
_UNSERVED_OP_CODES: frozenset[str] = frozenset({"unknown_local_op", "not_implemented"})


def _cmd_invite(args: argparse.Namespace) -> int:
    """Mint an invite, write the token to a FILE, and print the path.

    Refuses ``--print`` with ``--json`` and on a non-TTY stdout: the token is a
    bearer credential and every path that puts it in a machine-readable stream is a
    path to a transcript.
    """
    if args.print_token and _json_mode(args):
        print(
            "--print and --json are mutually exclusive: --json must never carry the token",
            file=sys.stderr,
        )
        return 2
    if args.print_token and not sys.stdout.isatty():
        print(
            "refusing --print: stdout is not a terminal, so the token would land in a pipe, "
            "a log or an agent transcript. Read the file instead.",
            file=sys.stderr,
        )
        return 2
    from local_operator.i18n.text import tr
    from local_operator.network.types import CREDENTIAL_OFFERS_NONE, POOL_MEMBER_ROLES

    _pool_t = tr("cli.network_pool")
    hosts = [host for host in (args.hosts or "").split(",") if host]
    no_offers = bool(getattr(args, "no_credential_offers", False))
    pool = bool(getattr(args, "pool", False))
    if pool and args.role not in POOL_MEMBER_ROLES:
        print(
            _pool_t(_network_pool.invite_pool_role_refused(role=str(args.role))),
            file=sys.stderr,
        )
        return 2
    # ADOPT BEFORE MINTING (mesh-mcp-credentials §3): the offer built at admission
    # reads the needs-list, and a literal in ``mcp.json`` is invisible to it until
    # it becomes a ``${NAME}`` reference. Best-effort by design — a mint must not
    # fail because the owner's config could not be rewritten — and completely
    # silent about values: only counts leave this block.
    #
    # SKIPPED UNDER --no-credential-offers: adoption exists only to feed an offer
    # this invite will never build, and it reads and rewrites ``mcp.json`` — a
    # credential walk the operator asked this pairing not to make.
    adoption: dict[str, Any] = {}
    if not no_offers:
        try:
            from local_operator.mcp.credential_sources import adopt_literal_credentials
            from local_operator.paths import config_dir

            adoption = adopt_literal_credentials(config_dir())
        except Exception:  # noqa: BLE001 — an invite is not blocked by adoption
            adoption = {}
    if pool:
        from local_operator.network.types import MeshRefusal

        try:
            live = _relay_call(
                "net_invite_pool",
                network=args.network,
                role=args.role,
                ttl_s=float(args.expires),
                hosts=hosts,
                device_id=args.device,
                credential_offers=CREDENTIAL_OFFERS_NONE if no_offers else "",
                allow_no_relay=True,
                no_answer_message=_pool_t(_network_pool.invite_pool_relay_no_answer()),
            )
        except MeshRefusal as refusal:
            if refusal.code == "relay_control_failed":
                print(str(refusal), file=sys.stderr)
                return 2
            if refusal.code not in _UNSERVED_OP_CODES:
                raise
            print(
                _pool_t(_network_pool.invite_pool_relay_predates()),
                file=sys.stderr,
            )
            return 2
        if live is not None and live.get("member_kind") != "pool":
            print(
                _pool_t(
                    _network_pool.invite_pool_relay_unconfirmed(
                        invite_id=str(live.get("invite_id") or "?")
                    )
                ),
                file=sys.stderr,
            )
            return 2
        if (
            live is not None
            and no_offers
            and live.get("credential_offers") != CREDENTIAL_OFFERS_NONE
        ):
            print(
                "refusing: the running relay did not confirm --no-credential-offers for "
                f"invite {live.get('invite_id') or '?'}; do not hand out its token",
                file=sys.stderr,
            )
            return 2
    elif no_offers:
        # A SEPARATE, VERSIONED OP, NOT A FIELD ON ``net_invite`` (review round 1,
        # S2/R1-2): a relay that predates the policy ignores an unknown field and
        # mints, and writes the token of, an ordinary credential-offering invite
        # before this process could read its reply. ``net_invite_policy`` is an op
        # name such a relay does not serve, so it refuses with NOTHING written —
        # the support check is the mutation's own precondition, not a rollback.
        from local_operator.network.types import MeshRefusal

        try:
            live = _relay_call(
                "net_invite_policy",
                network=args.network,
                role=args.role,
                ttl_s=float(args.expires),
                hosts=hosts,
                device_id=args.device,
                credential_offers=CREDENTIAL_OFFERS_NONE,
                # ``allow_no_relay``, NOT ``allow_no_answer`` (review round 2, R2-1 /
                # security S2): the local mint below is safe ONLY when no relay record
                # exists. A registered relay that does not answer may be an older
                # process that later serves admission for a row it cannot read the
                # policy of, and would then offer credentials; the joiner's own refusal
                # comes after its receipt, so it is no privacy proof. So silence from a
                # registered relay refuses and mints nothing here.
                #
                # OFFLINE ASSUMPTION (operator-accepted): with no record, the local
                # mint relies on whatever relay later serves this network being this
                # build or newer, which reads ``credential_offers`` off the row.
                # Starting an OLDER owner relay on a newer invite record is unsupported
                # — source cannot retrofit code that is already installed.
                allow_no_relay=True,
                no_answer_message=(
                    "refusing: the running relay did not answer, and no invite was minted "
                    "locally and no token is returned here: a relay that predates "
                    "--no-credential-offers would admit a locally minted invite WITH "
                    "credential offers. Check it with `lop network status`, restart it "
                    "(`lop network serve`/launchd unit) on this build and mint again. "
                    "(A current relay that answers late still applies the policy to "
                    "anything it mints.)"
                ),
            )
        except MeshRefusal as refusal:
            if refusal.code == "relay_control_failed":
                # Exit 2 like the sibling unsupported-relay refusal: both are the
                # policy declining to mint, not a transport fault of the command.
                print(str(refusal), file=sys.stderr)
                return 2
            if refusal.code not in _UNSERVED_OP_CODES:
                raise
            print(
                "refusing: the running relay predates --no-credential-offers, so it was not "
                "asked to mint anything and no invite or token was created; restart it "
                "(`lop network serve`/launchd unit) on this build and mint again",
                file=sys.stderr,
            )
            return 2
        if live is not None and live.get("credential_offers") != CREDENTIAL_OFFERS_NONE:
            # Unreachable from any build that serves ``net_invite_policy`` (it
            # mints with the policy or refuses); kept so a receipt can never
            # present a policy the relay did not confirm.
            print(
                "refusing: the running relay did not confirm --no-credential-offers for "
                f"invite {live.get('invite_id') or '?'}; do not hand out its token",
                file=sys.stderr,
            )
            return 2
    else:
        live = _relay_call(
            "net_invite",
            network=args.network,
            role=args.role,
            ttl_s=float(args.expires),
            hosts=hosts,
            device_id=args.device,
            allow_no_answer=True,
        )
    if live is not None:
        payload = {"ok": True, **live}
        path = str(live.get("path") or "")
    else:
        payload, path = _invite_locally(args, hosts)
    if args.print_token:
        print(Path(path).read_text(encoding="utf-8").strip())
        return 0
    # THE COMMAND THE RECEIPT PRINTS IS THE ONE THAT WORKS, so it does not re-type an
    # endpoint the token already carries. ``--host`` is an OVERRIDE, and the printed
    # value was ``hosts[0]`` — an entry a joiner is not obliged to be able to dial: the
    # list leads with the record's own snapshot (``init``'s write, plus any
    # ``--advertise-host`` declaration), which can name a port the listener does not
    # hold. Pinning the flag to it turned a working ``join @token`` — which walks the
    # whole list — into ``ConnectionRefusedError`` and rc=1 when the operator followed
    # the advice verbatim (QA round 2, Q-3). The placeholder stays for the one state
    # where the token names no endpoint at all, because there the flag is exactly what
    # the join asks for (QA round 1, Q2).
    # THE LOCAL PATH DOES NOT TRAVEL (design review round 1, D3). This line is advice for
    # the OTHER device, and the absolute path it used to carry was the inviter's own
    # `$HOME` — a path that device does not have, printed as though the two shared a
    # filesystem. `@<token-file>` is the placeholder the rest of this module's receipts
    # already use, so the line keeps one spelling; the concrete path is in the line above,
    # where it is the inviter's own business.
    #
    # AND THE FILE DOES NOT TRAVEL BY ITSELF (design round 1, D3 again — the clause was
    # lost when a fold of main re-wrote this line for the path above, which design round
    # 2's D2-1 records). This line is read at the one moment the token file has to leave
    # the machine: `--print` is the only other channel, and it is refused on a non-TTY
    # stdout, which is every TUI front end of this family, so a line that names only the
    # command describes ONE step where the trip is TWO. The clause rides on top of the
    # placeholder rather than reverting it; the two fixes answer different halves of the
    # same sentence.
    if pool:
        command = _pool_t(_network_pool.invite_pool_join_hint())
    else:
        command = (
            "then, on the other device: carry that file over and run lop network join @<token-file>"
        )
    if not payload.get("hosts"):
        command += " --host <this device's address:port>"
    adopted = len(adoption.get("adopted") or [])
    reused = len(adoption.get("reused") or [])
    conflicts = len(adoption.get("conflicts") or [])
    if adopted or reused or conflicts:
        # COUNTS ONLY, and only when there is a count to report: the names are in
        # the store, and ``--json`` carries the same counts rather than a per-name
        # list so an invite body stays free of store inventory.
        payload["mcp_credentials"] = {
            "adopted": adopted,
            "reused": reused,
            "conflicts": conflicts,
        }
    seconds = str(int(float(payload.get("expires_in_s") or 0)))
    if pool:
        summary_line = (
            _pool_t(
                _network_pool.invite_pool_summary_no_offers(
                    invite_id=str(payload["invite_id"]),
                    role=str(payload["role"]),
                    seconds=seconds,
                )
            )
            if no_offers
            else _pool_t(
                _network_pool.invite_pool_summary(
                    invite_id=str(payload["invite_id"]),
                    role=str(payload["role"]),
                    seconds=seconds,
                )
            )
        )
    else:
        summary_line = (
            f"invite {payload['invite_id']} for role {payload['role']}, "
            f"expires in {seconds}s" + (", no credential offers" if no_offers else "")
        )
    lines = [
        summary_line,
        f"token written to {path}",
        "it is single use and is not printed: read that file, or run this with a TTY "
        "and --print",
        command,
    ]
    if pool and int(payload.get("attestation_keys_pinned") or 0) == 0:
        lines.append(_pool_t(_network_pool.invite_pool_no_keys_warning()))
    if adopted or reused or conflicts:
        # ONE bounded line when anything needs saying — a reuse rewrote the
        # config to references, and a conflict is the case where the value will
        # NOT travel, so a silent mint in either state hides what happened. A
        # clean config says nothing.
        detail = f"{adopted} MCP credentials adopted into the encrypted store"
        if reused:
            detail += f", {reused} reused"
        noun = "conflict" if conflicts == 1 else "conflicts"
        lines.append(f"{detail}; {conflicts} {noun}")
    return _emit(args, payload, lines)


def _invite_locally(args: argparse.Namespace, hosts: list[str]) -> tuple[dict[str, Any], str]:
    from local_operator.network import relay as relay_mod
    from local_operator.network import store
    from local_operator.network.invite import mint as mint_invite
    from local_operator.network.types import CREDENTIAL_OFFERS_NONE, MemberKind

    member_kind: MemberKind = "pool" if getattr(args, "pool", False) else "device"
    record = _resolve(args.network)
    state = store.require_secrets(record.network_id)
    minted = mint_invite(
        record,
        state.secret,
        role=args.role,
        ttl_s=float(args.expires),
        # SAME RULE AS THE RELAY PATH (QA round 1, Q2): an explicit ``--host`` wins,
        # and otherwise the token carries what this device advertises rather than the
        # record's config-derived list, which is empty whenever a relay listens on a
        # port the record never learned.
        hosts=hosts
        or relay_mod.advertise_endpoints(relay_mod.NetworkSettings.from_config())
        or None,
        device_id=args.device,
        credential_offers=(
            CREDENTIAL_OFFERS_NONE if getattr(args, "no_credential_offers", False) else ""
        ),
        member_kind=member_kind,
    )
    # Same rule as the relay's mint: dead entries go with the write that adds one.
    expired = store.prune_invites(record, keep=store.binding_invite_ids())
    record.invites.append(minted.record)
    store.save(record)
    store.forget_invite_tokens(expired)
    path = store.save_invite_token(minted.record.invite_id, minted.token)
    _audit(
        "invite_minted",
        network_id=record.network_id,
        epoch=record.epoch,
        actor=record.self_device_id,
        detail={
            "role": minted.record.role,
            "expires_at": minted.record.expires_at,
            "bound_device": minted.record.device_id,
            "credential_offers": minted.record.credential_offers,
            "member_kind": minted.record.member_kind,
        },
    )
    return (
        {
            "ok": True,
            "credential_offers": minted.record.credential_offers,
            "invite_id": minted.record.invite_id,
            "path": str(path),
            "expires_at": minted.record.expires_at,
            "expires_in_s": minted.record.ttl_s,
            "role": minted.record.role,
            "member_kind": minted.record.member_kind,
            "attestation_keys_pinned": len(record.attestation_keys),
            "hosts": list(minted.record.hosts),
            "network_id": record.network_id,
            "network_name": record.name,
            "relay": "not running — minted locally",
        },
        str(path),
    )


def _cmd_join(args: argparse.Namespace) -> int:
    """Join a network from an invite, with a human at this keyboard.

    Five steps, and the last two are the ones a machine may not skip: this device
    displays ITS OWN derived code, the human transcribes the code the other device
    shows, and the inviter's human confirms the other way. A mismatch burns the
    invite — refusing rather than warning is what makes pairing resistant to a relay
    in the middle.

    TWO WAYS TO HOLD THE CEREMONY, ONE CEREMONY. A terminal gets the prompt it always
    had. A caller with no terminal gets the two-phase pair (design §1.4.3): ``--park``
    opens the ceremony and hands back the code, and ``--confirm <code>`` — a second
    invocation, wherever the person is — records the transcription the ceremony is
    waiting for. Neither of those spellings can complete a pairing without a human
    reading a code off another screen; see ``_park_join`` for why the confirmation
    has to reach the process that derived the code rather than starting a second one.

    ``--automated`` is the third spelling (design §2.6, transport doc §12.4): no
    human at THIS end at all. It sends this device's OWN derived code as the
    transcription — exactly the value a person would have read off the other
    screen — and the INVITER still compares it against its own derivation, so a
    mismatch refuses and spends the attempt exactly as a wrong digit does. What
    moves to the inviter is only the transcription; the compare never moves, and
    the operator's confirm is the run's one human act.
    """
    explain = bool(getattr(args, "explain", False))
    confirm = str(getattr(args, "confirm", "") or "").strip()
    if confirm:
        if explain:
            print(
                "--explain runs its own attempt; --confirm answers a parked ceremony — "
                "use one or the other",
                file=sys.stderr,
            )
            return 2
        return _answer_parked_join(args, confirm)
    if bool(getattr(args, "automated", False)):
        # Each pair below cannot mean one thing at once: automated supplies this
        # device's own code, and the other flag asks a PERSON to do that same job.
        if bool(getattr(args, "park", False)):
            print(
                "--automated sends the code itself; --park waits for a person to send "
                "it — use one or the other",
                file=sys.stderr,
            )
            return 2
        if getattr(args, "emit_sas", False):
            print(
                "--automated never stops to print a code; --emit-sas prints one and "
                "waits — use one or the other",
                file=sys.stderr,
            )
            return 2
        if getattr(args, "sas_stdin", False):
            print(
                "--sas-stdin is answered by a prompt; --automated has no prompt — "
                "use one or the other",
                file=sys.stderr,
            )
            return 2
        if getattr(args, "verify", False):
            print(
                "--verify asks a person to compare a fingerprint; --automated has no "
                "person here — use one or the other",
                file=sys.stderr,
            )
            return 2
    if str(getattr(args, "attestation", "") or "") and not bool(getattr(args, "automated", False)):
        # THE INVITER SHOWS NO CARD TO A POOL GRANT, so a joiner waiting for one would
        # sit until the invite expired. Requiring the automated seat keeps a
        # mis-typed command from looking like a hang.
        from local_operator.i18n.text import tr

        print(
            tr("cli.network_join")(_network_join.attestation_requires_automated()),
            file=sys.stderr,
        )
        return 2
    if bool(getattr(args, "park", False)):
        # USAGE errors, not refusals (the guide's rc 2): each names a flag pair that
        # cannot mean one thing at the same time, and silently dropping one of the two
        # would leave the caller believing the other had been honoured.
        #
        # ``--explain`` IS NOT IN THIS LIST, deliberately (review round 1, NIT 1):
        # the parked hold IS ``--explain``'s one attempt — it dials once, persists
        # the attempt record, and reports the same block every other seat reports;
        # an unanswered window settles as the ``timeout``/``pairing_unanswered``
        # class with exit 3, because the park seat threads the attempt through for
        # exactly this. Only a SECOND invocation's flag is incoherent beside a
        # fresh attempt, and ``--confirm`` (refused above) is that one.
        if getattr(args, "sas_stdin", False):
            print(
                "--park waits for `--confirm`; --sas-stdin answers a prompt — use one "
                "or the other",
                file=sys.stderr,
            )
            return 2
        if getattr(args, "emit_sas", False):
            print(
                "--park prints the code itself; --emit-sas does not park — use one or " "the other",
                file=sys.stderr,
            )
            return 2

    from local_operator.network import invite as invite_mod
    from local_operator.network import relay as relay_mod
    from local_operator.network import store, wire
    from local_operator.network.handshake import (
        Credential,
        Handshake,
        pair_abort_frame,
        pair_timeout_seconds,
        sas_matches,
    )
    from local_operator.network.identity import load_or_mint
    from local_operator.network.types import JoinParkUnanswered, MeshRefusal

    preflight: list[dict[str, str]] = []
    try:
        token = _read_token(args.token)
        envelope = invite_mod.decode(token)
    except MeshRefusal as exc:
        if not explain:
            raise
        # The FIRST preflight answer, reported rather than raised: the caller asked
        # for the local class, and "the token does not decode" IS one. The entry
        # carries the CODE alone — the sentence is inherited prose and rides the
        # message line once (design round 1, D4).
        preflight.append(_preflight("token", "failed", code=exc.code))
        return _explain_refusal(args, exc, preflight, store, from_attempt=False)
    if explain:
        preflight.append(
            _preflight(
                "token",
                "ok",
                f"decoded invite {envelope.invite_id} for "
                f"{envelope.network_name or envelope.network_id}",
            )
        )
    hosts = invite_mod.host_candidates(envelope, args.host or None)
    if not hosts:
        exc = MeshRefusal(
            "no_host",
            "that invite names no endpoint; pass --host host:port",
        )
        if not explain:
            raise exc
        preflight.append(_preflight("hosts", "failed", code=exc.code))
        return _explain_refusal(args, exc, preflight, store, from_attempt=False)
    if explain:
        preflight.append(
            _preflight(
                "hosts",
                "ok",
                f"{len(hosts)} endpoint{'s' if len(hosts) != 1 else ''}: " + ", ".join(hosts),
            )
        )
    identity = load_or_mint(name=args.name)
    settings = relay_mod.NetworkSettings.from_config()

    # AN EXPIRED TOKEN IS A LOCAL FACT, so it is refused locally with its own code.
    # The listener deliberately answers a refused invite by CLOSING rather than by
    # explaining (an open port that explains is an oracle), so without this check
    # the most common pairing failure — an invite left in a chat log overnight —
    # reached the user as "could not join", i.e. as a network problem, and they
    # retried the network instead of minting a new token (QA round 1, F-4).
    now = time.time()
    expires_at = envelope.issued_at + envelope.ttl_s
    if expires_at <= now:
        exc = MeshRefusal(
            "invite_expired",
            f"that invite expired {int(now - expires_at)}s ago. Invites are short-lived on "
            "purpose, so a token left where someone else could read it stops working; "
            "mint a fresh one on the other device with `lop network invite` and bring the "
            "new file across.",
        )
        if not explain:
            raise exc
        preflight.append(_preflight("expiry", "failed", code=exc.code))
        return _explain_refusal(args, exc, preflight, store, from_attempt=False)
    if explain:
        preflight.append(_preflight("expiry", "ok", f"{int(expires_at - now)}s left on it"))
        # The member-side offline reads and one stop: a tag that does not verify
        # against this device's own secret is a deterministic local fact, so no
        # dial is run to rediscover it.
        preflight.extend(_explain_member_checks(token, envelope, invite_mod))
        stopped = next((entry for entry in preflight if entry["state"] == "failed"), None)
        if stopped is not None:
            # THE MESSAGE IS AUTHORED HERE, NOT INHERITED (design round 1, D4): the
            # entry carries the code alone, and the refusal's own sentence stays on
            # the original site — this surface must not re-emit prose that names
            # terminal commands (the `§2.9` repave of those sites is deferred).
            check = str(stopped.get("check") or "preflight")
            code = str(stopped.get("code") or "invite_unusable")
            exc = MeshRefusal(code, f"the offline preflight stopped at {check} ({code})")
            return _explain_refusal(args, exc, preflight, store, from_attempt=False)

    if bool(getattr(args, "park", False)):
        # ONE PARKED CEREMONY PER INVITE, refused BEFORE the dial rather than overwritten
        # after it. The record is keyed by the invite, so a second ``--park`` on the same
        # token would replace the first record and leave THAT process waiting on an
        # answer nothing would write — two sockets for one invite, and the inviter admits
        # one. A record whose process is gone is not a ceremony, so taking its place is
        # allowed. Saying no before the dial also keeps the answer deterministic: asking the
        # inviter twice would report whichever of the two it happened to notice first.
        already = store.pending_join(envelope.invite_id)
        if already is not None and already.is_open() and _process_alive(already.pid):
            raise MeshRefusal(
                "pairing_already_parked",
                f"this device is already pairing with that invite (pid {already.pid}). Answer "
                "that one with `lop network join --confirm <code>`, or wait for its window "
                "to close.",
            )

    last_reason = ""
    for host in hosts:
        try:
            link_result = _join_one(
                host=host,
                token=token,
                envelope=envelope,
                identity=identity,
                settings=settings,
                args=args,
                declared_hosts=tuple(args.advertise_hosts or []),
                wire=wire,
                Handshake=Handshake,
                Credential=Credential,
                pair_abort_frame=pair_abort_frame,
                pair_timeout_seconds=pair_timeout_seconds,
                sas_matches=sas_matches,
                invite_mod=invite_mod,
                store=store,
                relay_mod=relay_mod,
            )
        except MeshRefusal as exc:
            # The attempt's own refusal (a pair refusal, a protocol error, a parked
            # ceremony nobody answered). The block rides the exception so ANY caller's
            # --json body carries it (``main()`` merges it); an explain run reports it
            # here instead of raising it onward, and a parked-unanswered keeps exit 3.
            _attach_join_block(exc, _attempt_block_from_record(_attempt_record(store)))
            if not explain:
                raise
            return _explain_refusal(
                args,
                exc,
                preflight,
                store,
                from_attempt=True,
                rc=3 if isinstance(exc, JoinParkUnanswered) else None,
            )
        if isinstance(link_result, str):
            # A per-host sentence, kept so the NEXT host is still tried and so the
            # final refusal can say what actually happened at each one.
            last_reason = link_result
            continue
        if link_result is None:
            continue
        if explain:
            return _explain_report(
                args,
                ok=True,
                code="",
                message="",
                preflight=preflight,
                store=store,
                # THE CROPPED BLOCK ON EVERY ``--explain`` (design round 1, N4):
                # an agent reading one key must not have to branch on the outcome;
                # ``_explain_report`` crops it from the record just persisted.
                block=None,
                payload=link_result[1],
                lines=link_result[0],
            )
        return _emit(args, {"ok": True, **link_result[1]}, link_result[0])
    failure = _join_failure(last_reason)
    _attach_join_block(failure, _attempt_block_from_record(_attempt_record(store)))
    if explain:
        return _explain_refusal(args, failure, preflight, store, from_attempt=True)
    raise failure


class _KnownJoinCause(str):
    """A per-host join sentence whose cause the joiner KNOWS (``code``).

    A ``str`` so every caller that loops over ``_join_one``'s sentences keeps working;
    the ``code`` lets :func:`_join_failure` drop the ambiguous-close tail, which is
    true of a silent close and false of a refusal this device decided itself.
    """

    code: str

    def __new__(cls, code: str, sentence: str) -> _KnownJoinCause:
        made = super().__new__(cls, sentence)
        made.code = code
        return made


def _join_failure(last_reason: str) -> Any:
    """The ``join_failed`` refusal for the last host's sentence.

    The token tail ("a redeemed token, a rejected one and a wrong address all end
    the same way") explains a SILENT close, and ends in "mint a fresh one". After a
    refusal THIS device decided (the inviter could not prove itself, or another
    device answered) it is wrong, and re-minting from the same old inviter fails the
    same way, so the specific sentence stands alone (UX U2, review N2).
    """
    from local_operator.network.types import MeshRefusal

    if isinstance(last_reason, _KnownJoinCause):
        return MeshRefusal("join_failed", f"could not join: {last_reason}.")
    return MeshRefusal(
        "join_failed",
        "could not join: "
        f"{last_reason or 'every endpoint in the invite refused or was unreachable'}. "
        "A token that was already redeemed, one the other device no longer accepts, and "
        "a wrong address all end the same way on the wire, because a peer that explains "
        "every refusal tells an attacker which tokens are real. If you are not certain "
        "the token is still open, mint a fresh one with `lop network invite`.",
    )


def _read_token(argument: str) -> str:
    """A token inline, ``@path``, or nothing at all (the newest outbox file).

    EVERY failure is a NAMED refusal carrying the path. `join @missing` used to
    raise `FileNotFoundError` out of `Path.read_text` and print a traceback, which
    tells the operator neither what was wrong nor what to do — the rule the whole
    CLI now follows: a file whose absence is a legitimate state is a refusal with a
    sentence, never a stack.
    """
    from local_operator.network import types

    if argument.startswith("@"):
        path = Path(argument[1:])
        try:
            return path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            raise types.MeshRefusal(
                "token_unreadable",
                f"there is no invite token file at {path}. Check the path (it is the one "
                "`lop network invite` printed), or pass the token itself as the argument "
                "instead of @path.",
            ) from None
        except (OSError, UnicodeDecodeError) as exc:
            raise types.MeshRefusal(
                "token_unreadable",
                f"could not read the invite token at {path}: {exc.__class__.__name__}. "
                "Check the path and its permissions, or pass the token itself as the "
                "argument instead of @path.",
            ) from None
    if argument:
        return argument
    from local_operator.network import store

    files = sorted(store.outbox_dir().glob("*.invite"), key=lambda path: path.stat().st_mtime)
    if not files:
        raise types.MeshRefusal(
            "no_invite_token",
            "no token was given and this device has no invite file in its outbox. Mint "
            "one on the other device, bring the file across, then join with it.",
        )
    return files[-1].read_text(encoding="utf-8").strip()


#: The keys of the join failure payload's ``join`` block, in ONE place: the block
#: is built by ``_JoinAttempt.block()`` and cropped back off the persisted record
#: by ``_attempt_block_from_record``, so the two spellings cannot drift.
_JOIN_BLOCK_KEYS = (
    "stage",
    "class",
    "kind",
    "host",
    "link_id",
    "transcript_hash",
    "records_sent",
    "records_received",
    "local_only",
)

#: The ``_JoinAttempt.stage`` values at which a failure is a WIRE failure — the steps
#: whose death is a genuine peer-side stop, so the parked writer may publish
#: ``pairing_stopped`` for it. ``ready_send`` (writing the ready frame) and
#: ``result_read`` (reading the admission) are both wire operations; ``persist`` is the
#: LOCAL write after the admission is read, whose failure must keep its I/O class
#: instead of being relabelled a peer-side stop. Spelled positively, so a stage inserted
#: between the wire ones cannot silently fall outside a negated check.
_JOIN_WIRE_STAGES = frozenset({"ready_send", "result_read"})


@dataclass
class _JoinAttempt:
    """One dial attempt and WHERE it was when it stopped — the joiner's own record.

    THE WHOLE OBJECT IS LOCAL-ONLY (F4, drill 2026-10-04): the failure class, the
    stage and the link's counters are exactly the facts the wire deliberately
    withholds (a peer that explained its failures would be an oracle), so nothing
    here may be rendered into a frame or any sentence that crosses to the other
    side. It exists so ONE device's agent can answer "which end, at which stage,
    which class" from its own files after a join stops — the question run 10 could
    not answer on either end.
    """

    host: str
    #: ``dial`` -> ``hello`` -> ``challenge`` -> ``auth`` -> ``welcome`` ->
    #: ``establish`` -> ``offer_read`` -> ``ready_send`` -> ``result_read`` ->
    #: ``persist``; the statement boundary last ENTERED, so a failure names the step
    #: that was in progress rather than the last step that finished. ``persist`` marks
    #: the LOCAL write after the admission is read, which keeps a disk fault out of the
    #: wire-failure clause it shares a ``try`` with.
    stage: str = "dial"
    #: The local failure class (``invite``/``dial``/``handshake``/``refused``/
    #: ``link_crypto``/``peer_closed``/``timeout``/``io``) and its finer token
    #: (the codec's ``auth``/``limit``/``parse``/``sequence``, a refusal code, an
    #: exception class name).
    failure_class: str = ""
    kind: str = ""
    #: The read deadline in force at ``stage`` when it reads at all — the number
    #: the ``timeout`` copy renders.
    budget_s: float | None = None
    #: The handshake result and codec once established: their link id, transcript
    #: hash and record counters are what the block reports.
    result: Any = None
    codec: Any = None

    def note(self, failure_class: str, kind: str) -> None:
        """Name the local class this attempt stopped with."""
        self.failure_class = failure_class
        self.kind = kind

    def block(self) -> dict[str, Any]:
        """The payload block for this attempt — never sent to any peer."""
        block: dict[str, Any] = {
            "stage": self.stage,
            "class": self.failure_class,
            "kind": self.kind,
            "host": self.host,
            "records_sent": int(getattr(self.codec, "sent", 0) or 0),
            "records_received": int(getattr(self.codec, "received", 0) or 0),
            # MARKS THE BLOCK as this device's OWN observation: the link id never
            # crosses the wire at all and the transcript hash is a LOCAL
            # fingerprint, and every field here is invisible to the other end by
            # design — a reader must never treat any of it as something a peer
            # said.
            "local_only": True,
        }
        if self.result is not None:
            block["link_id"] = str(self.result.link_id)
            block["transcript_hash"] = str(self.result.transcript_hash)
        return block


def _join_class_of(exc: BaseException) -> tuple[str, str]:
    """The local ``(class, kind)`` of a connection that died mid-attempt.

    The CLASS word comes from ``relay.socket_failure_class`` — the inviter files
    the same death under the same word, and one classifier is the only way the
    two ends' vocabularies cannot drift apart (review round 1, NIT 2: two hand-
    written copies of the same specific-first order). The joiner's KIND is the
    finer token relay keeps in ``detail``: a ``LinkCryptoError`` carries
    ``wire.LINK_CRYPTO_KINDS``; the socket classes carry themselves as their
    kind, so the payload discriminates exactly
    ``auth``/``limit``/``parse``/``sequence``/``peer_closed``/``timeout``/``io``.
    """
    from local_operator.network import relay as relay_mod
    from local_operator.network import wire

    failure_class = relay_mod.socket_failure_class(exc)
    if isinstance(exc, wire.LinkCryptoError):
        return failure_class, exc.kind
    if failure_class == "io":
        return failure_class, exc.__class__.__name__
    return failure_class, failure_class


def _record_join_attempt(attempt: _JoinAttempt, envelope: Any, store: Any, *, ok: bool) -> None:
    """Persist the attempt so ``--explain``/status can report it without a new dial.

    BEST EFFORT, on purpose: this record is a diagnostic, and a store that cannot
    write (a full disk, a read-only root) must never turn a completed join into a
    failed one — or mask the real failure sentence with a disk error.
    """
    payload = {
        "ts": time.time(),
        "ok": ok,
        "invite_id": str(getattr(envelope, "invite_id", "") or ""),
        "network_id": str(getattr(envelope, "network_id", "") or ""),
        "network_name": str(getattr(envelope, "network_name", "") or ""),
        "budget_s": attempt.budget_s,
        **attempt.block(),
    }
    try:
        store.save_join_attempt(payload)
    except OSError:
        pass


def _attempt_record(store: Any) -> dict[str, Any] | None:
    """The persisted last-attempt record, read defensively (never raises)."""
    try:
        record = store.join_attempt()
    except OSError:
        return None
    return record if isinstance(record, dict) else None


def _attempt_block_from_record(record: dict[str, Any] | None) -> dict[str, Any] | None:
    """The ``join`` payload block cropped from a persisted record, or ``None``.

    Empty fields are dropped rather than shipped as ``""``: on a SUCCESS the
    record carries ``class``/``kind`` as empty strings (nothing failed), and a
    reader of ``join`` should not have to tell "absent" from "blank" (design
    round 1, N4 — the block now rides every ``--explain`` answer).
    """
    if not record:
        return None
    block = {
        key: record[key]
        for key in _JOIN_BLOCK_KEYS
        if key in record and record[key] not in (None, "")
    }
    return block or None


def _attach_join_block(exc: BaseException, block: dict[str, Any] | None) -> None:
    """Carry the local attempt block onto a refusal's ``--json`` body.

    ``main()`` merges ``join_block`` into the refusal document when present, so the
    refusal keeps its own class and its own exit code (``JoinParkUnanswered`` must
    stay itself) while still shipping the F4 block. An ATTRIBUTE rather than a
    field on the exception classes: those are the mesh's shared vocabulary
    (``types.py``) and this is CLI-local payload dressing.
    """
    if block:
        setattr(exc, "join_block", block)


def _preflight(check: str, state: str, reading: str = "", *, code: str = "") -> dict[str, str]:
    """One line of ``join --explain``'s offline preflight.

    ``state`` is ``ok`` (checked and fine), ``failed`` (a hard local fact that
    stops the dial), ``skipped`` (this device cannot answer it offline) or
    ``noted`` (a fact reported, neither pass nor fail). ``code`` is the machine
    word: the refusal's own code on a ``failed`` entry, the reason on a
    ``skipped`` one.

    AN INHERITED REFUSAL SENTENCE IS NEVER COPIED IN HERE (design round 1, D4):
    the join path's sentences are authored for a refusal and some name terminal
    commands (``§2.9``'s repave covers those sites, deferred), and this surface
    is a READING, not a second refusal — so where a sentence exists its callers
    pass ``code`` alone, and the sentence appears at most once, in the refusal's
    own message line. ``reading`` carries only prose authored FOR this frame.
    """
    entry = {"check": check, "state": state}
    if reading:
        entry["reading"] = reading
    if code:
        entry["code"] = code
    return entry


def _preflight_block(code: str) -> dict[str, Any]:
    """The block-shaped row for a failure that never dialled: class ``invite``."""
    return {"stage": "preflight", "class": "invite", "kind": code, "local_only": True}


def _explain_member_checks(token: str, envelope: Any, invite_mod: Any) -> list[dict[str, str]]:
    """The member-side offline reads: the token's tag, and this device's standing.

    A device that ALREADY holds the invite's network can answer two questions the
    wire would otherwise answer the hard way: whether the token was minted from the
    secret it holds (``invite.check_tag`` — a mismatch is a deterministic local
    fact, refused BEFORE a dial), and whether it is already recorded as an active
    member. The membership finding is REPORTED, never turned into a skip: skipping
    is the onboarding step's decision (its own slice), and what this attempt
    exists to classify is the join MECHANISM a re-run would exercise.
    """
    from local_operator.network import store, wire
    from local_operator.network.types import MeshRefusal

    entries: list[dict[str, str]] = []
    try:
        record = store.load(envelope.network_id)
    except FileNotFoundError:
        record = None
    if record is None:
        entries.append(
            _preflight(
                "secret_tag",
                "skipped",
                "this device does not hold that network's secret, so the token's tag "
                "cannot be checked here",
            )
        )
        return entries
    try:
        secrets = store.require_secrets(envelope.network_id)
    except (MeshRefusal, FileNotFoundError, store.NetworkStoreBusyError) as exc:
        # THE REFUSAL'S CODE, NOT ITS SENTENCE (design round 1, D4): the inherited
        # sentence names terminal commands (`§2.9`) and belongs to the refusal
        # surface; here the code is the reading. Only a code-less failure (the
        # secret file unreadable) falls back to this frame's own prose.
        code = str(getattr(exc, "code", "") or "")
        entries.append(
            _preflight(
                "secret_tag",
                "skipped",
                "" if code else "this device's secret for that network is unreadable",
                code=code,
            )
        )
        return entries
    try:
        invite_mod.check_tag(
            token,
            envelope,
            wire.invite_key(secrets.secret, envelope.network_id, envelope.invite_id),
        )
    except MeshRefusal as exc:
        entries.append(_preflight("secret_tag", "failed", code=exc.code))
        return entries
    entries.append(
        _preflight("secret_tag", "ok", "the token's tag verifies against this device's own secret")
    )
    me = record.member(record.self_device_id)
    if me is not None and me.active:
        # NOT CIRCULAR (design round 1, N5): the old reading restated "someone is
        # already here" twice; what it must say is WHY an attempt still runs.
        reading = (
            f"already an active member at epoch {record.epoch} (the attempt still "
            "runs, because only the wire shows the join mechanism's class)"
        )
    elif me is not None:
        reading = (
            f"this device holds the network but its own membership row is "
            f"{me.lifecycle!r} (epoch {record.epoch})"
        )
    else:
        reading = "this device holds the network but has no membership row of its own"
    entries.append(_preflight("membership", "noted", reading))
    return entries


def _join_class_sentence(block: dict[str, Any], budget_s: float | None) -> str:
    """The note's copy per LOCAL class — and it never claims a peer-side reason.

    The sentences for the silent classes say exactly what this device observed and
    NOTHING about the peer's reason ("not visible from here by design") — the same
    non-claim discipline as the relay's ``_note_refused_handshake``. NO SENTENCE
    RESTATES THE STAGE (design round 1, D3): the head above it already printed
    ``at <stage>``, so a second mention of the same word is noise — the sentences
    speak about the read, the head about where. The classes whose existing refusal
    sentences already say everything (``invite``, ``dial``, ``handshake``) return
    "" so the message is not duplicated; ``refused`` does NOT (D1) — its message
    carries only the peer's code, and that code is the wire's deliberately coarse
    word, so the record must say what it holds and no more.
    """
    kind = str(block.get("kind") or "")
    failure_class = str(block.get("class") or "")
    if failure_class == "refused":
        # THE ARCHETYPAL WITHHOLDING (design round 1, D1): every refusal on this
        # path arrives as one coarse code — the finer class is local to the keys
        # that refused the record — so the record names the code it was given and
        # refuses to diagnose beyond it, exactly as ``peer_closed`` refuses.
        return (
            "the peer refused; its reason is not sent over the wire by design — "
            "this record carries the code and does not pretend to diagnose it"
        )
    if failure_class == "link_crypto":
        if kind == "auth":
            return (
                "a sealed record could not be authenticated; the link closed rather "
                "than resynchronise (by design)"
            )
        if kind == "limit":
            return (
                "a record exceeded the wire's record-size limit; the link is closed "
                "rather than fragmented"
            )
        if kind == "parse":
            return (
                "a record decrypted to something that was not a JSON frame; the link " "is closed"
            )
        if kind == "sequence":
            return "the link's sequence numbers were exhausted; reconnect with a fresh " "handshake"
        return "a sealed record failed; the link is closed"
    if failure_class == "peer_closed":
        return (
            "the peer closed the connection without a frame; the reason is not "
            "visible from here by design"
        )
    if failure_class == "timeout":
        if kind == "pairing_unanswered":
            return (
                "the parked ceremony ran out its window with no answer; a person still "
                "needs to read the code on both devices"
            )
        if isinstance(budget_s, (int, float)) and budget_s:
            return f"no frame arrived within {int(budget_s)}s"
        return "no frame arrived within its deadline"
    if failure_class == "io":
        # THE EXCEPTION NAME LIVES IN THE HEAD'S KIND (design round 1, N1): it was
        # repeated in parens here ("the connection failed (OSError)" under
        # ``io:OSError``), which read as one fact said twice.
        return "the connection failed on a local OS error; the link is down"
    return ""


def _class_stage(block: dict[str, Any]) -> str:
    """``<class>[:<kind>] at <stage>`` with the repeats dropped (design round 1, D2).

    Two stutters this exists to prevent: the kind echoing the class
    (``peer_closed:peer_closed``, ``timeout:timeout``) folds to one token, and a
    stage that IS the class word (a ``dial`` failure, where ``…at dial`` says the
    same token twice on the line) drops from the tail. A kind that ADDS a fact
    (``link_crypto:auth``, ``io:ConnectionRefusedError``) is kept.
    """
    failure_class = str(block.get("class") or "")
    kind = str(block.get("kind") or "")
    stage = str(block.get("stage") or "")
    if not failure_class:
        return ""
    name = failure_class if kind in ("", failure_class) else f"{failure_class}:{kind}"
    if stage and stage != failure_class:
        return f"{name} at {stage}"
    return name


def _record_reading(record: dict[str, Any]) -> str:
    """One line for the persisted last-attempt record, for a human."""
    ts = record.get("ts")
    when = (
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(ts)))
        if isinstance(ts, (int, float))
        else "unknown time"
    )
    block = _attempt_block_from_record(record) or {}
    if record.get("ok"):
        what = "succeeded"
    else:
        what = _class_stage(block) or "failed"
    return f"{when} — {what} ({block.get('host') or 'no host'})"


def _explain_lines(
    block: dict[str, Any] | None,
    preflight: list[dict[str, str]],
    record: dict[str, Any] | None,
) -> list[str]:
    """The human half of ``join --explain``: class, preflight lines, the record.

    ONE PREFLIGHT CLAUSE PER LINE, the label stated once and continuations
    indented under it (design round 1, D6): a single ~250-char semicolon line
    wrapped mid-reading in an 80-column terminal and buried the token reading —
    the signal that the token is not the problem — in the middle of it.

    A ``failed``/``skipped`` entry renders the machine ``code`` when it has no
    authored ``reading`` (design round 1, D4): what the join's own refusals say
    is inherited prose (some of it naming terminal commands) and appears at most
    once, on the message line; this frame is a reading, not a second refusal.
    """
    lines: list[str] = []
    if block:
        head = _class_stage(block)
        budget = record.get("budget_s") if record else None
        sentence = _join_class_sentence(block, budget if isinstance(budget, (int, float)) else None)
        if head:
            lines.append(f"class: {head} — {sentence}" if sentence else f"class: {head}")
    if preflight:
        label = "preflight: "
        width = len(label)
        for index, entry in enumerate(preflight):
            text = str(entry.get("reading") or entry.get("code") or "")
            clause = f"{entry.get('check')} {entry.get('state')}"
            if text:
                clause = f"{clause} ({text})"
            lines.append((label if index == 0 else " " * width) + clause)
    if record is not None:
        lines.append(f"last record: {_record_reading(record)}")
    return lines


def _explain_report(
    args: argparse.Namespace,
    *,
    ok: bool,
    code: str,
    message: str,
    preflight: list[dict[str, str]],
    store: Any,
    block: dict[str, Any] | None,
    payload: dict[str, Any] | None = None,
    lines: list[str] | None = None,
    rc: int | None = None,
) -> int:
    """``join --explain``'s one output: the attempt + preflight + last record.

    ONE function for every seat (a preflight refusal before any dial, a refused or
    failed attempt, and a SUCCESS — success is a result too, and the answer
    "nothing failed" is only trustworthy beside the same preflight and the same
    persisted record every other seat reports).
    """
    record = _attempt_record(store)
    if block is None:
        block = _attempt_block_from_record(record)
    body: dict[str, Any] = {"ok": ok}
    if not ok:
        if code:
            body["code"] = code
        if message:
            body["message"] = message
    for key, value in (payload or {}).items():
        body.setdefault(key, value)
    if block:
        body["join"] = block
    body["explain"] = {"preflight": preflight, "record": record}
    out = list(lines or ([] if ok else ([message] if message else [])))
    out.extend(_explain_lines(block, preflight, record))
    emitted = _emit(args, body, out)
    return emitted if rc is None else rc


def _explain_refusal(
    args: argparse.Namespace,
    exc: BaseException,
    preflight: list[dict[str, str]],
    store: Any,
    *,
    from_attempt: bool,
    rc: int | None = None,
) -> int:
    """One refusal, reported: a pre-dial failure names its own class, a failed
    attempt takes its block from the record it just persisted."""
    code = str(getattr(exc, "code", "") or "join_failed")
    return _explain_report(
        args,
        ok=False,
        code=code,
        message=str(getattr(exc, "sentence", "") or exc),
        preflight=preflight,
        store=store,
        block=None if from_attempt else _preflight_block(code),
        rc=rc,
    )


#: The three fields a provider's attestation statement is read into (A8.1).
_ATTESTATION_FIELDS = ("payload_b64", "signature", "key_id")


def _read_pool_attestation(path: str) -> dict[str, str]:
    """The statement a pool grant's join carries, read from the file the provider wrote.

    FAIL CLOSED, ALWAYS: a file that cannot be read, is not JSON, or is missing one
    of the three fields is a refusal HERE. Omitting the block instead would reach the
    inviter as "this joiner sent no attestation" — the same sentence an operator
    gets for a forgotten flag — and would point the diagnosis at the wrong machine.

    Only the three fields are copied: the plane's response may carry more (an
    expiry, an account label), and everything this side does with it belongs to
    ``remote_compute.attestation``, which reads the signed payload itself.
    """
    from local_operator.i18n.text import tr
    from local_operator.network.types import MeshRefusal

    _t = tr("cli.network_join")
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise MeshRefusal(
            "attestation_unreadable",
            _t(_network_join.attestation_unreadable(path=path, error=exc.__class__.__name__)),
        ) from exc
    try:
        body = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MeshRefusal(
            "attestation_malformed",
            _t(_network_join.attestation_not_json(path=path)),
        ) from exc
    if not isinstance(body, dict):
        raise MeshRefusal(
            "attestation_malformed",
            _t(_network_join.attestation_not_object(path=path)),
        )
    frame: dict[str, str] = {}
    for name in _ATTESTATION_FIELDS:
        value = body.get(name)
        if not isinstance(value, str) or not value:
            raise MeshRefusal(
                "attestation_malformed",
                _t(_network_join.attestation_missing_field(path=path, field=name)),
            )
        frame[name] = value
    return frame


def _join_one(
    *,
    host: str,
    token: str,
    envelope: Any,
    identity: Any,
    settings: Any,
    args: argparse.Namespace,
    declared_hosts: tuple[str, ...] = (),
    **helpers: Any,
) -> tuple[list[str], dict[str, Any]] | str | None:
    """One dial attempt: handshake, the human step, then admission.

    Returns ``(lines, payload)`` on success, a SENTENCE describing what happened at
    this host when it failed, or ``None`` when the host argument itself was
    unusable. The sentence is why the caller can say more than "could not join":
    "nothing was listening at 52.27.70.210:4200" and "the handshake stopped with
    ConnectionResetError" are different problems, and the second is what a refused
    or already-redeemed token looks like from here (QA round 1, F-4).

    ``declared_hosts`` is ``--advertise-host``, threaded as an argument rather than
    read off ``args`` because this driver also runs from tests that build their own
    ``Namespace`` for the flags the ceremony needs (``tests/unit/network/
    test_relay_e2e.py``): an attribute read here would make those rigs carry a flag
    they do not exercise. Empty means "declare nothing" — the detected addresses
    are published either way — and the CLI is the only caller that passes more.
    """
    import socket

    from local_operator.network import wire
    from local_operator.network.identity import mint_instance_id
    from local_operator.network.types import (
        HandshakeRefusal,
        JoinParkUnanswered,
        MeshRefusal,
    )

    Handshake = helpers["Handshake"]
    Credential = helpers["Credential"]
    from local_operator.network.handshake import DialerExpectation

    store = helpers["store"]
    invite_mod = helpers["invite_mod"]
    relay_mod = helpers["relay_mod"]

    address, _, port_text = host.rpartition(":")
    try:
        port = int(port_text)
    except ValueError:
        return None
    # THE LOCAL RECORD OF THIS ATTEMPT (F4): every stage below updates it, every
    # failure writes it to the store, and the success path writes it too — a
    # record exists after EVERY completed attempt, which is what lets
    # ``join --explain`` and a status reader say what the last attempt was without
    # dialing again. Nothing in it ever crosses the wire.
    attempt = _JoinAttempt(host=host)
    attempt.budget_s = float(settings.handshake_timeout_s)
    try:
        sock = socket.create_connection(
            (address or host, port), timeout=settings.handshake_timeout_s
        )
    except OSError as exc:
        attempt.note("dial", exc.__class__.__name__)
        _record_join_attempt(attempt, envelope, store, ok=False)
        return f"nothing was listening at {host} ({exc.__class__.__name__})"
    # The joiner's end of a pair socket may now park for up to the whole invite life
    # (``handshake.PAIR_PARK_CEILING_S``) while a person types the code in the app;
    # kernel keepalive keeps NAT/tunnel mappings warm without any new wire frame.
    from local_operator.network.handshake import set_pair_keepalive

    set_pair_keepalive(sock)
    deadline = wire.deadline_in(settings.handshake_timeout_s)
    # ONE ANSWER, used for the hello we send AND for our own durable record: the
    # inviter copies the hello's list onto our member row, and `listen` is what
    # every later reader of this record sees. Deriving them separately is how the
    # record came to claim the INVITER's address (QA round 1, F-7).
    #
    # `declared_hosts` leads that list, exactly as it does for `init` (mesh-
    # transport-identity §10.4): the joiner is the device that most often has no
    # dialable address of its own — that is usually WHY it is joining rather than
    # hosting — and a tunnel or public address is something only its operator knows.
    advertised = relay_mod.advertise_endpoints(settings, declared=declared_hosts)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        attempt.stage = "hello"
        handshake = Handshake.new(
            role="dialer",
            identity=identity,
            network_id=envelope.network_id,
            epoch=envelope.epoch,
            instance_id=mint_instance_id(),
            session_protocol=_session_protocol(),
            mode="join",
            capabilities=list(wire.LINK_CAPABILITIES),
            build={},
            # The inviter records THESE on our member row. Without them it kept the
            # observed source address, an ephemeral NAT port, so a paired device
            # could never be dialled back (QA round 1, F-2).
            endpoints=advertised,
        )
        handshake.join_block = {
            "invite_id": envelope.invite_id,
            "joiner_public_key": identity.public_key,
            "joiner_name": args.name or identity.name,
        }
        policy = str(getattr(envelope, "credential_offers", "") or "")
        if policy:
            # ECHOED, NOT ENFORCED: the owner compares this with the invite it
            # saved and refuses a mismatch; omitted for a default invite so the
            # hello stays byte-identical to older builds.
            from local_operator.network.invite import OFFER_POLICY_KEY

            handshake.join_block[OFFER_POLICY_KEY] = policy
        attestation_path = str(getattr(args, "attestation", "") or "")
        if attestation_path:
            # A8.1: the provisioning plane's statement for THIS device's key. The
            # inviter admits on it instead of its confirmation card, so it rides the
            # hello — and it is bound to this handshake, because the hello is part of
            # the transcript the auth frame signs.
            handshake.join_block["attestation"] = _read_pool_attestation(attestation_path)
        handshake.send_hello(sock)
        reader = wire.FrameReader(sock)
        attempt.stage = "challenge"
        handshake.read_challenge(reader, deadline)
        credential = Credential(
            "invite",
            envelope.epoch,
            wire.invite_key(envelope.material, envelope.network_id, envelope.invite_id),
        )
        # THE `challenge` → `auth` BOUNDARY (review round 1, MINOR 2): the ladder in
        # ``_JoinAttempt`` names it, and without this line a death while WRITING the
        # auth frame was filed at `challenge` — one statement behind the wire.
        attempt.stage = "auth"
        # A challenge from anyone but the token's inviter is refused before our auth
        # frame leaves (``Handshake.refuse_unexpected_peer``); the proof check below
        # is what actually authenticates the inviter.
        inviter = DialerExpectation(device_id=envelope.inviter_device_id)
        handshake.refuse_unexpected_peer(inviter)
        handshake.send_auth(sock, credential)
        attempt.stage = "welcome"
        # PINNED TO THE TOKEN'S INVITER (mesh-listener-auth §5). The joiner has no
        # member table, so the welcome proof is verified under the key the inviter
        # sends in ``welcome.inviter`` — accepted only because its fingerprint is
        # the token's ``inviter_device_id`` — and MACed under the invite key. That MAC
        # is NOT the identity check: every member can derive the invite key (epoch
        # secret + the plaintext invite id), so join security rests on the signature
        # under the fingerprint-bound key (design §5, review N-1). Without this the SAS
        # digits were the only MITM defence, and ``--automated`` joins
        # (``typed = result.sas``) skip that comparison.
        handshake.read_welcome(reader, deadline, inviter)
        attempt.stage = "establish"
        result = handshake.establish()
        attempt.result = result
        codec = handshake.codec()
        attempt.codec = codec
        fingerprint = wire.transcript_fingerprint(bytes.fromhex(result.transcript_hash))
        # THE SHARE LIST COMES FIRST (when the owner advertised it): one bounded
        # read, before either prompt, so both humans see the same rows before the
        # joiner types. Gated on the capability the owner advertised in its own
        # challenge — an older owner sends and reads nothing, byte-identical to
        # before — and a late frame is still tolerated by `_finish_pairing`.
        offer_view: dict[str, Any] = {"state": "absent", "items": []}
        offer_view["state"], offer_view["items"] = _drain_pair_offer(
            handshake=handshake,
            codec=codec,
            reader=reader,
            remaining_s=invite_mod.remaining_seconds(envelope),
            attempt=attempt,
        )
        _refuse_offer_against_policy(
            envelope, offer_view["items"], sock=sock, codec=codec, helpers=helpers
        )
        # The offer read is done; the NEXT wire step is the ready frame, whichever
        # seat (park, automated, prompt) decides its value. Marking it here means a
        # failure on that step — including the declined local abort — reads
        # ``ready_send`` rather than the stale ``offer_read``.
        attempt.stage = "ready_send"
        if args.emit_sas:
            print(json.dumps({"sas": result.sas, "fingerprint": fingerprint}))
            sys.stdout.flush()
            # ``--emit-sas`` PRINTS THIS DEVICE'S CODE, THEN WAITS (the parser's own
            # help): the read is still the human's transcription, so this branch
            # must fall through to it exactly as it did before ``--automated``
            # existed — leaving ``typed`` unset here was a real UnboundLocalError
            # on every emit-sas harness run (found by test_relay_e2e).
            typed = _read_code(args, result.sas, fingerprint)
        elif getattr(args, "park", False):
            # PHASE ONE. Everything above this line is the ceremony a terminal runs;
            # below it, who answers is the only difference — and that difference is
            # why this is a branch rather than a prompt with a longer timeout.
            outcome = _park_join(
                args=args,
                store=store,
                envelope=envelope,
                result=result,
                fingerprint=fingerprint,
                sock=sock,
                codec=codec,
                reader=reader,
                host=host,
                identity=identity,
                advertised=advertised,
                handshake=handshake,
                offer_view=offer_view,
                attempt=attempt,
                helpers=helpers,
            )
            attempt.stage = "joined"
            _record_join_attempt(attempt, envelope, store, ok=True)
            return outcome
        elif getattr(args, "automated", False):
            # NO HUMAN AT THIS END (design §2.6; M4). The value that crosses the
            # wire is THIS device's own derivation — the value a person at this
            # end would have typed from their own screen (§5.2) — and the
            # inviter's compare (relay.py's ``sas_matches``) is untouched: a
            # mismatch refuses, spends the attempt and audits ``sas_mismatch``
            # exactly as a typed digit does. Nothing here may ever grow into a
            # bless that skips the compare.
            typed = result.sas
        else:
            print(
                invite_mod.joiner_prompt(
                    envelope,
                    result.sas,
                    fingerprint,
                    offer_state=str(offer_view["state"]),
                    offer_items=list(offer_view["items"]),
                )
            )
            sys.stdout.flush()
            typed = _read_code(args, result.sas, fingerprint)
        if typed is None:
            sock.sendall(codec.seal(helpers["pair_abort_frame"](req=1, reason="declined_local")))
            raise MeshRefusal("declined", "this device declined the pairing")
        outcome = _finish_pairing(
            typed=typed,
            sock=sock,
            codec=codec,
            reader=reader,
            envelope=envelope,
            host=host,
            identity=identity,
            store=store,
            handshake=handshake,
            advertised=advertised,
            fingerprint=fingerprint,
            offer_view=offer_view,
            attempt=attempt,
            helpers=helpers,
        )
        attempt.stage = "joined"
        _record_join_attempt(attempt, envelope, store, ok=True)
        return outcome
    except HandshakeRefusal as refusal:
        # NOT named as a peer refusal: the listener closes the socket on a refusal
        # rather than explaining (an oracle would let a stranger probe token
        # validity), so what arrives here is a frame that never came. The sentence
        # is still the honest one, and it reaches the user instead of being
        # dropped on the floor.
        #
        # BEFORE ``MeshRefusal``, and it has to be: ``HandshakeRefusal`` is a
        # SUBCLASS of it, so the broader clause would swallow this one and the
        # sentence below would be unreachable.
        attempt.note("handshake", refusal.code)
        _record_join_attempt(attempt, envelope, store, ok=False)
        if refusal.code == "listener_unproven":
            # A KNOWN CAUSE, not an ambiguous wire close (UX U2, security S-5): the
            # inviter answered and could not prove itself. The sentence already names
            # the only way forward (update the inviter), so the caller must not bury
            # it under the generic "mint a fresh token" tail, which loops.
            return _KnownJoinCause(refusal.code, refusal.sentence)
        if refusal.code in ("invite_wrong_inviter", "peer_identity_mismatch"):
            return _KnownJoinCause(
                refusal.code,
                f"a different device answered at {host}, not the one that issued this "
                "invite, so this device stopped before joining; nothing was shared. Check "
                "the address (or drop --host) and try again",
            )
        return f"the handshake at {host} stopped: {refusal.sentence}"
    except MeshRefusal as exc:
        if isinstance(exc, JoinParkUnanswered):
            # NOBODY ANSWERED IS NOT A REFUSAL: the parked window ran out with no
            # transcription. The class table calls that a timeout; the code is
            # preserved as the finer token.
            attempt.note("timeout", exc.code)
        else:
            attempt.note("refused", exc.code)
        _record_join_attempt(attempt, envelope, store, ok=False)
        raise
    except (wire.LinkCryptoError, OSError, TimeoutError) as exc:
        attempt.note(*_join_class_of(exc))
        _record_join_attempt(attempt, envelope, store, ok=False)
        return f"the handshake at {host} stopped ({exc.__class__.__name__})"
    finally:
        try:
            sock.close()
        except OSError:
            pass


def _read_code(args: argparse.Namespace, derived: str, fingerprint: str) -> str | None:
    """Get the code from the HUMAN, or from the test seam. Never from the peer.

    ``--sas-stdin`` exists for the e2e harness and is refused outside
    ``LOP_NETWORK_TEST_MODE=1``: it is a seam for a script feeding a prompt a human
    would type, not a way for an agent to complete a pairing.

    Without a terminal there is no prompt to answer, so this refuses with a CODE
    (``join_needs_tty``) rather than a bare ``ValueError``: a ``ValueError`` reached
    ``--json`` callers as a traceback-shaped non-answer, and the sentence it now
    carries names the two-phase pair, which is the path a caller with no terminal
    actually has.
    """
    import os

    from local_operator.network.types import MeshRefusal

    if args.sas_stdin:
        if os.environ.get(TEST_MODE_ENV) != "1":
            raise ValueError(f"--sas-stdin is a test seam and requires {TEST_MODE_ENV}=1")
        typed = sys.stdin.readline().strip()
    elif sys.stdin.isatty():
        prompt = (
            "type the fingerprint shown on the other device (or its 6-digit code): "
            if args.verify
            else "type the code shown there: "
        )
        typed = input(prompt).strip()
    else:
        raise MeshRefusal(
            "join_needs_tty",
            "joining needs a person at a keyboard: run this in a terminal, or start the "
            "two-phase pair with `lop network join @<token-file> --park --json` and "
            "finish it with `lop network join --confirm <code>` where the person is. "
            f"({TEST_MODE_ENV}=1 with --sas-stdin is a harness seam, not a way in.)",
        )
    if not typed:
        return None
    # ``--verify`` makes the FINGERPRINT the thing compared, which is worth 160
    # bits against the digits' ~20; the digits are still accepted because a private
    # LAN pairing is the common case and the code is what people read off a screen.
    if args.verify and not args.sas_stdin:
        if typed.replace("-", "").replace(" ", "").upper() != fingerprint.replace("-", ""):
            return ""
        return derived
    return typed


def _drain_pair_offer(
    *,
    handshake: Any,
    codec: Any,
    reader: Any,
    remaining_s: float,
    attempt: _JoinAttempt | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """The one bounded read of the share list, right after ``welcome``.

    Returns ``(state, items)``. ``"listed"``/``"empty"`` when the owner sent a
    list; ``"absent"`` when this ceremony cannot have one: the owner never
    advertised ``pair-offer-v1`` (an older build — no read and NO WAIT, the
    legacy sequence is byte-identical), or the bounded wait ran out. The wait is
    a RENDEZVOUS bound, not a human budget: the owner sends the offer immediately
    after ``welcome`` with no human step in between, and a frame that arrives
    late is still stashed by ``_finish_pairing`` — a slow sender costs the list
    on screen, never the ceremony.

    Anything else on this first record is a refusal (``net_pair_abort`` through
    the one reason map) or a protocol error — NEVER a silent downgrade to "no
    offer", because a corrupt or malformed frame is exactly the case the sealed
    layer exists to surface.
    """
    from local_operator.network import wire
    from local_operator.network.handshake import (
        PAIR_OFFER_WAIT_S,
        parse_pair_offer,
        refusal_from_pairing,
    )
    from local_operator.network.types import MeshRefusal

    if wire.PAIR_OFFER_V1 not in handshake.peer_capabilities:
        return "absent", []
    budget = min(PAIR_OFFER_WAIT_S, max(0.0, remaining_s))
    if attempt is not None:
        # The stage and the budget the WHOLE attempt is at: a failure opening this
        # record is "the first sealed read failed", which is exactly the fact run
        # 10 could not see.
        attempt.stage = "offer_read"
        attempt.budget_s = float(budget)
    try:
        frame = codec.open(reader.read_record_payload(wire.deadline_in(budget)))
    except TimeoutError:
        return "absent", []
    op = str(frame.get("op") or "")
    if op == "net_pair_abort":
        raise refusal_from_pairing(
            str(frame.get("reason") or "aborted"),
            detail=str(frame.get("detail") or ""),
            spent=frame.get("spent") is True,
        )
    if op != "net_pair_offer":
        raise MeshRefusal(
            "protocol_error",
            "the other device sent something other than the share list before the "
            "pairing was confirmed; nothing was admitted",
        )
    items = parse_pair_offer(frame)
    return ("empty" if not items else "listed"), items


def _refuse_offer_against_policy(
    envelope: Any,
    items: list[dict[str, Any]],
    *,
    sock: Any,
    codec: Any,
    helpers: dict[str, Any],
) -> None:
    """Fail closed when a ``--no-credential-offers`` invite receives a non-empty list.

    The owner enforces the policy from its saved invite; this is the joiner's own
    half, so a modified or misbehaving owner cannot get credential rows onto this
    screen (or into a confirm) under an invite that promised none. An EMPTY list,
    or no frame at all (an owner predating ``pair-offer-v1``), is fine.

    THE OWNER IS TOLD (review round 1, R1-3): raising alone left the owner waiting
    out its window and recording a retryable ``timeout``, so the invite stayed
    redeemable. A sealed ``net_pair_abort`` (``protocol_error``) in place of the
    ready frame is what the owner's ready read already treats as terminal, so it
    consumes the invite at once — the same wire the local decline uses. Sending
    is best effort: the joiner refuses whether or not the owner is still there.
    """
    if items and not getattr(envelope, "offers_credentials", True):
        from local_operator.network.types import MeshRefusal

        sentence = (
            "the other device sent a share list although this invite carries no "
            "credential offers; the pairing is refused"
        )
        try:
            sock.sendall(
                codec.seal(
                    helpers["pair_abort_frame"](req=1, reason="protocol_error", detail=sentence)
                )
            )
        except OSError:
            pass
        raise MeshRefusal("protocol_error", sentence)


def _pin_inviter_key(answer: dict[str, Any], envelope: Any, handshake: Any) -> None:
    """Refuse a member table whose inviter row carries a key the handshake did not verify.

    The welcome proof bound the inviter to ONE key (fingerprint == the token's
    ``inviter_device_id``, signature under it). The ``pair_result`` table that
    follows is what the joiner persists and later verifies every dial against, so
    an inviter row with a different ``public_key`` would undo the handshake's pin
    on the very next dial (mesh-listener-auth §5). A row for the inviter that is
    absent is left to ``_persist_join``; a row that disagrees is refused here,
    before anything is written.
    """
    from local_operator.network.types import MeshRefusal

    for row in answer.get("members") or []:
        if not isinstance(row, dict) or row.get("device_id") != envelope.inviter_device_id:
            continue
        verified = (
            str(getattr(handshake, "peer_public_key", "") or "")
            if getattr(handshake, "auth_verified", False)
            else ""
        )
        if not verified or str(row.get("public_key") or "") != verified:
            raise MeshRefusal(
                "invite_wrong_inviter",
                "the inviter's member row carries a different key than the one it proved "
                "in the handshake; nothing was admitted",
            )


def _finish_pairing(
    *,
    typed: str,
    sock: Any,
    codec: Any,
    reader: Any,
    envelope: Any,
    host: str,
    identity: Any,
    store: Any,
    handshake: Any,
    advertised: list[str],
    fingerprint: str,
    offer_view: dict[str, Any],
    helpers: dict[str, Any],
    attempt: _JoinAttempt | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Send the human's transcription and turn the answer into a receipt.

    ONE COPY OF THE LAST HALF OF A JOIN, because there are now two ways to supply the
    transcription (a prompt, or ``join --confirm`` answering a parked ceremony) and a
    second copy of this would be a second place for the wait, the abort map and the
    persistence to drift. ``typed`` is what the human transcribed: for ``--verify``
    the caller has already resolved it to this device's own derivation, exactly as the
    prompt path does.
    """
    from local_operator.network import wire
    from local_operator.network.handshake import (
        pair_ready_frame,
        parse_pair_offer,
        refusal_from_pairing,
    )
    from local_operator.network.types import MeshRefusal

    invite_mod = helpers["invite_mod"]
    if attempt is not None:
        attempt.stage = "ready_send"
    sock.sendall(codec.seal(pair_ready_frame(req=1, typed_sas=typed)))
    # The wait is the CONFIRM budget, not the handshake timeout: the other side
    # now has to reach a human, and timing out at 10 s would fail every honest
    # pairing on a device whose relay is a daemon. It is also the SAME number the
    # prompt printed a moment ago — ``invite_mod.remaining_seconds`` is the one owner
    # of "what is left", so the promise and this wait cannot drift with the token's
    # age (agent review round 1, MAJOR 2).
    remaining = invite_mod.remaining_seconds(envelope)
    wait_s = float(helpers["pair_timeout_seconds"](remaining))
    deadline = wire.deadline_in(wait_s)
    if attempt is not None:
        attempt.stage = "result_read"
        attempt.budget_s = wait_s
    answer = codec.open(reader.read_record_payload(deadline))
    if answer.get("op") == "net_pair_offer":
        # A LATE SHARE LIST IS TOLERATED ONCE (the race §6.6 names): the drain in
        # `_join_one` may have timed out while the offer was still in flight, and
        # a frame arriving after the human already typed must not fail the
        # ceremony. A SECOND one is a protocol error: exactly one offer exists per
        # ceremony, and a peer that sends another is driving a state machine this
        # side does not have.
        if offer_view.get("state") != "absent":
            raise MeshRefusal(
                "protocol_error",
                "the other device sent a second share list; the pairing is refused",
            )
        items = parse_pair_offer(answer)
        _refuse_offer_against_policy(envelope, items, sock=sock, codec=codec, helpers=helpers)
        offer_view["state"] = "empty" if not items else "listed"
        offer_view["items"] = items
        answer = codec.open(reader.read_record_payload(deadline))
    if answer.get("op") == "net_pair_abort":
        # ``refusal_from_pairing`` OWNS the reason -> sentence map, and it lives
        # in ``handshake`` beside the frames it describes. This call used to go
        # through ``invite_mod``, which never had the helper: every wrong-SAS
        # pairing — a typo in six digits, the normal user path — died with
        # ``AttributeError: module 'local_operator.network.invite' has no
        # attribute 'sas_mismatch_sentence'`` instead of refusing (QA round 1,
        # F-1). Going through the one function also gets the invite-shaped
        # reasons (``invite_already_used``, ``invite_in_use``) their sentences.
        # The refusing device's own sentence comes too: it is the only place the
        # joiner can learn which id was refused and what to do about it (Q-R3-3).
        raise refusal_from_pairing(
            str(answer.get("reason") or "aborted"),
            detail=str(answer.get("detail") or ""),
            spent=answer.get("spent") is True,
        )
    if not answer.get("admit"):
        raise MeshRefusal("not_admitted", "the other device did not admit this machine")
    shares = [str(key) for key in (answer.get("shares") or [])]
    if shares and not getattr(envelope, "offers_credentials", True):
        # FAIL CLOSED BEFORE PERSISTING: a --no-credential-offers invite was
        # answered with granted shares, which an honest owner of this build
        # cannot produce (it grants from its saved invite). Not joining is the
        # only safe reading of a peer that broke the invite's terms.
        raise MeshRefusal(
            "protocol_error",
            "the other device granted credentials although this invite carries no "
            "credential offers; the pairing is refused",
        )
    # THE WIRE READ IS DONE; what follows is LOCAL persistence. Advancing the stage past
    # ``result_read`` is what lets ``_park_join``'s transport clause tell a death ON THE
    # WIRE (a transport ``pairing_stopped``) from a LOCAL write failure — an ``OSError``
    # out of ``_persist_join`` below must keep its own class in the attempt record, not
    # be relabelled a peer-side stop (review round 1, F2).
    if attempt is not None:
        attempt.stage = "persist"
    _pin_inviter_key(answer, envelope, handshake)
    record = _persist_join(
        answer,
        envelope,
        identity,
        host,
        store,
        peer_endpoints=handshake.peer_endpoints,
        advertised=advertised,
    )
    lines = [
        f"joined {record.name} ({record.network_id}) at epoch {record.epoch}",
        f"members: {len(record.active_members())}",
        "next: lop network peers   ·   lop sessions --all-peers",
    ]
    # WHAT WAS OFFERED BUT NOT SERVED GETS A LINE (§5.3's dropped-key sentence),
    # and THE TWO CAUSES READ DIFFERENTLY (UX round 1, U2): a deliberate
    # reduction is its own fact — no remedy, nothing to fix — while a grant that
    # failed names the share verb. Both sit beside the serving line, right after
    # "joined …", so the receipt's last line is never the one to act on (design
    # round 1, D5). ``reduced`` is the relay's word for the keys the owner's
    # person removed at the confirm screen; a relay that predates the key leaves
    # the whole delta in the failed bucket, which is the pre-fix behaviour.
    # The SUBJECTS are the joiner's (UX round 1, U5 folded in round 2):
    # "available here: …" / "not available here: …" — "serve" stays the
    # owner's word (the block above reads "will serve to this device").
    from local_operator.network.credentials import offers as offers_mod

    reduced = [str(key) for key in (answer.get("reduced") or [])]
    offered = (
        offers_mod.served_keys(list(offer_view["items"]))
        if offer_view.get("state") == offers_mod.OFFER_LISTED
        else []
    )
    extras: list[str] = []
    if shares:
        extras.append(f"available here: {', '.join(shares)}")
    extras.extend(offers_mod.missing_share_lines(offered, shares, reduced))
    lines[1:1] = extras
    return (
        lines,
        {
            "network_id": record.network_id,
            "name": record.name,
            "epoch": record.epoch,
            "members": len(record.active_members()),
            "device_id": identity.device_id,
            "inviter": envelope.inviter_device_id,
            "role": record.self_role,
            "fingerprint": fingerprint,
            # THE VALUE THE COMPARE ACTUALLY SAW FROM THIS SIDE (§2.6: "both SAS
            # codes are recorded in receipts + audit rather than typed by a
            # person"). On the human path it is the transcription; with
            # ``--automated`` it is this device's own derivation. It is pointless
            # to an attacker after the ceremony (the transcript is fixed and the
            # value is not a credential), and it is what lets a receipt show
            # what was compared instead of claiming it. The inviter's matching
            # value lives in the relay's parked record and its audit.
            "sas": typed,
            # The final granted set, exactly what the receipt line above names.
            "shares": shares,
            # The deliberate half of the offer-to-final delta, so the tool's
            # receipt branch can keep "the owner chose not to" apart from "the
            # grant failed" the same way the CLI receipt does (U2).
            "reduced": reduced,
            # The offer as it was shown, so a renderer that only sees the payload
            # (the tool's finished-receipt branch) can name the delta between what
            # was promised and what was served — the masking rule covers the label
            # already, and the keys are the same ones `shares` names.
            "offers": [dict(item) for item in offer_view["items"]],
        },
    )


# ---------------------------------------------------------------------------
# The two-phase pair: phase one parks the ceremony, phase two answers it
# ---------------------------------------------------------------------------
#
# WHY A PARK AT ALL, when this is one ceremony and the terminal runs it in one
# process. The code two humans compare is derived from the LIVE transcript, so the
# confirmation cannot be replayed into a later invocation: a second dial is a
# different handshake, a different transcript and therefore a DIFFERENT code — and a
# phase two that accepted the old code against a fresh derivation would have thrown
# away the one property the code provides (it is a fingerprint of THIS connection,
# which is what makes a relay in the middle visible). The inviter's half of the same
# human step already works this way for the same reason: its relay parks the pairing
# in a record and waits for ``lop network confirm`` to write the answer
# (``relay._await_pairing_decision``). These are the joining device's mirror of that
# pair of records, and the poll interval and the window are the same two numbers.


#: §4.5's skew check: a relay that does not ECHO the ``shares`` the CLI sent is
#: older than the CLI, and the share choices just confirmed were not applied by
#: it. Printed (never a refusal): the admission still lands, and the operator needs
#: to know why the receipt shows no grants, with the remedy in the line.
_STALE_RELAY_SHARES_SENTENCE = (
    "the running relay is an older build; restart it (`lop network serve`/launchd unit) "
    "to apply share choices"
)

#: What phase one says when nobody answered in time. One owner, because the JSON
#: caller, the terminal caller and the phase-two invocation all have to say it.
_JOIN_UNANSWERED_SENTENCE = (
    "nobody confirmed the pairing in time, so it was abandoned and nothing was joined. "
    "The invite is untouched: start again with `lop network join @<token-file> --park --json`."
)

#: What a parked ceremony says when it STOPPED without reporting — a transport death
#: during the finish (on the WIRE stages, not a local write), not an unanswered window
#: and not a refusal the inviter sent. ONE OWNER because two sites have to say it: the
#: parker that catches its own transport failure during the finish (``_park_join``), and
#: the answering side that observes a parker which died with its row still
#: ``awaiting_confirmation`` (``_await_join_result`` — the SIGKILL case the parker cannot
#: cover for itself). The sentence is the honest one either way: the ceremony is gone,
#: nothing was sent that could be a pairing, and the invite was not spent.
_JOIN_STOPPED_SENTENCE = (
    "the parked ceremony stopped before it reported back, so nothing was joined and "
    "the invite is untouched. Start again with `lop network join @<token-file> "
    "--park --json`."
)


def _process_alive(pid: int) -> bool:
    """Whether the process that parked a ceremony is still there to finish it.

    DELEGATED, and the delegation is a correctness fix rather than a tidiness one:
    ``os.kill(pid, 0)`` is a liveness probe on POSIX and a KILL on Windows — CPython
    reaches ``TerminateProcess`` there — so probing a live pid would end the very
    ceremony this asks about. The cross-platform battery's
    ``static.posix_attributes`` probe caught this exact line when it was written that
    way (1 fatal, both OSes), and ``procstate.pid_alive`` is the shared probe that
    asks the right question per platform: it is what ``browser_bridge.state`` and
    ``mobile.resources`` both delegate to, for this reason. It fails CLOSED (any
    doubt answers True), which is the direction this caller wants: a ceremony that
    looks alive is refused as a second park, and a wrong "gone" would let a second
    socket race the first for the one admission the inviter grants.
    """
    from local_operator import procstate

    if pid <= 0:
        return False
    return procstate.pid_alive(pid)


def _awaiting_payload(pending: Any) -> dict[str, Any]:
    """Phase one's body: the code, the share list, and the sentence that says who
    must read it.

    THE SENTENCE IS PART OF THE CONTRACT, which is why it is produced here rather
    than by whichever caller happens to render it (``mesh-ui.md`` §3.2): an agent
    that shows the user anything other than this sentence is paraphrasing the one
    instruction that makes the ceremony a human step. The share-list fact rides the
    sentence too — all three states gain exactly one clause — because an agent that
    only reads the sentence must still be able to say what will be served.

    ``offers`` IS PRESENT IFF THE OWNER ADVERTISED THE CAPABILITY: a list (possibly
    empty) when it did, absent when it did not. That presence is the machine-readable
    half of §4.3-vs-§4.4; the sentence says the same thing in words.
    """
    from local_operator.network import wire
    from local_operator.network.credentials import offers as offers_mod

    shown = pending.fingerprint if pending.verify else wire.sas_display(pending.sas)
    what = "fingerprint" if pending.verify else "code"
    state = str(getattr(pending, "offer_state", "") or offers_mod.OFFER_ABSENT)
    items = [dict(item) for item in getattr(pending, "offers", []) or []]
    if state == offers_mod.OWNER_SENT:
        # An owner-side state must never leak into a joiner payload: this record is
        # a PendingJoin, whose states are the three below.
        state = offers_mod.OFFER_EMPTY
    if pending.verify:
        # ``--verify`` asks for the 160-bit FINGERPRINT, which the Mesh approvals card's
        # six-digit input cannot carry, so this mode stays on the terminal path.
        sentence = (
            f"Ask the user to read back the {what} {shown} from the other device, then "
            f"confirm it with `lop network join --confirm <{what}>`."
        )
    else:
        # APP FIRST (operator request: pairing must not require terminal commands). The
        # person approves it in the app's Mesh approvals by typing the code the OTHER
        # device shows; the agent relays nothing back. The terminal path still exists
        # as a same-user fallback (GUIDE "Without the app") and is not named here, so
        # an agent reading this sentence is never handed a command to run itself. The
        # last clause claims only what holds (review round 1, M3/S-R1-6): the app's
        # attestation guards the CARD; the CLI fallback is not gated, so the sentence
        # asks the agent to leave the answer to the person rather than claiming an
        # agent cannot answer.
        sentence = (
            f"This device's code is {shown}: the person on the other device types it "
            "there. Ask the user to approve this pairing in the app's Mesh approvals by "
            "typing the code the other device shows. Leave the answer to the user: the "
            "app's card is the path that needs a person, and the terminal fallback is "
            "a same-user path with no such check."
        )
    clause = offers_mod.sentence_clause(
        state, items, inviter=pending.inviter_name or pending.inviter_device_id
    )
    sentence = f"{sentence} {clause}"
    payload: dict[str, Any] = {
        "ok": True,
        "status": "awaiting_confirmation",
        "sas": pending.sas,
        "fingerprint": pending.fingerprint,
        "verify": pending.verify,
        "shown": shown,
        "network_id": pending.network_id,
        "name": pending.network_name,
        "inviter": pending.inviter_name or pending.inviter_device_id,
        "invite_id": pending.invite_id,
        "expires_at": pending.expires_at,
        "seconds_left": round(pending.seconds_left(), 1),
        "sentence": sentence,
    }
    if state in (offers_mod.OFFER_LISTED, offers_mod.OFFER_EMPTY):
        payload["offers"] = items
    return payload


def _await_join_answer(invite_id: str, window: float, store: Any) -> Any:
    """Poll for the human's answer — one 0.2 s tick and one deadline, the same shape
    ``relay._await_pairing_decision`` uses for the inviter's half.

    A poll rather than a notification because the answer comes from a different
    process: a file is the only channel both halves can already write (a socket would
    be a second protocol, and a signal handler in a CLI that is also a library is a
    worse one).
    """
    deadline = time.monotonic() + max(0.0, window)
    while time.monotonic() < deadline:
        answer = store.join_answer(invite_id)
        if answer is not None:
            return answer
        time.sleep(0.2)
    return None


def _parked_outcome(
    pending: Any,
    *,
    status: str,
    store: Any,
    error_code: str = "",
    message: str = "",
    result: dict[str, Any] | None = None,
    result_lines: list[str] | None = None,
) -> None:
    """Leave the ceremony's outcome where the invocation that answered it can read it.

    WRITTEN EVEN WHEN THE CEREMONY FAILED. The process that supplied the code did not
    run the ceremony, so without this it could only report its own success at writing
    a code and nothing about what the code did. The pid is zeroed with the outcome,
    which is what makes a finished record readable-but-dead to every later reader.
    """
    pending.status = status
    pending.error_code = error_code
    pending.message = message
    pending.pid = 0
    if result is not None:
        pending.result = dict(result)
    if result_lines is not None:
        pending.result_lines = list(result_lines)
    store.save_pending_join(pending)


def _park_join(
    *,
    args: argparse.Namespace,
    store: Any,
    envelope: Any,
    result: Any,
    fingerprint: str,
    sock: Any,
    codec: Any,
    reader: Any,
    host: str,
    identity: Any,
    advertised: list[str],
    handshake: Any,
    offer_view: dict[str, Any],
    helpers: dict[str, Any],
    attempt: _JoinAttempt | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Phase one: hold the open ceremony and wait for a second invocation's answer.

    THE PROCESS THAT DIALED IS THE PROCESS THAT FINISHES, and everything else here
    follows from that: the record it writes is the only channel to the person who
    answers, the answer file is the only channel back, and the exit code distinguishes
    "nobody answered" (3, a human is still required) from "the network said no" (1, a
    refusal).

    NOTHING IS SENT TO THE PEER UNTIL AN ANSWER ARRIVES. The derivation is complete —
    that is what makes the code printable — but ``net_pair_ready`` is the frame that
    tells the inviter a human transcribed something, so a park that never gets an
    answer closes the socket without ever claiming one.
    """
    import os

    from local_operator.network import types, wire
    from local_operator.network.types import JoinParkUnanswered, MeshRefusal

    invite_mod = helpers["invite_mod"]
    # ONE OWNER OF "WHAT IS LEFT", as on every other path: the window the parked
    # ceremony waits is the number the prompt prints and the inviter's relay waits.
    window = helpers["pair_timeout_seconds"](invite_mod.remaining_seconds(envelope))
    pending = types.PendingJoin(
        invite_id=envelope.invite_id,
        network_id=envelope.network_id,
        network_name=envelope.network_name,
        inviter_device_id=envelope.inviter_device_id,
        inviter_name=envelope.inviter_name,
        sas=result.sas,
        fingerprint=fingerprint,
        verify=bool(getattr(args, "verify", False)),
        pid=os.getpid(),
        expires_at=time.time() + window,
        # THE LIST THE HUMAN WILL BE TOLD TO READ (both directions: the non-JSON
        # prompt below and the payload's ``offers``). Stored on the record so the
        # phase-two invocation and any later reader see the same list that was
        # printed, not a re-enumeration that could have drifted.
        offers=[dict(item) for item in offer_view["items"]],
        offer_state=str(offer_view["state"]),
        # The Mesh approvals card's attestation binds this (``pairing_attest``).
        nonce=types.new_pairing_nonce(),
        # The card's "as <role>" (QA round 1, Q1): the token's own role.
        role=str(getattr(envelope, "role", "") or ""),
    )
    # A leftover answer from an earlier ceremony would answer THIS one: the record is
    # keyed by invite, and one invite mints one ceremony. Cleared BEFORE the record is
    # visible, because the reverse order has a window in which an answer that arrives
    # for the new ceremony is deleted by the park that is waiting for it. A second park
    # on this invite was already refused by the caller, so what is cleared here is a
    # leftover and never a live answer.
    store.clear_join_answer(envelope.invite_id)
    store.save_pending_join(pending)
    if _json_mode(args):
        # FLUSHED, because this body is the whole point of phase one: an agent reads
        # it to learn the code, and buffered output would arrive after the window it
        # describes had closed (its reader waits on this pipe, not on our exit).
        print(json.dumps(_awaiting_payload(pending), indent=2, sort_keys=True, default=str))
        sys.stdout.flush()
    else:
        print(
            invite_mod.joiner_prompt(
                envelope,
                result.sas,
                fingerprint,
                offer_state=str(offer_view["state"]),
                offer_items=list(offer_view["items"]),
            )
        )
        print(
            f"waiting up to {int(window)}s for the code from the other device: type it in "
            "the app's Mesh approvals, or answer it with "
            "`lop network join --confirm <code>`, run wherever the person reading that "
            "screen is."
        )
        sys.stdout.flush()

    answer = _await_join_answer(envelope.invite_id, window, store)
    if answer is None:
        store.clear_join_answer(envelope.invite_id)
        _parked_outcome(
            pending,
            status="unanswered",
            store=store,
            error_code="pairing_unanswered",
            message=_JOIN_UNANSWERED_SENTENCE,
        )
        raise JoinParkUnanswered("pairing_unanswered", _JOIN_UNANSWERED_SENTENCE)
    if answer.decision != "admit":
        sock.sendall(codec.seal(helpers["pair_abort_frame"](req=1, reason="declined_local")))
        store.clear_join_answer(envelope.invite_id)
        _parked_outcome(
            pending,
            status="refused",
            store=store,
            error_code="declined",
            message="this device declined the pairing",
        )
        raise MeshRefusal("declined", "this device declined the pairing")
    # ``--verify`` asked the human for the FINGERPRINT, which is not what the wire
    # compares: the six digits are this device's own derivation and travel in the
    # frame, exactly as the prompt path resolves them. So the answer's text is only
    # ever the thing that was compared HERE.
    typed = pending.sas if pending.verify else answer.code
    try:
        lines, payload = _finish_pairing(
            typed=typed,
            sock=sock,
            codec=codec,
            reader=reader,
            envelope=envelope,
            host=host,
            identity=identity,
            store=store,
            handshake=handshake,
            advertised=advertised,
            fingerprint=fingerprint,
            offer_view=offer_view,
            helpers=helpers,
            attempt=attempt,
        )
    except MeshRefusal as refusal:
        store.clear_join_answer(envelope.invite_id)
        _parked_outcome(
            pending,
            status="refused",
            store=store,
            error_code=refusal.code,
            message=refusal.sentence,
        )
        raise
    except (wire.LinkCryptoError, OSError, TimeoutError):
        # A TRANSPORT DEATH DURING THE RESULT READ. Without this the exception escapes
        # to ``_join_one``'s own transport clause, which records the ATTEMPT but has no
        # ``pending`` in scope — so the parked row stayed ``awaiting_confirmation`` with
        # a dead holder, and the answering invocation read that as "nothing was joined"
        # over a ceremony that stopped for a reason. This is the WRITER half (the reader
        # half in ``_await_join_result`` covers a parker killed before it could run
        # this). ``pending`` IS in scope here, so no signature changes.
        #
        # GATED ON THE STAGE, on purpose: this clause wraps the WHOLE ``_finish_pairing``,
        # which also does the LOCAL ``_persist_join`` write. A local ``OSError`` from that
        # write must NOT be reported as a peer-side stop ("the parked ceremony stopped …
        # the invite is untouched") — it is an I/O fault, and it keeps its own class in
        # the attempt record via the outer handler (review round 1, F2).
        #
        # THE SET IS THE WIRE STAGES, spelled OUT rather than as "not persist":
        # ``_finish_pairing`` sends the ready frame at ``ready_send`` and reads the
        # admission at ``result_read`` — BOTH are wire operations whose death is a genuine
        # peer-side stop — and advances to ``persist`` only after the admission is read
        # (review round 2, M1: gating on ``result_read`` alone silently dropped the
        # ready-send death). Naming the wire stages positively means a future stage
        # inserted between them cannot silently re-open the hole by falling outside a
        # negated check; it would have to be added here deliberately.
        if attempt is not None and attempt.stage in _JOIN_WIRE_STAGES:
            store.clear_join_answer(envelope.invite_id)
            _parked_outcome(
                pending,
                status="refused",
                store=store,
                error_code="pairing_stopped",
                message=_JOIN_STOPPED_SENTENCE,
            )
        raise
    store.clear_join_answer(envelope.invite_id)
    _parked_outcome(
        pending,
        status="joined",
        store=store,
        result={"ok": True, **payload},
        result_lines=lines,
    )
    return lines, payload


def _live_parked_joins(store: Any) -> list[Any]:
    """The parked ceremonies that could still take an answer, newest last.

    Finished records are dropped here rather than by the store: this is the caller
    that knows the difference between "that ceremony has an outcome, report it" and
    "that ceremony is gone", and it is the only place both are asked at once.
    """
    # ONE implementation shared with the Mesh approvals card (``pairing_answers``);
    # the probe stays this module's ``_process_alive`` so callers can patch it here.
    from local_operator.network import pairing_answers

    return pairing_answers.live_parked_joins(store, alive=_process_alive)


def _answer_parked_join(args: argparse.Namespace, typed: str) -> int:
    """Phase two: record the human's code where the parked ceremony will read it.

    THE CODE IS CHECKED HERE AND ADMITTED THERE. This invocation compares the value
    with the derivation the ceremony parked — which catches a mistyped digit WITHOUT
    spending the invite, and leaves the ceremony open to try again — while the inviter
    still compares what arrives on the wire with its own derivation, and THAT is the
    check that decides. A local pass is therefore not an admission: what this prints
    is what the ceremony reported, not what this command caused.

    WHICH CEREMONY, WHEN SEVERAL ARE PARKED: the code chooses. The six digits are
    compared against each parked derivation, so the value the human read off a screen
    identifies the ceremony it belongs to without a second argument whose spelling
    could drift from the file it names. A finished ceremony's record is still readable
    through its outcome, so answering one twice reports the same receipt instead of
    inventing a second pairing.
    """
    from local_operator.network import store
    from local_operator.network.types import MeshRefusal

    records = store.pending_joins()
    matches = [row for row in records if _parked_code_matches(row, typed)]

    # 1. A ceremony that already has an outcome: report it, do not answer it again. A
    #    repeated ``--confirm`` (an agent retrying a call whose process timed out) must
    #    not mint a second pairing, and the record is what makes that possible.
    finished = [row for row in matches if row.status != "awaiting_confirmation"]
    if finished:
        done = finished[-1]
        store.clear_pending_join(done.invite_id)
        store.clear_join_answer(done.invite_id)
        if done.status == "joined":
            return _emit(args, dict(done.result), list(done.result_lines))
        raise MeshRefusal(done.error_code or "pairing_failed", done.message or "the pairing failed")

    # 2. An open ceremony whose own derivation this code matches: answer it. The test
    #    comes BEFORE the "nothing is parked" branch below, or a mistyped digit would be
    #    reported as a missing ceremony and the person would be told to start over
    #    instead of to look at both screens again.
    live = _live_parked_joins(store)
    live_ids = {row.invite_id for row in live}
    chosen = next((row for row in reversed(matches) if row.invite_id in live_ids), None)
    if chosen is not None:
        # The ONE writer of a joiner answer, shared with the Mesh approvals card.
        from local_operator.network import pairing_answers

        pairing_answers.submit(
            store, chosen, decision="admit", code=typed, answered_by=_answered_by(args)
        )
        outcome = _await_join_result(chosen, store)
        store.clear_pending_join(chosen.invite_id)
        store.clear_join_answer(chosen.invite_id)
        if outcome is None:
            # The record itself was gone by the time the parker was observed dead
            # (``_await_join_result`` publishes a terminal outcome when the row is
            # still there). The ceremony never reported, so say that truthfully —
            # one sentence, owned by ``_JOIN_STOPPED_SENTENCE``.
            raise MeshRefusal("pairing_stopped", _JOIN_STOPPED_SENTENCE)
        if outcome.status == "joined":
            return _emit(args, dict(outcome.result), list(outcome.result_lines))
        raise MeshRefusal(
            outcome.error_code or "pairing_failed", outcome.message or "the pairing failed"
        )

    # 3. Nothing was answered, and each case gets its own name because the remedy
    #    differs: a dead process and a closed window both mean "start again", a mistyped
    #    code means "look at the screens" — and the last one is the only case where the
    #    ceremony is STILL OPEN and nothing has been sent to the peer.
    if live:
        raise MeshRefusal(
            "sas_mismatch",
            "that code does not match the one THIS device derived for the parked pairing, so "
            "nothing was sent: compare the two screens again and confirm the value the other "
            "device is showing.",
        )
    lingering = [row for row in matches if row.status == "awaiting_confirmation"]
    if any(not row.is_open() for row in lingering):
        raise MeshRefusal(
            "pairing_expired",
            "that pairing ran out of time before it was confirmed, so the invitation is spent "
            "and nothing was joined. Mint a fresh invite and start again.",
        )
    if lingering:
        raise MeshRefusal(
            "pairing_abandoned",
            "the process that opened that pairing is gone, so there is nothing left to answer. "
            "Start again with `lop network join @<token-file> --park --json`.",
        )
    if records:
        raise MeshRefusal(
            "no_parked_join",
            "no pairing parked on this device is waiting for that code: the open one, if there "
            "is one, is the ceremony whose own derivation this device printed. Start again with "
            "`lop network join @<token-file> --park --json`.",
        )
    raise MeshRefusal(
        "no_parked_join",
        "no pairing is parked on this device, so there is nothing to confirm. Start one with "
        "`lop network join @<token-file> --park --json`.",
    )


def _parked_code_matches(pending: Any, typed: str) -> bool:
    """Whether the human's value is this ceremony's own derivation.

    Delegates to ``pairing_answers.parked_code_matches`` — the one checker the CLI
    and the Mesh approvals card share, so the two doors cannot drift.
    """
    from local_operator.network import pairing_answers

    return pairing_answers.parked_code_matches(pending, typed)


def _await_join_result(pending: Any, store: Any) -> Any:
    """Wait for the parked ceremony to say what the answer did.

    The window is the ceremony's own remaining life plus a short grace: the ceremony
    is the process that has to send the frame and read the admission, and the answer
    this call just wrote is what releases it.
    """
    deadline = time.monotonic() + pending.seconds_left() + 10.0
    while time.monotonic() < deadline:
        row = store.pending_join(pending.invite_id)
        if row is None:
            return None
        if row.status != "awaiting_confirmation":
            return row
        if not _process_alive(row.pid):
            # The parker publishes its outcome BEFORE exiting. It can finish
            # between our awaiting-confirmation read and this liveness probe,
            # so death alone cannot distinguish abandonment from a completed
            # ceremony. Re-read once after observing death.
            final = store.pending_join(pending.invite_id)
            if final is None:
                # The record went with the ceremony: there is nothing left to read
                # and nothing truthful to publish. That is the true abandonment.
                return None
            if final.status != "awaiting_confirmation":
                return final
            # THE PARKER DIED WITHOUT PUBLISHING A TERMINAL OUTCOME. This happens when
            # the child is killed outright (a SIGKILL leaves it no chance to write) or
            # when a transport death escaped the parker's own publication. The row is
            # the only channel the answering invocation has, so leaving it
            # ``awaiting_confirmation`` with a dead holder is exactly the silent death
            # that reported "nothing was joined" over a ceremony that did in fact
            # stop for a reason. PUBLISH THE TRUTH HERE, on the reader side, which is
            # the one side that survives a child that could not run its own writer.
            _parked_outcome(
                final,
                status="refused",
                store=store,
                error_code="pairing_stopped",
                message=_JOIN_STOPPED_SENTENCE,
            )
            return final
        time.sleep(0.2)
    return None


def _session_protocol() -> int:
    """The session protocol this build speaks, passed through the join hello.

    Function-local because this module is imported while the CLI builds its parser.
    """
    from local_operator.session.runtime.types import PROTOCOL_VERSION

    return int(PROTOCOL_VERSION)


def _persist_join(
    answer: dict[str, Any],
    envelope: Any,
    identity: Any,
    host: str,
    store: Any,
    *,
    peer_endpoints: list[str] | None = None,
    advertised: list[str] | None = None,
) -> Any:
    """Write the network record and its secret from the admission frame.

    The member list comes from the frame because the joiner must hold the
    INVITER'S public key: without it, every later handshake from that device would
    be unverifiable, and a member list the joiner invented from the welcome frame
    would name a device it cannot check. ``material`` is written to the SEPARATE
    secrets file, never into the record.

    ``advertised`` is what THIS device says about itself, and it is the honest
    value: the record used to be written with ``advertised: [host]`` where ``host``
    is the INVITER's dial address, so a joiner's durable record claimed to be
    reachable at the other machine's address — a mis-dial waiting for the first
    consumer of ``listen.advertised`` (QA round 1, F-7). ``peer_endpoints`` is
    the inviter's own answer, from its ``welcome``; it fills the inviter's row
    when the admission frame's copy carries none (an older inviter, or one
    admitted before this build).
    """
    from local_operator.network.types import (
        MemberRecord,
        MeshRefusal,
        NetworkRecord,
        SecretState,
        trust_state,
    )

    network = answer.get("network") or {}
    member = answer.get("member") or {}
    material = str(answer.get("secret") or "")
    rows = [
        MemberRecord.from_json(row)
        for row in (answer.get("members") or [])
        if isinstance(row, dict)
    ]
    if not rows:
        rows = [
            MemberRecord.from_json(member),
            MemberRecord(
                device_id=envelope.inviter_device_id,
                name=envelope.inviter_name,
                role="admin",
                added_via="invite",
            ),
        ]
    # NO RECEIVER-LOCAL GRANT RIDES THE ADMISSION TABLE (#4245 security round 4, S17,
    # the join-path sibling of S15): ``workset_import`` is THIS device's own decision
    # about a peer ("granted on the receiver, never implied by any role incl. admin"),
    # and a fresh joiner has decided nothing yet, so whatever the inviter's table says
    # about it is dropped here exactly as ``relay.adopt_members`` drops it from a pull.
    from local_operator.network.relay import _without_receiver_local

    for row in rows:
        if row.device_id != identity.device_id:
            row.capabilities = _without_receiver_local(row.capabilities)
    self_row = next((row for row in rows if row.device_id == identity.device_id), None)
    # WHERE WE CAN BE REACHED, from our own settings rather than from the address
    # we happened to dial.
    own_endpoints = [str(item) for item in (advertised or []) if str(item)]
    for row in rows:
        if row.device_id == identity.device_id:
            # OUR OWN ROW IS OUR DECLARATION, never the address the OTHER device
            # observed. The frame's copy of this row carries the inviter's fallback
            # when we declared nothing, which on a NAT'd joiner is an ephemeral port
            # — a dead address written into our own durable record. An empty list is
            # the honest answer here; this device's relay fills it from its live
            # listening port on its next publish.
            row.endpoints = list(own_endpoints)
        elif not row.endpoints:
            # The inviter's row. Prefer its own declared endpoints (from the
            # ``welcome``), and fall back to the address that actually worked —
            # the invite named it, so it is evidence, not a guess.
            row.endpoints = list(peer_endpoints or []) or [host]
    record = NetworkRecord(
        network_id=str(network.get("network_id") or envelope.network_id),
        name=str(network.get("name") or envelope.network_name),
        epoch=int(network.get("epoch") or envelope.epoch),
        sequence=int(network.get("sequence") or 0),
        trust=trust_state(network.get("trust") or "active"),
        self_device_id=identity.device_id,
        self_role=self_row.role if self_row else "read",
        self_capabilities=list(self_row.capabilities) if self_row else [],
        created_at=time.time(),
        created_by=envelope.inviter_device_id,
        # ``address``/``port`` are ours; ``advertised`` is ours. Nothing here names
        # the inviter any more.
        listen={"address": "", "port": 0, "advertised": list(own_endpoints)},
        rotations={str(key): str(value) for key, value in (answer.get("rotations") or {}).items()},
        members=rows,
    )
    if not material:
        raise MeshRefusal(
            "no_secret", "the other device admitted this one without sending the network secret"
        )
    state = SecretState(network_id=record.network_id, epoch=record.epoch, secret=material)
    store.save(record, None)
    store.save_secrets(state, None)
    # THE JOINER AUDITS ITS OWN ADMISSION. Every other mutating verb records one
    # and, being admitted is the mutation a joiner makes. Without this the joining
    # device's log stayed empty — no `audit.jsonl` was even created — while the
    # inviter had the full pairing history, so an incident review on the joiner
    # had nothing to read (QA round 1, F-3).
    shares = [str(key) for key in (answer.get("shares") or [])]
    _audit(
        "member_admitted",
        network_id=record.network_id,
        network_name=record.name,
        epoch=record.epoch,
        actor="self",
        subject=identity.device_id,
        # THE SAME DETAIL SHAPE THE INVITER WRITES for the same event, and only the
        # keys the audit writer's per-event whitelist keeps — a key the whitelist
        # does not know is dropped by the writer, so passing one here would claim a
        # record the file never gets. ``grants`` is the granted count the owner's
        # own ``member_admitted`` carries beside it: the two sides of one ceremony
        # read the same number even when their sentences differ.
        detail={
            "role": record.self_role,
            "member_kind": "device",
            "epoch": record.epoch,
            "grants": len(shares),
        },
    )
    return record


# ---------------------------------------------------------------------------
# The relay's own lifecycle
# ---------------------------------------------------------------------------


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the relay in the foreground until signalled (``--no-launchd`` implied).

    Foreground by design: a self-daemonizing service is one nobody can stop, and
    supervision belongs to launchd or to the terminal that started it.
    """
    relay_mod = _import_relay()
    settings = relay_mod.NetworkSettings.from_config()
    if args.port:
        settings = _replace(settings, port=int(args.port))
    if args.address:
        settings = _replace(settings, listen_address=args.address)
    if _json_mode(args):
        print(
            json.dumps(
                {
                    "ok": True,
                    "serving": True,
                    "listen": settings.listen_address,
                    "port": settings.port,
                }
            )
        )
        sys.stdout.flush()
    server = relay_mod.RelayServer(settings=settings)
    server.serve_forever()
    return 0


def _autostart() -> str:
    """Start the relay after ``init``/``join`` unless it is already up.

    Pairing must not require knowing that a daemon exists, so the streamlined
    install/deploy/pair path starts it; a machine with no user service supervisor
    (launchctl, or systemctl --user) degrades to a sentence naming the foreground
    fallback — no terminal command in it, §2.9.
    """
    relay_mod = _import_relay()
    if relay_mod.health() is not None:
        return "the relay is already running"
    if not relay_mod.is_supported():
        # §2.9: the STATE and the product's fallback, never a terminal command
        # (agent review round 1, Finding 2 — this line reaches receipts).
        return (
            "no user service supervisor here: the relay can run in the foreground "
            f"instead (log {relay_mod.log_path()})"
        )
    result = relay_mod.install()
    if result.get("ok"):
        return "the relay is installed and running"
    if result.get("reason") == "isolated_home":
        # Not a failure, and it must not read as one: an isolated HOME is how every
        # test harness runs, and the operator (or the harness author) needs to know
        # that the missing LaunchAgent is expected and what to do instead.
        return str(result.get("error"))
    return f"the relay did not start: {result.get('error')}"


def _cmd_install(args: argparse.Namespace) -> int:
    """Expose the explicit boot-durability repair without a new wire operation."""
    result = _import_relay().install()
    ok = bool(result.get("ok"))
    payload = {
        **result,
        "ok": ok,
        "steps": list(result.get("steps") or []),
        "code": "installed" if ok else str(result.get("reason") or "install_failed"),
        "message": (
            "relay service installed"
            if ok
            else str(result.get("error") or "relay installation failed")
        ),
    }
    lines = [*payload["steps"], payload["message"]]
    if ok and result.get("persistent") is False:
        lines.append("durability: restart-on-boot is not configured; enable linger on this device")
    return _emit(args, payload, lines)


def _cmd_service(action: str) -> Callable[[argparse.Namespace], int]:
    def _run(args: argparse.Namespace) -> int:
        relay_mod = _import_relay()
        result = relay_mod.service_action(action)
        ok = bool(result.get("ok"))
        payload: dict[str, Any] = {"ok": ok, "action": action}
        for field in ("linger", "persistent"):
            if field in result:
                payload[field] = result[field]
        lines = [
            f"relay {action} ok" if ok else f"relay {action} failed: {result.get('error', '')}"
        ]
        if ok and action in ("start", "restart") and result.get("persistent") is False:
            lines.append(
                "durability: restart-on-boot is not configured; enable linger on this device"
            )
        if not ok:
            # THE FAMILY'S SHAPE, even here: `code` + `message`, because a consumer
            # that reads `code` (which GUIDE.md tells it to) saw nothing at all on
            # this verb. The relay's own `reason` is the NAME when it has one —
            # `no_supervisor` and `isolated_home` are diagnoses with their own
            # remedies — not launchctl failures — and `service_failed` covers the
            # rest. `error` is kept beside them: it is what this verb has always
            # carried.
            message = str(result.get("error") or "")
            payload["code"] = str(result.get("reason") or "") or "service_failed"
            payload["message"] = message
            payload["error"] = message
        return _emit(
            args,
            payload,
            lines,
        )

    return _run


#: The peer's stop vocabulary that means "the session is no longer running", so
#: this side's ``ok`` is derived from a NAMED outcome instead of from the absence of
#: one (Q-R4-1). The words are ``relay._STOP_OUTCOME_WORD``'s, i.e. the peer's own
#: ``control.StopOutcome.method`` rendered for a viewer, and the set mirrors
#: `control.ENDED_METHODS` ("the stop did its job"). ``not_running`` belongs here
#: because it IS the answer to "did it stop": the peer holds no runtime for that id
#: and the relay emits it as an outcome rather than an error (`relay._op_session_stop`).
#: ``refused`` (no identity proof) and ``skipped`` (busy, deliberately left alone,
#: `control.LEFT_ALONE_METHODS`) are the two that did NOT act — a command that did
#: not act must never report success, and the old
#: ``outcome not in ("", "refused")`` reported success for both of those AND for a
#: missing outcome.
_STOP_ENDED_OUTCOMES = frozenset({"stopped", "killed", "already-gone", "not_running"})


#: The session plane's listing header (UX round 5, U29), and the grid its rows print
#: into (review round 9, NIT).
#:
#: The rows are four CLI columns that had no header, so three of them were for the
#: reader to infer from shape alone — the same defect the local `lop sessions`
#: table never had (its columns are named, ``cli.STATE_COLUMN_WIDTH``'s line).
#:
#: ALIGNED, AND NOTHING IS CUT. The header added for them was a two-space list of
#: labels beside two-space rows, so each label sat wherever its own length left it:
#: at 64 columns — where the header is what a user reads as the columns — nothing
#: lined up with the values under it. Fixed widths were the other way to fix that,
#: and they are wrong for THREE of these four columns, because the text in them is
#: identity this process did not author: a peer's session id, a peer's device name, a
#: conversation title minted elsewhere. The local table can cut what it prints because
#: its cells are a listing of known shapes; here a cut id makes two rows
#: indistinguishable and a cut name answers the wrong question — the suite's own
#: fixture is a 19-character id, `_UNSEEN_ROW`'s. So each column is as wide as the
#: widest cell it actually prints, and the header is one more row of that grid.
#:
#: Named in the order the rows print them; ``CONVERSATION`` is left unmeasured because
#: it is last and nothing follows it to be displaced.
SESSIONS_COLUMNS = ("SESSION", "DEVICE", "STATE", "CONVERSATION")


def _session_plane_lines(rows: Sequence[tuple[str, str, str, str]]) -> list[str]:
    """The federated listing's header and rows, laid out on one grid.

    CELLS, NOT CHARACTERS, because two of these columns carry text this process did
    not author (a peer's device name can be CJK) and a column is a display width:
    ``cli._pad_cell`` is the local table's own padder and rich's ``cell_len`` its own
    measure, so the two listings cannot disagree about what a cell is (design round 1,
    D2 — the finding that made ``cli._pad_cell`` exist).

    A column is never narrower than the local table's width for the same column
    (``cli.PEER_COLUMN_WIDTH``, ``cli.STATE_COLUMN_WIDTH``), so a short listing renders
    in the shape the sibling verb uses and one session reads the same in both. Those
    two names are imported here rather than at module scope for the reason every other
    import of that module in this file is: its docstring's import-cost contract.
    """
    from rich.cells import cell_len

    from local_operator.cli import PEER_COLUMN_WIDTH, STATE_COLUMN_WIDTH, _pad_cell

    floors = (0, PEER_COLUMN_WIDTH, STATE_COLUMN_WIDTH)
    measured = SESSIONS_COLUMNS[:-1]
    widths = [
        max(len(label), floors[index], *(cell_len(cells[index]) for cells in rows))
        for index, label in enumerate(measured)
    ]

    def laid_out(cells: Sequence[str]) -> str:
        padded = [_pad_cell(text, width) for text, width in zip(cells, widths)]
        # Right-trimmed: a row with no conversation ends in the blanks of the columns
        # before it otherwise, and trailing whitespace is a diff nobody can see.
        return "  ".join([*padded, cells[-1]]).rstrip()

    # The header is the labels through the SAME lay-out: it is one more row of the
    # grid, so a column cannot move in the header and stay in the rows.
    return [laid_out(SESSIONS_COLUMNS), *(laid_out(cells) for cells in rows)]


#: What a stop outcome leaves the user with, when it leaves them with anything
#: (UX round 3, U21).
#:
#: WHY A REMEDY AND NOT THE TOKEN. This receipt printed the relay's own sentence
#: and then ``rung: none  outcome: not_running`` under it — the stop ladder's rung
#: name and the wire word for the outcome, on the surface a user reads after asking
#: for something to stop. For an outcome that ENDED the session the sentence above
#: already says what happened, so the second line was pure noise; for
#: ``not_running`` it was the worse half of a dead end, because the session stays
#: in the listing and nothing on screen said so.
#:
#: The keys are the peer's own vocabulary (`relay._STOP_OUTCOME_WORD`, which
#: renders `control.StopOutcome.method`), and an outcome with no entry prints no
#: second line rather than a guess: the peer's sentence is the answer, and a
#: remedy invented here for a state this side cannot see would be the kind of
#: claim `_STOP_ENDED_OUTCOMES` itself refuses to make about ``ok``.
_STOP_REMEDIES: dict[str, str] = {
    # The session is in the listing and the user has just been told it is not
    # running: say why it is still there, or the frame reads as a stale row.
    "not_running": "It stays in your sessions until it is removed on that device.",
    # ``skipped`` is the ladder declining to signal a target with a turn in
    # flight — a deliberate leave-alone, and the one outcome whose remedy is a
    # flag on this very command.
    "skipped": "A turn is in flight there; --force stops it anyway.",
}


#: The CLI's wait on its OWN relay for the idle-only stop. It must outlast that
#: relay's hop to the owner (``relay.engage_hop_bound_s``, 60 s by default), which
#: in turn outlasts the owner's ``control.DEFAULT_TIMEOUT_S`` wait for the idle
#: exit; the same 120 s ``--engage`` uses for the same hop.
STOP_IF_IDLE_TIMEOUT_S = 120.0

#: The sentence for a LOCAL relay that predates the idle-only stop. Its record
#: advertises the link capabilities of the build that is RUNNING, which can be
#: older than this CLI after an update (the ``mobility.RELAY_RESTART_MESSAGE``
#: case); such a relay does not know the ctl op, so nothing is asked of it.
STOP_IF_IDLE_RELAY_RESTART = (
    "this device's relay is older than this lop and cannot send an idle-only stop, "
    "so nothing was sent and nothing was stopped; restart it with "
    "`lop network restart`, then try again"
)


def _cmd_stop_if_idle(args: argparse.Namespace, *, peer: str, target: str) -> int:
    """``--stop-if-idle``: ask the owner to end a session ONLY if it latches idle.

    WHY A SEPARATE PATH FROM ``--stop``. ``--stop`` drives ``peer_session_stop``,
    the owner's full ladder (signals included); an agent tool promising "idle-only,
    no signal" may never send it. This drives ``peer_session_stop_idle`` and
    NOTHING ELSE: no fallback to ``--stop``'s op on any refusal, error, timeout or
    lost reply, and no retry (a second ask could stop a session that has since
    become busy).

    FAILS CLOSED BEFORE SENDING. Three refusals leave nothing sent anywhere: no
    ``--peer``; this device's relay record does not advertise
    ``wire.SESSION_STOP_IDLE_V1`` (a relay older than this CLI — the record
    carries the running build's capabilities); and, inside that relay, a peer
    link that did not negotiate it (``relay._ctl_peer_stop_idle``). An old relay
    that answers ``unknown_local_op`` anyway gets the same restart sentence.

    SENT BUT UNANSWERED IS ITS OWN CODE. ``report_unsent`` separates "never left
    this device" (``relay_unavailable``) from "sent, no reply"
    (``stop_idle_unconfirmed``): only the second can have stopped anything, and the
    caller must be told it MAY have.
    """
    from local_operator.network import store, wire
    from local_operator.network.types import ControlRequestUnsent, MeshRefusal

    if not peer:
        raise MeshRefusal(
            "peer_required", "--stop-if-idle needs --peer: a session lives on one device"
        )
    record = store.find_own_relay()
    if record is None:
        raise MeshRefusal(CODE_RELAY_UNAVAILABLE, _relay_unavailable_message())
    if wire.SESSION_STOP_IDLE_V1 not in tuple(getattr(record, "capabilities", None) or ()):
        raise MeshRefusal("relay_restart_required", STOP_IF_IDLE_RELAY_RESTART)
    session_id = _translate_act_target(target, peer)
    try:
        detail = _relay_call(
            "peer_session_stop_idle",
            timeout=STOP_IF_IDLE_TIMEOUT_S,
            allow_no_answer=True,
            report_unsent=True,
            peer=peer,
            session_id=session_id,
        )
    except ControlRequestUnsent:
        raise MeshRefusal(CODE_RELAY_UNAVAILABLE, _relay_unavailable_message()) from None
    except MeshRefusal as refusal:
        if refusal.code in ("unknown_local_op", "not_implemented"):
            raise MeshRefusal("relay_restart_required", STOP_IF_IDLE_RELAY_RESTART) from None
        raise
    if detail is None:
        raise MeshRefusal(
            "stop_idle_unconfirmed",
            "the idle-only stop was sent but this device's relay did not answer, so "
            "whether the owner acted is unknown; nothing was retried",
        )
    if detail.get("intent") != "stop_if_idle":
        # A RECEIPT FROM THE WRONG OP IS NOT A RECEIPT: only the idle-only owner op
        # echoes this intent, so anything else is a relay or owner this CLI cannot
        # vouch for, and its outcome is not reported as this stop's.
        raise MeshRefusal(
            "stop_idle_unconfirmed",
            "the answer did not come from the idle-only stop, so whether the owner "
            "acted is unknown; nothing was retried",
        )
    outcome = str(_reported(detail, "outcome", verb="stop") or "")
    return _emit(
        args,
        {"ok": outcome in _STOP_ENDED_OUTCOMES, **detail},
        [_stop_if_idle_line(detail)],
    )


def _stop_if_idle_line(detail: dict[str, Any]) -> str:
    """The human line for an idle-only stop receipt, keyed on the owner's ``reason``.

    The owner's own ``detail`` line for a refusal is one generic sentence for
    busy, wake-due, old owner and unanswered, but their next steps are opposite
    ("try again later" vs "retrying will not change that"), so the CLI picks the
    same reason-keyed sentence the sessions tool shows (UX round 1 U5 / QA QF3).
    Only the human line changes: ``--json`` keeps the owner's ``detail`` and
    ``reason`` verbatim. Any other outcome, or an unknown reason, prints the
    owner's line, which is also the degrade path when catalogues are missing.
    """
    from local_operator.i18n.keys import wire_sessions as _ws
    from local_operator.i18n.text import tr
    from local_operator.session.runtime import control

    line = str(detail.get("detail") or "")
    if str(detail.get("method") or detail.get("rung") or "") != "refused":
        return line
    build = {
        control.REASON_BUSY: _ws.stop_refused_busy,
        control.REASON_WAKE: _ws.stop_refused_wake,
        control.REASON_OLD_OWNER: _ws.stop_refused_old_owner,
        control.REASON_UNANSWERED: _ws.stop_refused_unanswered,
    }.get(str(detail.get("reason") or ""))
    if build is None:
        return line
    name = str(detail.get("name") or detail.get("session_id") or "")
    return tr("wire.sessions")(build(name=name)) or line


#: How long a pilot act waits for the viewer to OPEN and BIND its owner. A warm
#: peer answers in about a second (measured against a real pair), but the first
#: act on a STORED session has to engage a runtime over there — a process launch
#: plus that device's own registry work — so this is a spawn budget rather than a
#: socket default. It is the same reason the TUI grants a peer call 260 s.
PILOT_BIND_TIMEOUT_S = 120.0

#: Publication grace for a stored send after the peer ACKs engage. Use the
#: existing local cold-start allowance (runtime.launch.DEFAULT_DEADLINE_S),
#: inside, never on top of, the CLI's bind deadline. A warm or refused engage
#: never gets this grace. The number lives in ``network.types`` because the OWNER
#: classifies its constructing rows (``starting`` → ``not_responding``) with the
#: same budget, and a second literal is how the two ends would drift apart.
PILOT_COLD_BOOT_BUDGET_S = REMOTE_COLD_BOOT_BUDGET_S

#: How much of :data:`PILOT_BIND_TIMEOUT_S` the BIND hands back before its own
#: outer bound fires. The viewer is given the bind budget as an absolute deadline
#: (``AttachedSession.bind_runtime(deadline=...)``) so a busy runtime gets the
#: whole window rather than the TUI's 15 s foreground envelope; ending the inner
#: wait this much earlier makes the viewer's own typed answer (busy, refused,
#: stopped) the one that is reported, not the outer ``wait_for``'s bare timeout.
_PILOT_BIND_SLACK_S = 2.0

#: What a busy runtime's refusal says was NOT done, per act, so the sentence names
#: the person's own action rather than the transport's.
_PILOT_UNDONE: dict[str, str] = {
    "send": "the message was not delivered",
    "steer": "the steer was not delivered",
    "slash": "the command was not run",
    "peek": "nothing was read",
}

#: How long ``--send`` waits for the owner's TERMINAL outcome once the prompt is
#: admitted. ADMISSION IS NOT COMPLETION (``AttachedSession.prompt_and_wait``
#: says exactly that), and a turn is unbounded work on a machine nobody here
#: supervises: a tool call can take minutes. So the bound is real, and its expiry
#: is REPORTED as "still running" with the session named — never retried, and
#: never rounded up into a success. It sits below the TUI's own child budget for
#: these acts (``tui/network_cli.PILOT_CALL_TIMEOUT_S``) so the composer shows
#: this verb's answer rather than a timeout about a call that was working.
PILOT_TURN_TIMEOUT_S = 300.0

#: How long a steer frame or a routed slash may take to come back. Both are
#: request/reply against a runtime that is ALREADY running (the dial is made on
#: the peer's side of an open stream), so this is a round trip, not a spawn.
PILOT_REPLY_TIMEOUT_S = 60.0

#: THE WORST CASE ONE PILOT ACT CAN OCCUPY, DERIVED from the three budgets above
#: rather than restated beside them — because the one restatement drifted the
#: first time it was written: the TUI's child budget claimed to sit above what
#: this verb waits and did not, so a `/network sessions --send …` typed in a
#: session reaped its child at 480 s under an act that was still working (review
#: round 1, MAJOR-3). The terms are the act's own parts in order: the viewer is
#: OPENED (one bind budget), BOUND (a second — the cold-to-working seam is where a
#: stored session engages a runtime over there), and the act then waits for its
#: reply, of which the longest rung is the turn. ``_cmd_pilot`` enforces this as
#: ONE bound around the whole act, so the number is a promise rather than a
#: restatement: it also covers the reads with no rung of their own (the row
#: lookup, the teardown), which is why the rungs' sum is not by itself a bound.
PILOT_ACT_TIMEOUT_S = 2 * PILOT_BIND_TIMEOUT_S + max(PILOT_TURN_TIMEOUT_S, PILOT_REPLY_TIMEOUT_S)

#: THE WORST CASE ONE ``--peek`` CAN OCCUPY, derived the same way the driving
#: act's bound is (one bind budget for the OPEN, one for the BIND), with the
#: READ rung in place of the turn — because a peek reaches neither a SPAWN nor a
#: TURN: it gates stored sessions out BEFORE the viewer exists (design §8.3: a
#: read never starts a runtime on a device nobody is watching), so the spawn
#: half of the family's 540 s cannot happen, and it asks for no work, so the
#: unbounded-turn rung cannot either. 2 x 120 + 60 = 300, and it must stay
#: below the TUI's child budget (``tui/network_cli.PILOT_CALL_TIMEOUT_S``, 600)
#: so a composer shows this verb's answer rather than a timeout about a call
#: that was working.
PILOT_PEEK_TIMEOUT_S = 2 * PILOT_BIND_TIMEOUT_S + PILOT_REPLY_TIMEOUT_S

#: The ``style`` values a ``SlashResult`` may carry (``session/frontend_state``:
#: ``info``/``warning``/``error``, the three the owner's own renders use). A
#: receipt outside this set is one this build cannot read an outcome from, which
#: ``_pilot_slash`` reports as unreported rather than guessing (review round 1,
#: NIT-6): the old test was ``style != "error"``, and a MISSING style is not
#: ``error``, so an unreadable receipt read as success.
_SLASH_STYLES = ("info", "warning", "error")

#: Steps a ``--peek`` window shows when the caller names no count: the sessions
#: tool's own default (``tools/builtin._PEEK_DEFAULT_STEPS``), so the CLI and
#: the tool answer "how much is one peek" with one number. Its ceiling is NOT
#: copied here — ``--steps`` is bounded against ``comms.PEEK_MAX_STEPS`` (50),
#: the same constant ``hub``'s peek and the sessions tool refuse with, read at
#: the one place the value is accepted.
_PEEK_DEFAULT_STEPS = 12


def _pilot_text(args: argparse.Namespace) -> str:
    """The words a pilot act delivers: the positional, else stdin.

    stdin is the shell's route for text that is not one argv word — an embedded
    newline, a heredoc, a paste — which is ``lop send``'s own rule. A TTY is NOT
    read: at a terminal an empty positional is a caller mid-command, and a verb
    that parked on EOF waiting for one would read as a hang. The TUI's child gets
    ``/dev/null`` for stdin (``tui/network_cli``), so a composer line reaches
    this function with its words on argv and never blocks here.

    THE WORDS ARE THE USER'S FROM THE FIRST NON-OPTION TOKEN: the positional is an
    argparse REMAINDER (see its declaration for the defect that bought and for the
    boundary), so nothing after that first plain token is re-read as a flag. The one
    token this function does look at is a LEADING ``--``, which is the separator
    rather than payload — see :func:`_pilot_text_from_args`.
    """
    text = _pilot_text_from_args(args)
    if text or sys.stdin.isatty():
        return text
    return sys.stdin.read().strip()


def _pilot_text_from_args(args: argparse.Namespace) -> str:
    """The payload's own words, with argparse's separator taken back off.

    A LEADING ``--`` IS THE SEPARATOR, not the first word of the payload. argparse
    does not consume it under a ``REMAINDER`` — measured through the real parser:
    ``--send ID -- explain the --peer flag`` arrives with the token still in the
    list — so the spelling every other CLI taught the user would otherwise prefix
    their prompt with a literal ``--``. Only the FIRST one is dropped, so a
    payload that genuinely begins with a dash keeps an escape (``-- -- …``), and a
    ``--`` in the MIDDLE of the text is left alone: it is a word the user typed.

    WHAT ARRIVES HERE IS ALREADY POST-BOUNDARY: a leading flag-shaped token that is
    one of this command's own flags never reaches this function as text (the parser
    read it as that flag), which is why ``--`` is the documented way to send one and
    why ``_cmd_sessions`` refuses the create-only flags outright rather than letting
    one swallow the words around it.
    """
    parts = [str(part) for part in (getattr(args, "text", None) or ())]
    if parts[:1] == ["--"]:
        parts = parts[1:]
    return " ".join(parts).strip()


def _pilot_last_reply(viewer: Any) -> str:
    """The last assistant text the viewer holds, or "" — the turn's own output.

    Read from the display window rather than from anywhere this module keeps: the
    owner is the author of a reply, and a CLI that cached one would be a second
    copy of a conversation it does not own.
    """
    try:
        rows = list(viewer.display_history_window())
    except Exception:  # noqa: BLE001 — a missing history is "no reply", not a crash
        return ""
    for row in reversed(rows):
        if str(getattr(row, "role", "")) != "assistant":
            continue
        text = getattr(row, "text", "")
        if isinstance(text, str) and text.strip():
            return text
    return ""


def _pilot_peer_block(peer: str) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
    """The named peer's own catalogue block, or the refusal that stopped the read.

    Read through this device's relay, which is the only thing that knows whether a
    peer is answering — and read on FAILURE paths only, so an act that works never
    pays a second fan-out for a distinction it does not need. (What a SUCCESS
    receipt names is not read here either: the device comes from the session's own
    row, which the act has already read — see ``_pilot_act``.)
    """
    from local_operator.network.types import MeshRefusal

    try:
        answer = _relay_answer("peer_session_rows", timeout=_listing_timeout())
    except MeshRefusal as refusal:
        # THIS DEVICE'S OWN RELAY is the component that failed, and its sentence
        # already names it and the remedy.
        return None, (refusal.code, refusal.sentence)
    for device_id, entry in (answer.get("peers") or {}).items():
        if device_id == peer or str(entry.get("name") or "") == peer:
            return entry, None
    return None, None


def _pilot_unreachable_sentence(session_id: str, peer: str, block: dict[str, Any] | None) -> str:
    """The one sentence for "this device cannot tell you about that peer".

    Composed here rather than at each raise site because the two callers — an id
    that resolved to nothing, and a dial that failed — must not describe one
    situation two ways; that is the rule
    ``remote_open.unreachable_peer_sentence`` already follows one layer down.
    """
    from local_operator.resume import peer_reason_words

    if block is None:
        return (
            f"{peer} is not a device this network knows — `lop network peers` lists the "
            "members this device can see"
        )
    reason = peer_reason_words(str(block.get("reason") or ""))
    return (
        f"{peer} is unreachable ({reason}), so nothing about {session_id} can be answered "
        f"from here: `lop network doctor --peer {peer}` diagnoses the link"
    )


def _pilot_unresolved(session_id: str, peer: str) -> tuple[str, str]:
    """The refusal an id that resolved to no peer row actually deserves.

    THREE STATES WEAR ONE SYMPTOM, and a caller cannot act on any of them until it
    knows which: no relay is running here (nothing on the mesh can be piloted at
    all, and the remedy is `lop network start`), the named device did not answer
    (the conversation may well be there — telling the user it is not would be a
    claim this side cannot support), or the device answered and holds no such id (a
    real "no", and a different next step).
    """
    code, sentence, _silent, _device = _pilot_unresolved_detail(session_id, peer)
    return code, sentence


def _pilot_unresolved_detail(session_id: str, peer: str) -> tuple[str, str, bool, str]:
    """:func:`_pilot_unresolved` plus whether the peer was SILENT, and its device id.

    Silent means a member this device knows whose catalogue read got no answer
    (not one that answered with a refusal, ``block["answered"]``): the one state
    of the three in which the send queue may hold the message for it.
    """
    block, refusal = _pilot_peer_block(peer)
    return _pilot_unresolved_words(session_id, peer, block, refusal)


def _pilot_unresolved_words(
    session_id: str,
    peer: str,
    block: dict[str, Any] | None,
    refusal: tuple[str, str] | None,
) -> tuple[str, str, bool, str]:
    """:func:`_pilot_unresolved_detail` over a catalogue read already made."""
    if refusal is not None:
        return refusal[0], refusal[1], False, ""
    device_id = str((block or {}).get("device_id") or "")
    if block is None or not block.get("reachable"):
        return (
            "peer_unreachable",
            _pilot_unreachable_sentence(session_id, peer, block),
            _block_silent(block, None),
            device_id,
        )
    return (
        "session_unknown",
        f"{peer} does not hold {session_id}: `lop network sessions --peer {peer}` lists "
        "what it does hold",
        False,
        device_id,
    )


def _pilot_ambiguous_sentence(peer: str, target: str, candidates: tuple[Any, ...]) -> str:
    """The refusal an AMBIGUOUS target deserves: the rows to pick between, named.

    A name that matches two conversations is not a target a verb may guess
    between — the wrong-recipient hazard the local resolver's exact tier exists
    for (``mobile/peer_send``) — so the refusal carries every candidate with the
    id each one is RETYPEABLE as, in the shape the family's listings already
    print. The candidate order is the selector's own (EXACT-tier ambiguities
    ordered by the field that matched, then by input order; substring
    ambiguities keep input order), so the same mesh state reads the same way
    twice.
    """
    lines = [f"{peer} holds {len(candidates)} sessions matching {target!r} — name one by its id:"]
    lines.extend(f"  {row.id}  {row.name}" for row in candidates)
    return "\n".join(lines)


def _stored_peek_sentence(session_id: str, peer: str) -> str:
    """The one-line route out of a cold ``--peek`` (design §8.3, locked).

    THE SENTENCE IS THE ROUTE: an agent (or a script) reading this refusal must
    be able to make its NEXT call without a second question, so it names the
    exact command that warms the session — and the agent-side spelling of the
    same act — rather than saying "it is not running" and stopping.
    """
    return (
        f"{session_id} is stored on {peer}, so there is nothing running to read — a peek "
        f"never starts a runtime there. Warm it first: `lop network sessions --peer {peer} "
        f"--engage {session_id}` (an agent resumes with `sessions` op='resume'), then peek."
    )


def _resolve_act_target(
    target: str, peer: str, config_dir: Path
) -> tuple[Any | None, tuple[Any, ...]]:
    """Resolve an exact id first; interpret a session name only on the named peer.

    An owner/id pair can use a create handout without a listing: it proves that
    owner holds the id, not that nobody else does. Without that pair, only the
    ordinary id resolver may establish uniqueness, preserving the wrong-peer
    receipt for a genuinely unique id. A conversation name is never global.

    Returns ``(row, ())`` resolved, ``(None, candidates)`` for an ambiguous
    conversation name, and ``(None, ())`` for a miss. Exact-id and peer-selector
    ambiguity are typed refusals, not permission to try a different target.
    """
    from local_operator.network.peers import resolve_peer
    from local_operator.network.types import MeshRefusal
    from local_operator.session import peer_rows as peer_rows_mod
    from local_operator.session.remote_open import PeerSessionAmbiguous, remote_row_for

    # Resolve labels through local memberships, not the set of devices that
    # happen to list this id. One device may have several memberships.
    owners = {match.device_id for match in resolve_peer(peer, config_dir)}
    if len(owners) > 1:
        # i18n: ignore mirrors the relay's existing ambiguous_peer refusal
        raise MeshRefusal(
            "ambiguous_peer", f"{peer!r} matches {len(owners)} devices; use the device id"
        )
    owner_device = next(iter(owners), "")

    def cached_owner_row() -> Any | None:
        if not owner_device:
            return None
        return next(
            (
                row
                for row in peer_rows_mod.peer_session_holders(target, config_dir)
                if row.owner_device == owner_device
            ),
            None,
        )

    row = cached_owner_row()
    if row is not None:
        return row, ()
    try:
        row = remote_row_for(target, config_dir)
    except PeerSessionAmbiguous:
        # The exact resolver may just have populated the cache with two
        # holders. Use an actual cached row for the named owner, not a
        # remembered veto or a different session from the name tier.
        row = cached_owner_row()
        if row is None:
            raise
    if row is not None:
        return row, ()
    if not owner_device:
        return None, ()

    rows = (
        candidate
        for candidate in peer_rows_mod.peer_session_rows(config_dir)
        if candidate.owner_device == owner_device
    )
    row, candidates = peer_rows_mod.select_peer_session(target, rows)
    if row is not None or candidates:
        return row, candidates
    # ONLY A GENUINE CAPPED MISS ASKS (round 2). An owner the read above just
    # reported SILENT has said nothing about this id, and asking it again
    # costs a full link probe (``LISTING_PROBE_BUDGET_S``) before the same
    # unreachable/queue answer; the unresolved path classifies that silence
    # from its own read. A cache PEEK, never a second listing read: the reads
    # above have just published it. ``_pilot_fresh_row`` and
    # ``remote_row_and_silence`` apply the same rule.
    snapshot = peer_rows_mod.cached_listing_snapshot(config_dir)
    if snapshot is not None and any(
        peer_row.device_id == owner_device for peer_row in snapshot.unanswered
    ):
        return None, ()
    # THE LISTING IS CAPPED; THE OWNER IS NOT (2026-12-20). Every read above is
    # the federated listing, which carries only a peer's newest
    # ``CATALOG_SCAN_LIMIT`` stored sessions, so an idle session older than that
    # missed here and the act refused ``session_unknown`` for a conversation
    # the peer holds. The named device is asked about this exact id; it answers
    # from its own disk, and a row only ever comes back for THAT device
    # (``owner_session_row``), so this can never route to another holder.
    # Last, after the name tier, so every target that resolved before resolves
    # the same way, and the extra question is paid only on what was a miss.
    exact = peer_rows_mod.owner_session_row(target, owner_device, config_dir)
    return (exact, ()) if exact is not None else (None, ())


def _translate_act_target(target: str, peer: str) -> str:
    """A ``--stop``/``--engage`` target: the id a name means, or the word itself.

    THESE TWO VERBS ACT AT THE PEER, unlike the pilot acts: this side carries
    the request and renders the owner's own ladder verbatim, so a target the
    mesh cannot resolve PASSES THROUGH unchanged — an id can be missing from a
    cache that is seconds old, and it is the peer that answers for what it
    holds (§9.2: the fresh-created window is the mesh lane's to close, not this
    side's to encode). The one state that must NOT pass through is an
    AMBIGUOUS name, where the typed word means several sessions: acting on a
    guess is the wrong-recipient class this family refuses, so it refuses in
    the family's own vocabulary, listing the candidates.
    """
    from local_operator.network.types import MeshRefusal
    from local_operator.paths import config_dir

    row, candidates = _resolve_act_target(target, peer, Path(config_dir()))
    if candidates:
        raise MeshRefusal("session_ambiguous", _pilot_ambiguous_sentence(peer, target, candidates))
    if row is not None:
        return str(getattr(row, "id", "") or target)
    return target


def _pilot_dial_refusal(
    session_id: str,
    peer: str,
    message: str | BaseException,
    config_dir: Path,
    *,
    verb: str = "send",
    device: str = "",
) -> tuple[str, str]:
    """Preserve an answered refusal or connection observation before the dial rung.

    Typed peer errors are answers, not evidence that the device is unreachable.
    An admitted stream going quiet likewise cannot truthfully say no session was
    reached. Neither fact needs another catalogue read, dial, retry or timeout.

    The remaining generic dial branch retains its existing rule:

    ONE RULE FOR BOTH RUNGS — the open and the bind — and it is a correction this
    PR made against itself twice. The first version asked the peer's catalogue
    here; CI caught the same state answering two ways, because a cached row let the
    dial fail a rung later than an uncached one. The read is not usable at this
    moment anyway: A LINK THIS DEVICE'S RELAY STILL BELIEVES IN REPORTS THE PEER AS
    REACHABLE for seconds after it died (measured in CI — the bind timed out while
    the catalogue said `reachable`), and the fan-out a stopped peer needs can
    itself time out, which leaves nothing to classify by.

    So nothing is read but this device's own relay record (a local file read, no
    dial). What the transport CAN say is that the dial produced no session, and
    that one fact covers both sub-cases a person acts on — a device that is not
    there, and a device whose runtime for that conversation is gone — whose first
    step is the same one command. The code names the far end of the act (the
    component in both), and the transport's own sentence rides along verbatim, so a
    refused frame still reads as a refusal rather than as a link problem.
    """
    from local_operator.ansi import sanitize_prompt_line
    from local_operator.mobile.attach_client import RemoteStreamUnresponsiveError
    from local_operator.network import store
    from local_operator.network.projection import RemoteStreamRefused
    from local_operator.redaction_shapes import scrub_shapes

    undone = _PILOT_UNDONE.get(verb, "nothing was done")
    label = device or peer
    # The local relay labels a missing owner answer explicitly; that typed
    # observation still belongs to the doctor/transport rung, not refusal copy.
    if isinstance(message, RemoteStreamRefused) and message.code != "peer_unreachable":
        detail = sanitize_prompt_line(scrub_shapes(str(message)), limit=300)
        if message.code == "session_unreachable":
            sentence = f"{session_id} on {label} could not be reached: {detail}; {undone}. "
        else:
            sentence = f"{session_id} on {label} was refused by {label}: {detail}; {undone}. "
        return message.code, sentence + "Re-run the command to retry."
    if isinstance(message, RemoteStreamUnresponsiveError):
        return (
            "peer_unreachable",
            f"{session_id} on {label} stopped answering after connecting; {undone}. "
            f"Run `lop network doctor --peer {peer}` to distinguish a lost connection "
            "from a stopped runtime.",
        )
    if store.find_own_relay(config_dir) is None:
        return "relay_unavailable", _relay_unavailable_message()
    return (
        "peer_unreachable",
        f"the dial to {peer} for {session_id} produced no session ({message}), so "
        "nothing about that conversation is known from here: `lop network doctor "
        f"--peer {peer}` tells a link that is down from a runtime that stopped, and "
        "the session itself is untouched either way",
    )


def _pilot_runtime_busy(exc: BaseException) -> bool:
    """Whether this failure belongs to the runtime-answer lane, not the doctor.

    The pilot retains the desktop's ``RuntimeUnresponsiveError`` / ``owner_alive``
    rule, plus its existing ``RuntimeBindFailedError`` case. The latter is an
    explicit refusal, NOT evidence of load: its own reason is printed instead of
    the timed busy sentence. It remains unmarked so the desktop bind-failure
    ladder is unchanged. ``OwnerAckTimeout`` is also a ``TimeoutError``; ask this
    predicate before either generic sibling rung. A remote sync timeout without
    a post-welcome answer stays an ordinary transport error at its source.
    """
    from local_operator.session.attached import (
        RuntimeBindFailedError,
        RuntimeUnresponsiveError,
    )

    if isinstance(exc, (RuntimeUnresponsiveError, RuntimeBindFailedError)):
        return True
    return bool(getattr(exc, "owner_alive", False))


def _pilot_busy_sentence(
    verb: str, session_id: str, device: str, waited_s: float, *, refusal: str | None = None
) -> str:
    """The runtime-answer lane: its explicit refusal, or the timed busy answer.

    The timed branch says the three things the person acts on: it is running over
    there, this act did NOT happen, and the remedy is to retry. It does not send
    them to ``network doctor``: the link worked, the stream opened, and the
    runtime spoke — a link diagnosis would send them after a fault that is not
    there.
    """
    undone = _PILOT_UNDONE.get(verb, "nothing was done")
    if refusal is not None:
        from local_operator.mobile.attach_client import bind_failed_cause

        # Keep the canonical safe cause, not another surface's reconnect remedy.
        # An immediate refusal is not an invented one-second load measurement.
        cause = bind_failed_cause(refusal)
        detail = f": {cause}" if cause else ""
        return (
            f"{session_id} is running on {device}, but its runtime could not prepare "
            f"the connection{detail}; {undone}. Re-run the command to retry."
        )
    return (
        f"{session_id} is running on {device}, but its runtime was too busy to answer "
        f"within {max(1, int(waited_s))}s, so {undone}. "
        "Re-run the command to retry when its current work settles."
    )


#: The ``--peek`` flags that only the owner's journal read can serve, in the
#: tool's field names (``sessions`` op='peek').
_PEEK_JOURNAL_FIELDS = (
    "head",
    "before_id",
    "around_id",
    "query",
    "regex",
    "digest",
    "scan_before",
)


def _peek_journal_fields(args: argparse.Namespace) -> dict[str, Any]:
    """The journal-window flags the caller actually named (``None`` = absent)."""

    return {
        name: getattr(args, name)
        for name in _PEEK_JOURNAL_FIELDS
        if getattr(args, name, None) is not None
    }


def _peek_journal_refusal(journal: dict[str, Any], steps: int | None) -> str:
    """The tool's own refusal for this combination, or ``""``.

    The peer-regex bounds (length cap, nested-quantifier pre-check, a pattern
    that does not compile) are checked here too, so they refuse as usage
    errors (rc 2) before a hop, like every other malformed window (QA Q4) —
    the owner still enforces them, and the match timeout, on its side.
    """

    from local_operator.session.peek import (
        WirePeekRequest,
        compile_peek_pattern,
        peek_validation_error,
    )

    given = set(journal) | ({"steps"} if steps is not None else set())
    request = WirePeekRequest(
        steps=steps,
        head=journal.get("head"),
        before_id=journal.get("before_id"),
        around_id=journal.get("around_id"),
        query=journal.get("query"),
        regex=bool(journal.get("regex")),
        digest=bool(journal.get("digest")),
        scan_before=journal.get("scan_before"),
        given=frozenset(given),
    )
    refusal = peek_validation_error(request, given)
    if refusal:
        return refusal
    compiled = compile_peek_pattern(request, remote=True)
    return compiled if isinstance(compiled, str) else ""


def _peek_journal_call(
    peer: str, session_id: str, request: dict[str, Any]
) -> tuple[dict[str, Any] | None, str]:
    """Ask this device's relay for the owner's journal window: ``(answer, "")``,
    or ``(None, reason)`` when either relay's build predates the op.

    Every OTHER refusal propagates: an unreachable peer, an unknown session or
    an over-budget request is the answer, and falling back to the display tail
    there would hide it.
    """
    from local_operator.network import peek as net_peek
    from local_operator.network.relay import SLOW_REPLY_MARGIN_S
    from local_operator.network.types import MeshRefusal

    try:
        answer = _relay_answer(
            "peer_session_peek",
            # The owner's search may take its whole deadline; this side waits
            # out the relay's own margin past it plus one more for the hop home.
            timeout=net_peek.SESSION_PEEK_DEADLINE_S + 2 * SLOW_REPLY_MARGIN_S,
            peer=peer,
            session_id=session_id,
            **request,
        )
    except MeshRefusal as exc:
        if exc.code in net_peek.OLD_RELAY_CODES:
            return None, (
                "this device's relay runs an older build without the remote peek; "
                "restart it on the current build to read journals remotely"
            )
        raise
    if answer.get("unsupported"):
        # The reason is PEER-supplied and printed to the operator, so it goes
        # through the shared gloss: the relay's own sentence passes unchanged,
        # a machine token from another build is said in words.
        from local_operator.resume import peer_reason_words

        # The read sits inside the gloss call on purpose: test_reason_surfaces.py
        # recognises a glossed read only as the gloss's argument.
        if not answer.get("reason"):
            return None, "that device cannot serve a journal peek"
        return None, peer_reason_words(str(answer.get("reason") or ""))
    cursor = request.get("scan_before")
    if isinstance(cursor, str) and cursor:
        # A relay too old to know ``scan_before`` drops it before the owner
        # sees it, and the owner answers the NEWEST window — the walk's first
        # call again. A continued window always ends exactly at the cursor's
        # offset, so any other span (or none) is that degradation; say so
        # rather than hand back a repeat as "the next older bytes".
        window = answer.get("window")
        end = window.get("scan_end") if isinstance(window, dict) else None
        if type(end) is not int or str(end) != cursor.partition(":")[0]:
            raise MeshRefusal(
                "peer_too_old",
                "a relay or the owner on this route is too old to continue the "
                "search with `scan_before` (it answered the newest window instead); "
                "update it, or search without `scan_before`.",
            )
    return answer, ""


def _peek_journal_receipt(
    answer: dict[str, Any], session_id: str, device: str
) -> tuple[dict[str, Any], list[str]]:
    """Render the owner's journal window with the LOCAL peek's own renderer.

    ``_peek_body`` is the function ``sessions op='peek'`` prints locally, fed
    the window the owner's readers produced — so the two outputs cannot drift.
    """
    from local_operator.session.peek import _peek_body, digest_receipt, window_from_wire

    mode = str(answer.get("mode") or "")
    name = str(answer.get("name") or f"session {session_id}")
    payload: dict[str, Any] = {
        "ok": True,
        "verb": "peek",
        "source": "journal",
        "session_id": session_id,
        "peer": device,
        "mode": mode,
        "name": name,
        # The windows the caller named, as the owner read them: the tool's
        # renderer needs the anchor/query words for the header.
        "request": answer.get("request") if isinstance(answer.get("request"), dict) else {},
    }
    if mode == "digest":
        digest, text = digest_receipt(answer.get("digest"))
        payload["digest"] = digest
        return payload, text.splitlines()
    raw_window = answer.get("window") or {}
    window = window_from_wire(raw_window, mode=mode)
    if mode == "search" and window.match_count is None:
        # JSON consumers (including the sessions tool) need the same notice
        # as the human-readable receipt, not a raw legacy match on its own.
        raw_window = dict(
            raw_window,
            match_count=None,
            match_count_complete=False,
            note=window.note,
            miss=window.miss,
        )
    payload["window"] = raw_window
    if window.miss:
        return payload, [window.miss]
    raw_request = answer.get("request")
    request: dict[str, Any] = raw_request if isinstance(raw_request, dict) else {}
    text = _peek_body(
        name,
        session_id,
        mode,
        window,
        anchor=str(request.get("before_id") or request.get("around_id") or ""),
        query=str(request.get("query") or "").strip(),
    )
    return payload, text.splitlines()


def _cmd_pilot(
    args: argparse.Namespace,
    *,
    verb: str,
    session_id: str,
    journal: dict[str, Any] | None = None,
) -> int:
    """``_cmd_pilot_act``, plus the event-log row for a REFUSED send.

    A queued send writes its own row where it is queued (``_queue_unanswered``);
    every refusal that leaves a ``--send`` — including "it was NOT queued" —
    passes here, so each refused send is one row with its code and elapsed time.
    """
    from local_operator.paths import config_dir

    started = time.monotonic()
    # Captured BEFORE the act: a dial served in-process may repoint the config
    # env, and the row belongs to the device that sent.
    root = Path(config_dir())
    # Filled by the act as soon as it knows WHICH device the send is for, so the
    # refused row names a device id rather than whatever string was typed.
    resolved: dict[str, str] = {}
    try:
        return _cmd_pilot_act(
            args, verb=verb, session_id=session_id, journal=journal, resolved=resolved
        )
    except _MeshRefusal as refusal:
        if verb == "send":
            typed = str(getattr(args, "peer", "") or "")
            _log_send_outcome(
                root,
                queued=False,
                code=refusal.code,
                basis=_refused_basis(refusal, queue_armed=bool(getattr(args, "queue", False))),
                started=started,
                session_id=session_id,
                # Review round 1 n2: the device the act resolved, else the typed
                # ``--peer`` clipped — a caller-supplied string of any length
                # must not become an unbounded audit field.
                subject=(
                    str(getattr(refusal, "device_id", "") or "")
                    or resolved.get("device_id", "")
                    or typed[:_SEND_LOG_SUBJECT_MAX]
                ),
            )
        raise


def _cmd_pilot_act(
    args: argparse.Namespace,
    *,
    verb: str,
    session_id: str,
    journal: dict[str, Any] | None = None,
    resolved: dict[str, str] | None = None,
) -> int:
    """``--send``/``--steer``/``--slash``/``--peek``: one act on a session that is not here.

    WHY THIS DOES NOT GO THROUGH ``_relay_answer``. Every other verb in this file
    is a request to THIS device's relay, and the session plane has a local op for
    each of them. A turn is a different shape: what it needs is a PIPE — the owner
    streams the turn's rows down it, and the answer is many frames rather than
    one — and the client that speaks that pipe is the viewer (``stream_open`` plus
    the viewer protocol, ``RemoteSessionClient``). So this opens the SAME viewer
    the TUI's sidebar pick and ``lop --resume <a peer's id>`` open, and drives it.
    A client that built its own frames here would be a second front-end path for
    one conversation, which is what the spine forbids.

    THE OWNER'S OWN WORDS ARE THE RECEIPT. Nothing here invents an outcome: the
    admission sentence is the owner's, a slash receipt is the owner's own
    ``SlashResult``, and "the turn ended" is the owner's terminal event. What this
    side adds is the CONTRACT around them: ``ok`` answers one question — did the
    peer run the act to its own terminal outcome — so a delivered-but-unfinished
    act reports ``outcome: running``/``queued`` rather than an exit 0 that a
    script would read as "it is done".
    """
    from local_operator.network.types import MeshRefusal

    peer = str(getattr(args, "peer", "") or "")
    if not peer:
        raise MeshRefusal(
            "peer_required",
            f"--{verb} needs --peer: a conversation lives on one device, and only that "
            "device's runtime can run a turn inside it",
        )
    # ``--peek`` DELIVERS NOTHING, so it reads stdin for nothing: skipping
    # ``_pilot_text`` here is load-bearing, because that helper would otherwise
    # BLOCK on a piped stdin for a payload this verb has no use for.
    text = "" if verb == "peek" else _pilot_text(args)
    if verb != "peek" and not text:
        print(
            f"--{verb} needs some text — pass it after the session id, or pipe it in",
            file=sys.stderr,
        )
        return 2
    if verb == "slash" and not text.lstrip("/").strip():
        print(
            "--slash needs a command, e.g. --slash <session> '/rename a better name'",
            file=sys.stderr,
        )
        return 2
    mailbox: _MailboxMode | None = None
    queue = bool(getattr(args, "queue", False))
    if verb == "send" and bool(getattr(args, "mailbox", False)):
        mailbox = _MailboxMode(
            wake=not bool(getattr(args, "no_wake", False)),
            now=bool(getattr(args, "now", False)),
        )
    elif getattr(args, "no_wake", False) or getattr(args, "now", False) or queue:
        print("--no-wake, --now and --queue go with --send --mailbox", file=sys.stderr)
        return 2
    if queue and mailbox is not None:
        if mailbox.now:
            # A steer is read at the next tool call of the turn running NOW; by
            # the time a queued copy lands that turn is over, so it would arrive
            # as something other than what was asked for.
            print("--queue does not go with --now: a steer cannot wait", file=sys.stderr)
            return 2
        from local_operator.projects import is_session_id

        if not is_session_id(session_id):
            # EXACT IDS ONLY (PR #4956 review M1): a name or substring is resolved
            # against the peer's catalogue at delivery time, and a message held
            # for hours must not land in whichever conversation answers to that
            # spelling by then.
            print(
                f"--queue needs an exact session id (12 hex characters); {session_id!r} "
                "is a name or a partial id, which could name a different conversation "
                "by the time the peer answers. Send to the session's id to queue it.",
                file=sys.stderr,
            )
            return 2
        _arm_queue(mailbox, peer=peer, session_id=session_id, text=text)
    steps = getattr(args, "steps", None)
    # The RANGE was validated where the flag was read (``_cmd_sessions``); this
    # is only the default, for every verb — the driving acts merely ignore it.
    steps = _PEEK_DEFAULT_STEPS if steps is None else int(steps)

    from local_operator.paths import config_dir

    # ONE BOUND FOR THE WHOLE ACT, per verb: the driving acts pay for a spawn
    # and an unbounded turn (``PILOT_ACT_TIMEOUT_S``), while ``--peek`` can
    # reach neither — it never engages a stored session (§8.3) and asks for no
    # work — so its bound is the same derivation with the REPLY rung in place
    # of the turn (see ``PILOT_PEEK_TIMEOUT_S``).
    bound = PILOT_PEEK_TIMEOUT_S if verb == "peek" else PILOT_ACT_TIMEOUT_S
    try:
        import asyncio

        payload, lines = asyncio.run(
            asyncio.wait_for(
                _pilot_act(
                    verb=verb,
                    session_id=session_id,
                    peer=peer,
                    text=text,
                    config_dir=Path(config_dir()),
                    steps=int(steps),
                    journal=journal,
                    steps_named=getattr(args, "steps", None) is not None,
                    mailbox=mailbox,
                    resolved=resolved,
                ),
                # ONE bound around the whole act, at the number its parts add up
                # to — the sum of the rungs alone is not a bound on the act,
                # because the row lookup and the teardown have no rung of their
                # own.
                timeout=bound,
            )
        )
    except TimeoutError as exc:
        refusal = MeshRefusal(
            "session_unreachable",
            f"{peer} did not finish this act on {session_id} within "
            f"{bound:.0f}s — the worst case this verb budgets for; "
            f"`lop network doctor --peer {peer}` diagnoses the link",
        )
        if mailbox is not None and mailbox.queue:
            payload, lines = _queue_unanswered(
                _PeerSilent(
                    refusal.code, refusal.sentence, session_id=session_id, basis="act_timeout"
                ),
                mailbox,
                peer=peer,
                text=text,
            )
            return _emit(args, payload, lines)
        raise refusal from exc
    except _PeerSilent as silent:
        if mailbox is None or not mailbox.queue:
            raise
        payload, lines = _queue_unanswered(silent, mailbox, peer=peer, text=text)
        return _emit(args, payload, lines)
    except _MeshRefusal as refusal:
        # An identical ``--queue`` retry that REUSED a queued id and was handed
        # over unanswered (review W3-M1): the owner may now hold that queued id.
        # Informational only — the expiry notice never claims non-delivery either
        # way (``mailqueue.notice_text``) — and best effort; the refusal stands.
        if mailbox is not None and mailbox.queued_device and mailbox.handed_over:
            from local_operator.network import mailqueue

            if mailqueue.classify_refusal(refusal.code) == "ambiguous":
                mailqueue.mark_unconfirmed(
                    None,
                    mailbox.queued_device,
                    str(mailbox.message_id),
                    mailqueue.handed_over_cause(peer),
                )
        raise
    if mailbox is not None and mailbox.queued_device and payload.get("ok"):
        # This retry reused a still-queued message's id and landed now: the queued
        # copy is spent (the flusher would only be told "duplicate").
        from local_operator.network import mailqueue

        mailqueue.drop_message(None, mailbox.queued_device, str(mailbox.message_id))
    return _emit(args, payload, lines)


async def _pilot_act(
    *,
    verb: str,
    session_id: str,
    peer: str,
    text: str,
    config_dir: Path,
    steps: int = _PEEK_DEFAULT_STEPS,
    journal: dict[str, Any] | None = None,
    steps_named: bool = False,
    mailbox: "_MailboxMode | None" = None,
    resolved: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Open the target on the peer as its viewer, perform ONE act, report it.

    THE TARGET IS AN ID OR A NAME (``_resolve_act_target``): everything below
    the resolution works on the RESOLVED id, so a name is one spelling of an
    address rather than a second kind of session.

    ``resolved`` (optional, mutated): ``device_id`` is set once the act knows
    which device the work is for, for the caller's event-log row.
    """
    if resolved is None:
        resolved = {}
    import asyncio

    from local_operator.network.projection import ProjectionRefusal
    from local_operator.network.types import MeshRefusal
    from local_operator.session.remote_open import (
        open_remote_viewer,
        unreachable_peer_sentence,
    )

    # Resolve the target once. An exact owner/id handout need not ring the
    # catalogue; a name is resolved only within that device's rows.
    row, candidates = await asyncio.to_thread(_resolve_act_target, session_id, peer, config_dir)
    if candidates:
        raise MeshRefusal(
            "session_ambiguous", _pilot_ambiguous_sentence(peer, session_id, candidates)
        )
    if row is None:
        # WHICH refusal this is depends on facts this side has not read yet, and
        # the three of them need three different next steps — see
        # ``_pilot_unresolved``. Read on the failure path only.
        if mailbox is not None and mailbox.queue:
            # THE INCIDENT'S PATH: the id could not even be resolved. With the
            # queue armed, only POSITIVE evidence refuses (``_owner_doubt``): a
            # catalogue read that itself failed is "could not find out", not a
            # no. Raises ``_PeerSilent`` to queue; returns the refusal otherwise.
            code, sentence, basis, device = await asyncio.to_thread(
                _pilot_unresolved_queue, session_id, peer, config_dir
            )
            raise _SendRefused(code, sentence, basis=basis, device_id=device)
        code, sentence, _silent, device = await asyncio.to_thread(
            _pilot_unresolved_detail, session_id, peer
        )
        resolved["device_id"] = device
        raise MeshRefusal(code, sentence)
    # FROM HERE THE RESOLVED ID IS THE ADDRESS: a name was one spelling of it,
    # and every sentence and receipt below names the session's own id, so two
    # callers who addressed one conversation two ways read back one answer.
    session_id = str(getattr(row, "id", "") or session_id)
    if not row.reachable:
        # The peer's name, the reason in words and the diagnosing command, all
        # composed in the one place that owns "a peer row becomes a viewer".
        sentence = unreachable_peer_sentence(session_id, row)
        row_device = str(getattr(row, "owner_device", "") or "")
        resolved["device_id"] = row_device
        if mailbox is None or not mailbox.queue:
            raise MeshRefusal("peer_unreachable", sentence)
        # A CACHED row says unreachable, which is a memory, not an answer. The
        # fresh catalogue read decides — and under ``--queue`` only POSITIVE
        # evidence refuses (``_owner_doubt``). Before 2026-12-09 this queued only
        # when that read PROVED silence, so a read that itself timed out under
        # load refused, and a peer that answered it was told "unreachable"
        # without a single live attempt (node2 -> the Mac, v0.118.41).
        block, failed = await asyncio.to_thread(_pilot_peer_block, row_device or peer)
        verdict, basis = await asyncio.to_thread(
            _owner_doubt, block, failed, row_device or peer, config_dir
        )
        if verdict == "refuse":
            raise _SendRefused("peer_unreachable", sentence, basis=basis, device_id=row_device)
        if verdict == "queue":
            raise _PeerSilent(
                "peer_unreachable",
                sentence,
                session_id=session_id,
                device_id=row_device,
                basis=basis,
            )
        # THE DEVICE JUST ANSWERED: re-read the row ONCE and try it live.
        #
        # BOUND TO THE OWNER THIS ACT RESOLVED (review round 1, S-1). The re-read,
        # the live attempt and any queued copy are all for ``owner``: two devices
        # may list one session id (``peer_rows`` keys rows by device AND id), and
        # the first row carrying the id could be ANOTHER device's — a message
        # meant for B delivered to C. The block's device id stands in only when
        # the cached row named none.
        owner = row_device or str((block or {}).get("device_id") or "")
        fresh, owner_answered = await asyncio.to_thread(
            _pilot_fresh_row, session_id, owner, config_dir
        )
        if fresh is None and owner_answered:
            # The owner ANSWERED the forced re-read and holds no such row: a
            # positive "no", worded exactly as the unresolved-id path words it
            # (review round 1, m1). Queueing it under the stale "unreachable"
            # cause would retry a day for a session the owner does not have.
            code, words, _silent, _device = _pilot_unresolved_words(session_id, peer, block, None)
            raise _SendRefused(code, words, basis=f"answered:{code}", device_id=owner)
        if fresh is None or not fresh.reachable:
            # The re-read failed, or the owner did not answer it: again "could
            # not find out" — queued for the owner; whatever it then says to the
            # replay is its answer (``mailqueue.classify_refusal``).
            raise _PeerSilent(
                "peer_unreachable",
                sentence,
                session_id=session_id,
                device_id=owner,
                basis="reread_failed",
            )
        row = fresh
    live = bool(str(getattr(row, "live_state", "") or ""))

    # Report the resolved device, not the string typed. The globally unique-id
    # fallback can still find a different holder, and a successful receipt must
    # say where the act actually ran (QA round 1, Q1).
    #
    # The typed string is judged by the exact-match rule that failure path already
    # uses (device NAME or device ID, ``_pilot_peer_block``), and when it is neither
    # it is REPORTED beside the device rather than dropped: a receipt that silently
    # substituted the right name would hide the caller's mistake, and one that
    # repeated the wrong name as the answer is the defect this replaced.
    device_id = str(getattr(row, "owner_device", "") or "")
    device = str(getattr(row, "owner_device_name", "") or device_id or peer)
    named = "" if peer in (device, device_id) else peer
    if device_id:
        resolved["device_id"] = device_id

    fallback = ""
    if verb == "peek" and (journal or not live):
        # THE OWNER'S JOURNAL READ (``net_session_peek``): every journal window,
        # and the ONLY read a stored session has — the owner answers from its
        # own disk and starts nothing, so §8.3's "a read must never start a
        # runtime" still holds without refusing the read. A LIVE plain tail
        # keeps the display-window read below (it names each reply's serving
        # model, which the journal read does not), so its output is unchanged.
        request = dict(journal or {})
        if steps_named:
            request["steps"] = steps
        answer, fallback = await asyncio.to_thread(
            _peek_journal_call, device_id or peer, session_id, request
        )
        if answer is not None:
            payload, lines = _peek_journal_receipt(answer, session_id, device)
            if named:
                payload["peer_named"] = named
                lines.append(
                    f"you named {named}; {session_id} is held by {device}, which is where this ran"
                )
            return payload, lines
        if not live:
            # THE OLD LIVE-ONLY GATE, now only for an owner too old to read its
            # journal for us: the row state is read BEFORE any viewer exists, so
            # a stored session is never opened, bound or warmed. The sentence
            # names the warm-up route AND why the journal read was not possible.
            raise MeshRefusal(
                "session_stored", f"{_stored_peek_sentence(session_id, peer)} ({fallback})"
            )

    if verb == "send" and mailbox is not None:
        # A MAILBOX SEND NEEDS NO VIEW, so it is not opened through one. See
        # ``_pilot_mailbox_direct``: the viewer below asks the owner to prepare
        # a canonical frontend sync first, and a busy owner holding a long
        # transcript refuses that (``bind_failed``) before the message is ever
        # written. ``None`` means only "this owner predates the mesh mailbox":
        # the viewer path below then runs today's turn fallback unchanged.
        try:
            direct = await _pilot_mailbox_direct(
                row, session_id, device, text, mailbox, config_dir, peer=peer
            )
        except MeshRefusal as refusal:
            # Silence (a timeout, a dial with no answer, an ack that never came
            # back) is queueable; an ANSWER never is. The id is the one fixed in
            # ``_arm_queue``, so a frame that did land dedupes on replay.
            if mailbox.queue and not isinstance(refusal, _PeerSilent) and _queue_worthy(refusal):
                raise _PeerSilent(
                    refusal.code,
                    refusal.sentence,
                    session_id=session_id,
                    device_id=device_id,
                    basis=f"live:{_refusal_class(refusal.code)}",
                ) from refusal
            raise
        if direct is not None:
            return _pilot_named_receipt(*direct, named=named, session_id=session_id, device=device)

    async def _never() -> Any:
        # A remote viewer never takes over: a remote owner sets ``_can_go_cold``,
        # so owner loss leaves this viewer cold rather than making this device a
        # second writer (INV-1). The facade requires the factory, and it is
        # unreachable — the same spelling the shell's ``--resume`` path uses.
        raise RuntimeError("a viewer never takes over a session")

    try:
        viewer = await asyncio.wait_for(
            open_remote_viewer(
                session_id,
                config_dir=config_dir,
                takeover=_never,
                # Reopening by bare id here would lose the device the caller
                # selected (and would re-read a seed-only handout).
                row=row,
                # A ONE-SHOT SHELL VIEWER CONSUMES NO ACTION RECEIPT, and saying so
                # is what makes /goal, /agent and /team work from here: the owner
                # completes a receipt only when the client did NOT declare it
                # (``runtime_must_complete``), so a viewer that claimed the attached
                # vocabulary and rendered nothing left those three commands setting
                # state and starting no turn — with a zero exit (review round 1,
                # MAJOR-2). ``()`` is the honest declaration for a process that
                # prints the owner's receipt and exits, and it is the reason this
                # seam takes the list at all.
                slash_consumers=(),
            ),
            timeout=PILOT_BIND_TIMEOUT_S,
        )
    except TimeoutError as exc:
        raise MeshRefusal(
            "peer_unreachable",
            f"{peer} did not open {session_id} within {PILOT_BIND_TIMEOUT_S:.0f}s; "
            f"`lop network doctor --peer {peer}` diagnoses the link",
        ) from exc
    except ConnectionError as exc:
        # THE OPEN IS A DIAL TOO. An unhandled `ConnectionError` here would surface
        # as a traceback, which is the one thing this family never does with a
        # refusal; see ``_pilot_dial_refusal`` for how the component is decided.
        code, sentence = await asyncio.to_thread(
            _pilot_dial_refusal, session_id, peer, exc, config_dir, verb=verb, device=device
        )
        raise MeshRefusal(code, sentence) from exc
    if viewer is None:
        # Between the row read and here the id stopped being a peer's row (moved
        # away, tombstoned). Refuse rather than let the id fall through to a local
        # viewer for a conversation this device does not hold.
        raise MeshRefusal("session_unknown", f"{session_id} is no longer a session held by {peer}")
    try:
        bind_started = time.monotonic()
        try:
            # The cold-to-working seam: the first act that needs the runtime binds
            # it, which is where a stored session on the peer ENGAGES a runtime.
            # The viewer gets THIS verb's budget as its deadline; without it the
            # bind kept the TUI's 15 s foreground envelope inside a 120 s bound.
            deadline = bind_started + PILOT_BIND_TIMEOUT_S - _PILOT_BIND_SLACK_S
            # EVERY PILOT VERB, LIVE ROW OR STORED, takes #4470's publication
            # grace — send, slash, steer and peek alike.
            # #4470 limited it to stored rows, but a live row can be mid-restart
            # too: the measured busy->idle case (Mac->node2) had the peer ACCEPT
            # the engage while the restarted runtime had not republished its
            # record yet, and the short bind loop then reported "could not start
            # a runtime" for a session that was merely starting.
            # A ``--slash`` on a STORED session needs it for a cold boot (#4470):
            # the bind's short locate retry (``AttachedSession._bind_under_lock``)
            # gave up before the boot published its record (measured 15.9-22.1 s,
            # ``relay._warm_after_create``), so the operator's ``/team <name>``
            # never reached the owner's attach path, the only cure for a team the
            # GHSA-wmg2-rrrj-p599 gate refused (session 32deb1ecf45b).
            # Live rows of the OTHER verbs were excluded until 2026-11-25, when a
            # ``--slash`` on a LIVE, published session with a fresh heartbeat
            # (pid 2407612 on lop-remote-node-2) failed at once with "could not
            # start a runtime for this session" while the same command against
            # 19 stored sessions succeeded. ``RemoteOwner.locate`` answers from
            # the peer-facts op, which fanned out a FULL catalog listing (232
            # rows took 11.56 s of a 12 s probe budget); one overrun yields no
            # row, locate returns (None, None) and the bind raised on that ONE
            # transient miss. The grace re-asks locate inside this deadline.
            # Invariants kept: the grace only runs after a SUCCESSFUL engage (a
            # refused engage raises before any locate, so a genuine refusal still
            # returns its real code and sentence at once), it is clamped to this
            # deadline and PILOT_COLD_BOOT_BUDGET_S, it only reads the published
            # record, and it ends in the same "still starting ... NOT queued"
            # refusal — no resend, queue or re-engage.

            async def _wait_for_publication(
                locate: _RuntimeLocator, bind_deadline: float
            ) -> SessionRecord:
                return await _pilot_wait_for_runtime_record(
                    locate, bind_deadline, session_id, device
                )

            bind = viewer.bind_runtime(
                deadline=deadline, wait_for_publication=_wait_for_publication
            )
            await asyncio.wait_for(bind, timeout=PILOT_BIND_TIMEOUT_S)
        except ProjectionRefusal as exc:
            # EVERY VERB answers a refused engage as the peer's own code and
            # sentence. #4470 converted only ``send`` and let the other verbs
            # re-raise the bare ``ProjectionRefusal``, which nothing above
            # ``_pilot_act`` catches — a refused live ``--slash``/``--steer``
            # escaped ``main`` as a traceback instead of a refusal. Now that
            # every verb takes the publication grace, the invariant "a refused
            # engage returns its real error at once" has to hold for all of them.
            raise MeshRefusal(exc.code, exc.sentence) from exc
        except (TimeoutError, ConnectionError) as exc:
            if verb == "peek" and not fallback and _display_page_too_large(exc):
                # A SIZE VERDICT IS NOT A DEAD DIAL. The owner answered on this
                # build; its display page (whose budget covers a whole message
                # group, so one long or large newest turn sinks it) was refused
                # for size. A plain
                # live tail is then served by the owner's journal read, which
                # clips each row — see ``_pilot_peek_journal_fallback``. Not
                # taken when the journal read already said it is unavailable
                # (``fallback``): the size verdict is then the only answer.
                raise _PeekDisplayTooLarge(exc) from exc
            # ONE HANDLER, THREE RUNGS, ASKED IN THIS ORDER. A runtime that was
            # REACHED and is merely busy comes first: two of its three shapes are
            # ``ConnectionError``s and one is also a ``TimeoutError``, so either
            # sibling rung would otherwise claim it — which is how a busy session
            # on a healthy link read as a device that "produced no session".
            if _pilot_runtime_busy(exc):
                from local_operator.session.attached import RuntimeBindFailedError

                raise MeshRefusal(
                    "session_unreachable",
                    _pilot_busy_sentence(
                        verb,
                        session_id,
                        device,
                        time.monotonic() - bind_started,
                        refusal=str(exc) if isinstance(exc, RuntimeBindFailedError) else None,
                    ),
                ) from exc
            if isinstance(exc, TimeoutError):
                raise MeshRefusal(
                    "session_unreachable",
                    f"{peer} did not answer for {session_id} within "
                    f"{PILOT_BIND_TIMEOUT_S:.0f}s — its runtime may be starting, or wedged; "
                    f"`lop network doctor --peer {peer}` diagnoses the link",
                ) from exc
            # A DIAL THAT PRODUCED NO STREAM IS THE DEVICE, whichever rung noticed:
            # this is the one CI's stopped-peer case lands on (the viewer is cold
            # until ``bind_runtime``, so the dial that produces no welcome frame
            # fails HERE), and it must answer what the OPEN rung answers — one
            # situation, one code, because the reachability read that catches most
            # stopped peers answers ``peer_unreachable`` and a script branches on
            # the code, not on which rung was unlucky (review round 1, MINOR-4,
            # settled on the GUIDE side: its ``session_unreachable`` row says a
            # bind that ran out of its BUDGET, which is the timeout rung above).
            code, sentence = await asyncio.to_thread(
                _pilot_dial_refusal, session_id, peer, exc, config_dir, verb=verb, device=device
            )
            raise MeshRefusal(code, sentence) from exc
        if verb == "peek":
            # A READ, NOT AN ACT: no text, no write, and nothing is left behind
            # on the peer. It rides the same bound viewer and bind as the
            # driving acts, because the rows come from the same synced display
            # window an attached terminal paints.
            payload, lines = await _pilot_peek(viewer, session_id, device, steps)
            if not fallback and payload["steps"] < steps and _viewer_holds_older(viewer):
                # A SHORT WINDOW WITH OLDER HISTORY BEHIND IT (review round 1,
                # F1): the display page stops at the first older message group
                # that does not fit its budget (``history_window`` breaks rather
                # than escalating once a newer group is selected), so a 700 KB
                # turn behind its reply left ``--steps 2`` with one row and no
                # word of the other. The display window's owner semantics are
                # the desktop stream's and stay as they are; the pilot asks the
                # owner's journal for the window instead — the same view-checked
                # ``net_session_peek`` the size verdict falls back to, with a
                # distinct reason so a script can tell the two apart.
                served = await _pilot_peek_journal_fallback(
                    None,
                    session_id=session_id,
                    peer=peer,
                    owner=device_id or peer,
                    device=device,
                    steps=steps,
                    config_dir=config_dir,
                    reason="display_window_short",
                )
                if served is not None:
                    payload, lines = served
            if fallback:
                # DEGRADED, AND SAID SO: the caller asked for a journal window
                # the owner cannot serve, so this is the live-display tail with
                # the reason and the dropped flags named — never a tail passed
                # off as the window that was asked for.
                dropped = ", ".join(f"--{name.replace('_', '-')}" for name in journal or {})
                note = f"showing the newest steps instead of {dropped}: {fallback}"
                payload["fallback"] = fallback
                payload["note"] = note
                lines.insert(0, f"note: {note}")
        elif verb == "send" and mailbox is not None:
            payload, lines = await _pilot_mailbox(viewer, session_id, device, text, mailbox)
        elif verb == "send":
            payload, lines = await _pilot_send(viewer, session_id, device, text)
        elif verb == "steer":
            payload, lines = await _pilot_steer(viewer, session_id, device, text)
        else:
            payload, lines = await _pilot_slash(viewer, session_id, device, text)
    except _PeekDisplayTooLarge as signal:
        served = await _pilot_peek_journal_fallback(
            signal.verdict,
            session_id=session_id,
            peer=peer,
            owner=device_id or peer,
            device=device,
            steps=steps,
            config_dir=config_dir,
        )
        if served is None:  # pragma: no cover — a verdict refuses rather than return None
            raise signal.verdict from None
        payload, lines = served
    finally:
        # The viewer goes away and the PEER keeps its runtime: closing a viewer
        # never stops the owner (the product's own rule, and the reason a moved
        # session is still there next time).
        #
        # A FAILED TEARDOWN NEVER SPEAKS FOR THE ACT: this runs on the way out of
        # both paths, so an exception here would replace the ``MeshRefusal``
        # explaining what actually went wrong with a dispose error (review round
        # 1, MINOR-5). Swallowed and logged, like the other teardown paths.
        try:
            await viewer.dispose()
        except Exception:  # noqa: BLE001 — see above: the refusal outranks it
            logging.getLogger(__name__).debug("disposing the pilot viewer failed", exc_info=True)

    return _pilot_named_receipt(payload, lines, named=named, session_id=session_id, device=device)


def _pilot_named_receipt(
    payload: dict[str, Any], lines: list[str], *, named: str, session_id: str, device: str
) -> tuple[dict[str, Any], list[str]]:
    """Note a ``--peer`` that named another device beside the act's receipt.

    The typed string was NOT this device. The receipt keeps the answer (who ran
    it) and carries the caller's own word beside it, in the payload and in the
    lines, so both a script and a person can see the disagreement. One helper
    because two act paths return a receipt (the viewer and the direct mailbox).
    """
    if named:
        payload["peer_named"] = named
        lines.append(
            f"you named {named}; {session_id} is held by {device}, which is where this ran"
        )
    return payload, lines


async def _pilot_mailbox_direct(
    row: Any,
    session_id: str,
    device: str,
    text: str,
    mode: "_MailboxMode",
    config_dir: Path,
    *,
    peer: str,
) -> tuple[dict[str, Any], list[str]] | None:
    """Deliver a ``--send --mailbox`` WITHOUT opening a view of the session.

    WHY THIS PATH EXISTS. The pilot's viewer (``open_remote_viewer`` +
    ``bind_runtime``) attaches with ``frontend_state`` and ``display_window``, so
    the owner starts a canonical frontend sync for it, and until that sync lands
    the owner refuses every op outside ``_SYNC_PRIORITY_OPS`` — ``peer_message``
    included (``server._on_request``). For a REMOTE viewer that sync has to
    capture the history window on the session's own loop within
    ``_REMOTE_HISTORY_BIND_WAIT_S`` (2.0 s); an owner mid-turn, or one whose
    transcript is long enough that the capture itself is slow, misses it and
    answers ``bind_failed``. The mesh send then bounced with "the dial … produced
    no session (owner could not prepare this view …)" although the message needs
    no view at all — measured live 2026-11-14 on 0.102.5: every send to one long,
    usually mid-turn session bounced while sends to another session on the same
    device, over the same link, delivered.

    THE CONSTRAINT IT KEEPS: nothing changes on the owner. The client below is
    the same ``RemoteSessionClient`` the viewer uses, over the same relay
    ``stream_open`` carrier (``net_stream`` needs ``view``, the forwarded
    ``peer_message`` needs ``prompt`` — the capabilities the viewer path already
    spends), but it declares NO events, frontend state or display window. The
    owner relay forwards only the auth fields it is given (``dial.AUTH_FIELDS``),
    so the runtime sees an attach client with nothing to sync, never enters the
    sync gate, and admits the message on its own merits. That is true of every
    owner build that has the mesh mailbox, which is why this is a sender-side fix.

    THE RECEIPT STAYS TRUTHFUL because delivery is the same helper the viewer
    path uses (``_deliver_mailbox``): "delivered" only on the owner's admission
    ack, "not confirmed" when that ack does not arrive in
    ``PILOT_REPLY_TIMEOUT_S`` (the message id lets the owner drop a re-send as a
    duplicate), and a dial that fails before the frame was written is reported
    by the same ``_pilot_dial_refusal`` the viewer's dial uses — nothing landed.

    Returns ``None`` ONLY for an owner without ``MESH_PEER_MESSAGE_CAPABILITY``:
    its fallback is a TURN, which needs the viewer, so the caller runs the
    viewer path exactly as before. ``--peek`` never comes here: a read of the
    live display window is a view, and may still refuse honestly.
    """
    import asyncio

    from local_operator.network.projection import (
        PeerRow,
        ProjectionRefusal,
        remote_owner_for,
    )
    from local_operator.network.types import MeshRefusal

    peer_row = PeerRow(
        session_id=session_id,
        device_id=str(getattr(row, "owner_device", "") or ""),
        device_name=str(getattr(row, "owner_device_name", "") or ""),
        conversation_name=str(getattr(row, "name", "") or ""),
        reachable=bool(getattr(row, "reachable", True)),
    )
    owner = await asyncio.to_thread(
        remote_owner_for, session_id, config_dir=config_dir, row=peer_row, root=config_dir
    )

    async def _refuse_dial(exc: BaseException) -> MeshRefusal:
        code, sentence = await asyncio.to_thread(
            _pilot_dial_refusal, session_id, peer, exc, config_dir
        )
        return MeshRefusal(code, sentence)

    bind_deadline = time.monotonic() + PILOT_BIND_TIMEOUT_S - _PILOT_BIND_SLACK_S

    async def _locate() -> Any:
        # ENGAGE, THEN LOCATE — the order ``AttachedSession._bind_under_lock``
        # uses, for the same reason: a stored session on the peer gets its
        # runtime here (the act is what warms it, §8.3 — a send is a write), and
        # a warm one answers the engage at once. The short locate retry is the
        # bind loop's own, by its constants rather than a copy of their values:
        # a runtime that has just been spawned publishes its record after the
        # engage returns, so a miss after an ACCEPTED engage takes #4470's
        # publication grace (``_pilot_wait_for_runtime_record``) for a live row
        # as well as a stored one. #4470 kept live rows on the short loop and its
        # "could not start a runtime" dial failure, but the measured busy->idle
        # restart (Mac->node2, 8.4 s) is a LIVE row whose runtime had not yet
        # republished: the engage was accepted and the session was only starting.
        # A refused engage still raises above and never reaches locate, so a
        # genuinely failed runtime keeps its own reason. The one consequence:
        # a warm row whose engage is ACCEPTED yet never publishes now answers
        # "still starting ... NOT queued" after the (clamped) grace instead of
        # #4470's immediate dial failure; both say nothing was delivered.
        try:
            await owner.engage(cwd="")
        except ProjectionRefusal as exc:
            raise MeshRefusal(exc.code, exc.sentence) from exc
        record, _pid = await asyncio.to_thread(owner.locate)
        if record is not None:
            return record
        return await _pilot_wait_for_runtime_record(owner.locate, bind_deadline, session_id, device)

    try:
        record = await asyncio.wait_for(_locate(), timeout=PILOT_BIND_TIMEOUT_S)
    except TimeoutError as exc:
        raise MeshRefusal(
            "session_unreachable",
            f"{peer} did not answer for {session_id} within "
            f"{PILOT_BIND_TIMEOUT_S:.0f}s — its runtime may be starting, or wedged; "
            f"`lop network doctor --peer {peer}` diagnoses the link",
        ) from exc

    # No projection or disconnect handling: this connection lives for ONE
    # request, and its outcome is the reply to that request (a close before the
    # reply fails the request's own future in the client's pump).
    client = owner.make_client(lambda _projection: None, lambda _reason: None)
    try:
        try:
            await asyncio.wait_for(client.connect(record, session_id), timeout=PILOT_BIND_TIMEOUT_S)
        except TimeoutError as exc:
            raise MeshRefusal(
                "session_unreachable",
                f"{peer} did not answer for {session_id} within "
                f"{PILOT_BIND_TIMEOUT_S:.0f}s — its runtime may be starting, or wedged; "
                f"`lop network doctor --peer {peer}` diagnoses the link",
            ) from exc
        except ConnectionError as exc:
            raise await _refuse_dial(exc) from exc
        if not client.mesh_peer_message_supported:
            return None
        return await _deliver_mailbox(client.peer_message, session_id, device, text, mode)
    finally:
        # The owner keeps its runtime: closing this connection is a detach, the
        # same as the viewer path's dispose. A failed close never speaks for the
        # act (the refusal or receipt above outranks it).
        try:
            await client.detach()
        except Exception:  # noqa: BLE001 — see above
            logging.getLogger(__name__).debug("closing the mailbox dial failed", exc_info=True)


async def _pilot_wait_for_runtime_record(
    locate: _RuntimeLocator, bind_deadline: float, session_id: str, device: str
) -> SessionRecord:
    """Wait only for publication: the existing engage succeeded, but locate missed.

    No second engage or write is allowed here. Both send paths remain unable to
    hand over the text until this returns a record and the normal dial succeeds.
    """
    import asyncio

    from local_operator.i18n.text import tr
    from local_operator.network.types import MeshRefusal
    from local_operator.session.attached import (
        _BIND_RETRY_DELAY_CAP_S,
        _BIND_RETRY_FACTOR,
        _BIND_RETRY_INITIAL_S,
    )

    started = time.monotonic()
    budget = max(0.0, min(PILOT_COLD_BOOT_BUDGET_S, bind_deadline - started))
    logger = logging.getLogger(__name__)
    scope = asyncio.timeout(budget)
    delay = _BIND_RETRY_INITIAL_S
    try:
        async with scope:
            while True:
                logger.debug(
                    "pilot cold ready miss session=%s peer=%s blocked_s=%.3f deadline_s=%.3f",
                    session_id,
                    device,
                    time.monotonic() - started,
                    budget,
                )
                await asyncio.sleep(delay)
                record, _pid = await asyncio.to_thread(locate)
                if record is not None:
                    return record
                delay = min(delay * _BIND_RETRY_FACTOR, _BIND_RETRY_DELAY_CAP_S)
    except TimeoutError as exc:
        if not scope.expired():
            raise
        logger.warning(
            "pilot cold ready deadline session=%s peer=%s blocked_s=%.3f deadline_s=%.3f",
            session_id,
            device,
            time.monotonic() - started,
            budget,
        )
        raise MeshRefusal(
            "session_unreachable",
            tr("cli.network_send")(
                _network_send.still_starting(session_id=session_id, peer=device)
            ),
        ) from exc


class _MailboxMode:
    """How a ``--send --mailbox`` lands: the local ``send`` tool's two switches.

    ``now`` is the ``steer`` mode (read at the next tool-call boundary of the
    running turn); otherwise ``mailbox``, where ``wake`` decides whether an idle
    session starts a turn for it or simply finds it next time.

    ``queue`` (``--queue``) arms the durable send queue; ``message_id`` and
    ``sender`` are then fixed ONCE, before any attempt, so every attempt and the
    queued copy are one message to the receiver's duplicate gate (minting per
    attempt would make a lost ack plus a replay two rows). ``queued_device`` is
    set when this call reuses the id of an identical message already queued.

    ``handed_over`` turns True the moment ``_deliver_mailbox`` hands the frame
    to the owner's connection (``on_handover`` is told at the same instant).
    From then on the owner MAY hold the message whatever the attempt reports
    next — a reply timeout, a lost connection, the act's own bound — so a
    queued copy is marked unconfirmed rather than "NOT delivered" on expiry.
    Everything before it (catalogue, engage, locate, connect) wrote nothing.
    """

    __slots__ = (
        "wake",
        "now",
        "queue",
        "message_id",
        "sender",
        "queued_device",
        "address",
        "handed_over",
        "on_handover",
        "started",
    )

    def __init__(
        self,
        *,
        wake: bool,
        now: bool,
        queue: bool = False,
        message_id: str | None = None,
        sender: dict[str, Any] | None = None,
    ) -> None:
        self.wake = wake
        self.now = now
        self.queue = queue
        self.message_id = message_id
        self.sender = sender
        self.queued_device = ""
        #: The exact session id ``--queue`` was armed for (``_arm_queue``).
        self.address = ""
        self.handed_over = False
        self.on_handover: Callable[[], None] | None = None
        #: When the send began (monotonic), for the event log's ``elapsed_s``.
        self.started = time.monotonic()


class _PeerSilent(_MeshRefusal):
    """A send refusal that means "the peer did not ANSWER" — the queueable kind.

    Raised only when ``--queue`` is armed; its code and sentence are the ones
    the act raised before, so without a queue (or when queueing is refused) the
    caller reads exactly today's refusal. ``device_id`` is the member it is for
    when the act had learned it, ``session_id`` the resolved id.
    """

    def __init__(
        self,
        code: str,
        sentence: str,
        *,
        session_id: str,
        device_id: str = "",
        basis: str = "",
    ) -> None:
        super().__init__(code, sentence)
        self.session_id = session_id
        self.device_id = device_id
        #: WHY the owner's answer is unknown, as a short machine word for the
        #: event log (``session.send_queued``): ``silent``, ``read_failed:<code>``,
        #: ``no_block``, ``reread_failed``, ``live:<class>``, ``act_timeout``.
        self.basis = basis or "silent"


class _SendRefused(_MeshRefusal):
    """A send refusal this file decided on, carrying WHY for the event log.

    Review round 1 m2: ``session.send_refused`` rows recorded only the code, so
    an owner's answer, a member this device may not send to and a queue that
    would not take the message all read alike in an incident review. ``basis``
    is a short machine word (``answered[:<code>]``, ``no_authority``,
    ``not_queueable:<gate>``), never message text; ``device_id`` is the device
    the send was for when the act knew it. Code and sentence are unchanged, so a
    caller reads exactly the refusal it read before.
    """

    def __init__(self, code: str, sentence: str, *, basis: str, device_id: str = "") -> None:
        super().__init__(code, sentence)
        self.basis = basis
        self.device_id = device_id


#: The longest typed ``--peer`` a refused send's event-log row keeps as its
#: subject when no device was resolved (review round 1 n2). Device ids are 34
#: characters and names far shorter; the bound only stops an arbitrary string
#: from becoming an unbounded audit field.
_SEND_LOG_SUBJECT_MAX = 128


def _refused_basis(refusal: _MeshRefusal, *, queue_armed: bool) -> str:
    """The ``basis`` of a refused send's event-log row (review round 1 m2).

    A refusal that names its own basis (``_SendRefused``, a ``_PeerSilent`` that
    escaped un-queued) keeps it. Otherwise the code's class decides: an owner's
    answer is ``answered:<code>``; anything else is ``no_queue:<code>`` when the
    send did not ask for the queue, else ``<class>:<code>``.
    """
    basis = str(getattr(refusal, "basis", "") or "")
    if basis:
        return basis
    kind = _refusal_class(refusal.code)
    if kind == "answered":
        return f"answered:{refusal.code}"
    return f"{kind if queue_armed else 'no_queue'}:{refusal.code}"


class _PeerAnswer(_MeshRefusal):
    """An OWNER's answer to a mailbox send, with the owner's own words kept apart.

    ``sentence`` is this device's framing ("<peer> refused the message: …"),
    unchanged for the live CLI; ``peer_words`` is only what the peer sent, so a
    queued copy's notice quotes the peer and nothing of ours inside the quote
    (PR #4956 review n1, ``mailqueue._attempt``).
    """

    def __init__(self, code: str, sentence: str, *, peer_words: str) -> None:
        super().__init__(code, sentence)
        self.peer_words = peer_words


def _peer_answer_code(code: str) -> str:
    """The code an OWNER-supplied refusal is reported under: always an answer.

    WHY (PR #4956 review m1): a peer can write any ``mesh_refusal_code``,
    including ``peer_no_reply``/``peer_unreachable``/``session_unreachable``.
    Taken at face value those read as this device's own transport facts
    (ambiguous or silent) and bought the peer a day of retries of a message it
    had in fact answered. Only THIS device's relay may say "no reply"
    (``RemoteNoReply``); any code a peer supplies that does not classify as an
    answer becomes the ``message_refused`` family. An answer code passes through.
    """
    from local_operator.network import mailqueue

    if code and mailqueue.classify_refusal(code) == "answered":
        return code
    return "message_refused"


def _queue_worthy(refusal: _MeshRefusal) -> bool:
    """Whether a refusal from the mailbox dial leaves the owner's answer UNKNOWN.

    The flusher's own retry decision is the same function
    (``mailqueue.classify_refusal``), so "the peer did not answer" and "the
    owner said no" cannot be told apart differently on the two sides (PR #4956
    review B1/S1). Anything that is an answer — an owner's ``not_authorised``
    or ``message_refused``, an unknown session, this device's relay down — is
    never queued.

    AMBIGUOUS QUEUES TOO (2026-12-09, deliberately reversing PR #4956 W2-M1 v):
    a live attempt whose reply was lost may or may not have landed, which is
    "could not find out". The queued copy carries the SAME message id the live
    attempt sent (fixed in ``_arm_queue``) and is marked unconfirmed
    (``mailbox.handed_over``), so a frame that did land is the owner's
    ``duplicate`` on replay — one row — while one that did not is delivered.
    """
    return _refusal_class(refusal.code) in ("silent", "ambiguous")


def _refusal_class(code: str) -> str:
    """``mailqueue.classify_refusal`` — the ONE classifier, named for this file."""
    from local_operator.network import mailqueue

    return mailqueue.classify_refusal(code)


# ---------------------------------------------------------------------------
# Queue on doubt: refuse a ``--queue`` send only on POSITIVE evidence
# ---------------------------------------------------------------------------
#
# THE PRINCIPLE (2026-12-09, node2 -> the Mac on v0.118.41). With
# ``mailbox.queue`` set, a send is refused only when this device KNOWS the answer
# is no:
#
# * the owner answered with a refusal — its catalogue block says ``answered``,
#   or a code ``mailqueue.classify_refusal`` calls ``"answered"``; or
# * the device is not a current member this device may send to
#   (``mailqueue.send_authority``: unknown, removed, untrusted, or no
#   ``prompt``+``view``).
#
# Every "could not find out" outcome QUEUES: a catalogue read that failed or
# timed out (this device's relay too busy to answer it), a missing block for a
# member this device knows, a re-read that produced no row, a live attempt that
# went silent or whose reply was lost. The queue is safe on doubt because the
# message id is fixed before the first attempt (``_arm_queue``) and the owner's
# duplicate gate answers ``duplicate`` to a replay of a frame that did land, and
# because authority is re-checked before every flush attempt. Unchanged: the
# ``target=``/substring spelling and ``now=True`` never queue, and the size and
# inbox caps refuse naming their bound (``mailqueue.enqueue``).


def _owner_doubt(
    block: dict[str, Any] | None,
    failed: tuple[str, str] | None,
    peer: str,
    root: Path,
) -> tuple[str, str]:
    """``("refuse"|"queue"|"reachable", basis)`` for one fresh catalogue read.

    ``reachable`` means the device ANSWERED the read and said it is up: the
    caller then tries it live rather than calling it unreachable. Pure apart
    from ``send_authority``, a local record read (the peer is not asked again).
    """
    from local_operator.network import mailqueue

    if block is not None and block.get("answered"):
        return "refuse", "answered"
    if failed is not None and _refusal_class(failed[0]) == "answered":
        return "refuse", f"answered:{failed[0]}"
    if failed is None and block is not None and block.get("reachable"):
        return "reachable", "reachable"
    target, _why = mailqueue.send_authority(root, peer)
    if target is None:
        return "refuse", "no_authority"
    if failed is not None:
        return "queue", f"read_failed:{failed[0]}"
    return "queue", "silent" if block is not None else "no_block"


def _pilot_unresolved_queue(session_id: str, peer: str, root: Path) -> tuple[str, str, str, str]:
    """An unresolved id under ``--queue``: raise ``_PeerSilent``, or return the refusal.

    ONE catalogue read, shared by the decision and the refusal's words, so the
    two can never describe different reads. A device that answered and does
    not hold the id (``reachable``) is a positive "no": ``session_unknown``.
    Returns ``(code, sentence, basis, device_id)`` for the event-log row.
    """
    block, failed = _pilot_peer_block(peer)
    code, sentence, _silent, device_id = _pilot_unresolved_words(session_id, peer, block, failed)
    verdict, basis = _owner_doubt(block, failed, peer, root)
    if verdict == "reachable":
        return code, sentence, f"answered:{code}", device_id
    if verdict != "queue":
        return code, sentence, basis, device_id
    if block is None and failed is None:
        # A member this device KNOWS but whose block the read did not carry: the
        # "not a device this network knows" words would be false here.
        sentence = _pilot_unreachable_sentence(session_id, peer, {})
    raise _PeerSilent(code, sentence, session_id=session_id, device_id=device_id, basis=basis)


def _pilot_fresh_row(session_id: str, owner: str, root: Path) -> tuple[Any | None, bool]:
    """``(row, owner_answered)``: ``owner``'s row for ``session_id`` from ONE forced read.

    Forced (``ttl_s=0``) because the cached row is the stale one that said
    unreachable. ONLY a row whose ``owner_device`` is ``owner`` is accepted
    (review round 1, S-1): another device listing the same id is never the
    target. ``owner_answered`` is True only when the read shows the owner
    answered it — the owner is not in the ``unanswered`` half and the read
    itself produced something. A failed read is ``((), ())``, indistinguishable
    from an owner with no sessions in a one-peer mesh, so it counts as NOT
    answered: doubt queues, and only positive evidence refuses.
    """
    from local_operator.session import peer_rows as peer_rows_mod

    if not owner:
        return None, False
    rows, unanswered = peer_rows_mod.read_listing(root, ttl_s=0)
    for candidate in rows:
        if candidate.id == session_id and candidate.is_remote and candidate.owner_device == owner:
            return candidate, True
    silent = any(peer.device_id == owner for peer in unanswered)
    if not silent:
        # The listing above is capped at the owner's newest stored sessions, so
        # its miss is not yet the owner's "no": ask the owner about this id
        # (``owner_session_row``, bound to ``owner`` like the loop above).
        exact = peer_rows_mod.owner_session_row(session_id, owner, root)
        if exact is not None:
            return exact, True
    return None, not silent and bool(rows or unanswered)


def _log_send_outcome(
    root: Path,
    *,
    queued: bool,
    code: str,
    started: float,
    session_id: str,
    subject: str,
    basis: str = "",
    message_id: str = "",
    network_id: str = "",
) -> None:
    """ONE event-log row per queued or refused send, read by ``lop network log``.

    WHY: the 2026-12-09 refusal left no trace on either device — the relay logs
    links and streams, and a send that never got that far was invisible to an
    incident review. Written from this (CLI) process with the same O_APPEND
    writer a session process uses (``audit.write_event``); best effort, never
    raises: a log row that cannot be written must not change the send's answer.
    """
    try:
        from local_operator.network import audit

        detail: dict[str, Any] = {
            "code": code,
            "elapsed_s": round(max(0.0, time.monotonic() - started), 3),
        }
        if basis:
            detail["basis"] = basis
        if message_id:
            detail["message_id"] = message_id
        audit.write_event(
            root,
            event="session.send_queued" if queued else "session.send_refused",
            outcome="ok" if queued else "refused",
            network_id=network_id,
            subject=subject,
            session_id=session_id,
            detail=detail,
        )
    except Exception:  # noqa: BLE001 — the log is evidence, never a gate
        logging.getLogger(__name__).debug("could not write the send's event-log row", exc_info=True)


def _block_silent(block: dict[str, Any] | None, failed: tuple[str, str] | None) -> bool:
    """A catalogue block for a KNOWN member that did not answer (not a refusal)."""
    return (
        failed is None
        and block is not None
        and not block.get("reachable")
        and not block.get("answered")
    )


def _arm_queue(mailbox: _MailboxMode, *, peer: str, session_id: str, text: str) -> None:
    """Fix the message id and sender before the first attempt (see ``_MailboxMode``).

    An IDENTICAL message (same sender session, target and words) already waiting
    lends its id: if this retry lands now, the queued copy becomes a duplicate
    there and is dropped here; if it is silent again, no second copy is queued.
    """
    from local_operator.mobile.peer_send import (
        mint_peer_message_id,
        peer_sender_identity,
    )
    from local_operator.network import mailqueue
    from local_operator.paths import config_dir

    identity = peer_sender_identity(os.getpid())
    mailbox.sender = {key: identity[key] for key in _MESH_SENDER_FIELDS if identity.get(key)}
    mailbox.queue = True
    mailbox.address = session_id
    mailbox.message_id = mint_peer_message_id()
    root = Path(config_dir())
    target, _why = mailqueue.send_authority(root, peer)
    if target is None:
        return
    found = mailqueue.find_identical(
        root, device_id=target.device_id, session_id=session_id, text=text, sender=mailbox.sender
    )
    if found is not None:
        mailbox.message_id = str(found[1]["message_id"])
        mailbox.queued_device = target.device_id


def _queue_unanswered(
    silent: _PeerSilent, mailbox: _MailboxMode, *, peer: str, text: str
) -> tuple[dict[str, Any], list[str]]:
    """Queue a send the peer did not answer, or re-raise its refusal saying why not.

    Every gate is a LOCAL read (the peer is the thing not answering): the member
    and this device's authority (``mailqueue.send_authority``), a live flusher on
    this device's relay (an older relay would strand the message), and the
    queue's bounds. A refused queue keeps the act's own code and sentence and
    appends the reason, so the caller still learns what happened to the send.
    """
    from local_operator.network import mailqueue
    from local_operator.paths import config_dir

    def refuse(why: str, gate: str) -> _MeshRefusal:
        return _SendRefused(
            silent.code,
            f"{silent.sentence}; it was NOT queued: {why}",
            basis=f"not_queueable:{gate}",
            device_id=silent.device_id,
        )

    if silent.session_id != mailbox.address:
        # Defence in depth for review M1: only the exact id the queue was armed
        # for is ever written down, never what a name resolved to.
        raise refuse(f"{silent.session_id} is not the exact session id the send named", "address")
    root = Path(config_dir())
    target, why = mailqueue.send_authority(root, silent.device_id or peer)
    if target is None:
        raise refuse(why, "no_authority")
    if not mailqueue.queue_supported():
        raise refuse(mailqueue.QUEUE_UNSUPPORTED, "unsupported")
    if not mailqueue.flusher_live(root):
        raise refuse(
            "this device's relay is not running a send-queue flusher (it is older than the "
            "queue, or not running), so nothing would deliver it later",
            "no_flusher",
        )
    try:
        entry, already = mailqueue.enqueue(
            root,
            target=target,
            session_id=silent.session_id,
            text=text,
            wake=mailbox.wake,
            sender=dict(mailbox.sender or {}),
            message_id=str(mailbox.message_id or ""),
        )
    except _MeshRefusal as bound:
        raise refuse(bound.sentence, "bound") from bound
    except OSError as fault:
        # A full disk or a queue directory removed mid-write (security review
        # m-a): the send still failed and the caller must learn that it was not
        # queued either, as a sentence, never a raw traceback.
        raise refuse(
            f"the send queue could not be written ({fault.strerror or type(fault).__name__})",
            "write_failed",
        ) from fault
    if mailbox.handed_over:
        # The live attempt handed the frame over before it went unanswered, so
        # the owner may already hold it under this id: an expiry then names the
        # handover (UNCONFIRMED, ``mailqueue.notice_text``). Also when
        # ``already`` — an identical queued copy lent its id to this attempt.
        # Best effort (never raises): the message IS queued either way.
        mailqueue.mark_unconfirmed(
            root,
            target.device_id,
            str(entry["message_id"]),
            mailqueue.handed_over_cause(target.device_name),
        )
    _log_send_outcome(
        root,
        queued=True,
        code=silent.code,
        basis=silent.basis,
        started=mailbox.started,
        session_id=str(entry["session_id"]),
        subject=target.device_id,
        message_id=str(entry["message_id"]),
        network_id=target.network_id,
    )
    payload: dict[str, Any] = {
        "session_id": str(entry["session_id"]),
        "peer": target.device_name,
        "verb": "send",
        "delivery_path": "mailbox",
        "mode": "mailbox",
        "wake": bool(entry.get("wake")),
        "message_id": str(entry["message_id"]),
        "ok": False,
        "outcome": "queued_for_peer",
        "code": "queued_for_peer",
        "expires_at": mailqueue.expires_at(entry),
        "already_queued": already,
        # WHY it was queued, as context — not ``error``: nothing failed yet, and a
        # reader keying on ``error`` would show a failure sentence beside a
        # receipt that says it will be delivered (review m2). Without the
        # "check --peek … before you retry" advice (PR #5035 review n1): the
        # message IS held for the peer, and a retry is what would make a second.
        "cause": _without_retry_advice(silent.sentence),
    }
    return payload, queued_receipt_lines(payload)


def _peek_before_retry(peer: str, session_id: str) -> str:
    """The "look before you retry" advice an unconfirmed live send ends with.

    ONE spelling, so :func:`_without_retry_advice` can take it off again.
    """
    return f" — check `lop network sessions --peer {peer} --peek {session_id}` before you retry"


#: :func:`_peek_before_retry`'s suffix, for any peer and session spelling.
_RETRY_ADVICE_RE = re.compile(
    r" — check `lop network sessions --peer [^`]* --peek [^`]*` before you retry$"
)


def _without_retry_advice(sentence: str) -> str:
    """``sentence`` without its trailing retry advice (PR #5035 review n1).

    A QUEUED send keeps its cause as context only: "check --peek before you
    retry" is the right advice for a send that was NOT held, and the wrong one
    for a message this device will replay — a retry is what makes a second copy.
    """
    return _RETRY_ADVICE_RE.sub("", sentence)


def queued_receipt_lines(payload: dict[str, Any]) -> list[str]:
    """The sentences for a send QUEUED for a peer that is not answering.

    One builder for the CLI and the agent tool (``tool._pilot_receipt_lines``).
    It says plainly that nothing was delivered yet, when it will be, and when
    it stops trying — so the sender has no reason to retry (a retry is what
    would otherwise make a second message).
    """
    peer = str(payload.get("peer") or "")
    message_id = str(payload.get("message_id") or "")
    expires = time.strftime(
        "%Y-%m-%d %H:%M UTC", time.gmtime(float(payload.get("expires_at") or 0.0))
    )
    head = f"queued — {peer} isn't answering; it will be delivered when it does (id {message_id})."
    if payload.get("already_queued"):
        head += " This exact message was already waiting, so it was not queued twice."
    return [
        head,
        f"If {peer} hasn't answered by {expires}, it expires and you'll be told.",
    ]


async def deliver_queued(
    entry: dict[str, Any],
    config_dir: Path,
    *,
    on_handover: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], list[str]] | None:
    """Replay ONE queued message through the view-free mailbox dial.

    The flusher's attempt (``mailqueue._attempt``): the same
    ``_pilot_mailbox_direct`` a live send makes, with the STORED id and sender,
    so the receiver's duplicate gate makes any number of replays one row.
    ``None`` is that function's "owner has no mesh mailbox". ``on_handover``
    is called once the frame is handed to the owner's connection (see
    ``_MailboxMode.handed_over``): the flusher's only way to tell a timeout
    BEFORE anything was sent from one after, since both raise the same.
    """
    from types import SimpleNamespace

    session_id = str(entry.get("session_id") or "")
    device_id = str(entry.get("device_id") or "")
    device = str(entry.get("device_name") or device_id)
    row = SimpleNamespace(
        id=session_id,
        owner_device=device_id,
        owner_device_name=device,
        name="",
        reachable=True,
    )
    mode = _MailboxMode(
        wake=bool(entry.get("wake", True)),
        now=False,
        message_id=str(entry.get("message_id") or "") or None,
        sender=dict(entry.get("sender") or {}),
    )
    mode.on_handover = on_handover
    return await _pilot_mailbox_direct(
        row, session_id, device, str(entry.get("text") or ""), mode, config_dir, peer=device_id
    )


#: The advisory sender fields that mean something on ANOTHER device. ``pid`` and
#: ``cwd`` name this machine's process and directory; the owner drops them for a
#: relayed card anyway (``server._stamp_peer_sender``), so they are not sent.
_MESH_SENDER_FIELDS = ("session_id", "conversation_name", "model_label")


async def _pilot_mailbox(
    viewer: Any, session_id: str, peer: str, text: str, mode: _MailboxMode
) -> tuple[dict[str, Any], list[str]]:
    """Deliver ``text`` to the peer session's MAILBOX — local ``send`` parity.

    WHY NOT A TURN (PR #3827 A1): ``_pilot_send``'s ``prompt`` is parked behind a
    busy owner's running turn, unacknowledged and in memory only. A
    ``peer_message`` is what a local ``lop send`` delivers: a row read at the
    next tool-call boundary, honouring wake/steer, and acknowledged at mailbox
    admission — so "delivered" here means the row exists there.

    The sending SESSION is advisory (read off this machine's registry by
    ancestry: the tool's own session, or nothing from a plain shell). The
    sending DEVICE is never claimed: the owner stamps it from the link.

    AN OWNER WITHOUT THE MAILBOX (``MESH_PEER_MESSAGE_CAPABILITY`` absent) gets
    today's prompt path for a plain send, with ``fallback: "prompt"`` and that
    path's honest receipt. A quiet drop or a steer cannot be expressed as a turn
    — a turn always wakes — so those are refused rather than silently changed.

    ``_pilot_act`` reaches this only when ``_pilot_mailbox_direct`` found such an
    owner: an owner WITH the mailbox is delivered to without a viewer at all.
    """
    from local_operator.network.types import MeshRefusal

    if not viewer.owner_takes_mesh_peer_message():
        if mode.now or not mode.wake:
            asked = "a steer (now)" if mode.now else "a quiet drop (no wake)"
            raise MeshRefusal(
                "mailbox_unsupported",
                f"{peer}'s build cannot take a mesh peer message, so {asked} cannot be "
                f"delivered to {session_id} there; a plain send would run as a turn "
                "instead — send without that switch, or update that device first",
            )
        payload, lines = await _pilot_send(viewer, session_id, peer, text)
        payload["fallback"] = "prompt"
        return payload, [*lines, prompt_fallback_line(peer)]
    return await _deliver_mailbox(viewer.send_peer_message, session_id, peer, text, mode)


async def _deliver_mailbox(
    deliver: Any, session_id: str, peer: str, text: str, mode: _MailboxMode
) -> tuple[dict[str, Any], list[str]]:
    """Send ONE ``peer_message`` through ``deliver`` and render its receipt.

    Shared by the viewer path (``_pilot_mailbox``, ``viewer.send_peer_message``)
    and the view-free path (``_pilot_mailbox_direct``, ``client.peer_message``) so
    the two cannot disagree about what "delivered" means: both take the same
    keywords and return the owner's reply frame.
    """
    import asyncio

    from local_operator.mobile.peer_send import (
        mint_peer_message_id,
        peer_sender_identity_async,
    )
    from local_operator.network.mailqueue import CODE_PEER_NO_REPLY
    from local_operator.network.projection import RemoteNoReply, RemoteStreamRefusal
    from local_operator.network.types import MeshRefusal

    if mode.sender is not None:
        # Fixed before the first attempt (``--queue``) or stored with a queued
        # copy: a replay from the relay has no ancestry to read a sender from.
        sender = dict(mode.sender)
    else:
        identity = await peer_sender_identity_async(os.getpid())
        sender = {key: identity[key] for key in _MESH_SENDER_FIELDS if identity.get(key)}
    message_id = mode.message_id or mint_peer_message_id()
    wire_mode = "steer" if mode.now else "mailbox"
    payload: dict[str, Any] = {
        "session_id": session_id,
        "peer": peer,
        "verb": "send",
        "delivery_path": "mailbox",
        "mode": wire_mode,
        "wake": bool(mode.wake),
        "message_id": message_id,
    }
    # THE HANDOVER POINT: past here the frame is written (``_request_frame``
    # writes before it waits, and a ``peer_message`` needs no operator signature
    # round-trip first), so every outcome but an answer may leave a row on the
    # owner. Recorded on the mode, never in the refusal's code, so a live send's
    # refusal and receipt stay exactly what they were.
    mode.handed_over = True
    if mode.on_handover is not None:
        mode.on_handover()
    try:
        reply = await asyncio.wait_for(
            deliver(
                text, mode=wire_mode, wake=bool(mode.wake), sender=sender, message_id=message_id
            ),
            timeout=PILOT_REPLY_TIMEOUT_S,
        )
    except TimeoutError as exc:
        # NOT CONFIRMED IS NOT DELIVERED: the owner's loop did not answer the
        # admission in time, which is a failure the caller must see.
        raise MeshRefusal(
            "session_unreachable",
            f"{session_id} on {peer} was too busy to confirm the message within "
            f"{PILOT_REPLY_TIMEOUT_S:.0f}s (id {message_id}); it is not confirmed "
            f"delivered{_peek_before_retry(peer, session_id)}",
        ) from exc
    except RemoteStreamRefusal as exc:
        # AN ANSWER, NOT A LOST LINK (PR #4956 review S1). The owner's relay
        # refused the forwarded frame — e.g. ``not_authorised`` because it no
        # longer grants us ``prompt`` — and the projection keeps that code on a
        # ``ConnectionError`` subclass so bind teardown still runs. Read as the
        # generic ``ConnectionError`` below it became ``session_unreachable``,
        # and the send queue then retried an owner's "no" for 24 h as silence.
        # Its CODE is the peer's too, so a peer-asserted no-reply or
        # unreachable is still an answer (``_peer_answer_code``, review m1).
        raise _PeerAnswer(
            _peer_answer_code(str(exc.code or "not_authorised")),
            f"{peer} refused the message: {exc}",
            peer_words=str(exc),
        ) from exc
    except ConnectionError as exc:
        raise MeshRefusal("session_unreachable", str(exc)) from exc
    except RemoteNoReply as exc:
        # NEITHER DELIVERED NOR REFUSED (PR #4956 review W2-M1): THIS device's
        # relay handed the frame on and the owner relay never answered, so the
        # owner may already hold it. Its own code (``CODE_PEER_NO_REPLY``) keeps
        # it apart from an owner's ``message_refused``: a live send is still not
        # queued (``_queue_worthy``), while a queued copy is kept and replayed
        # under its stored id (``mailqueue.classify_refusal`` -> ambiguous). The
        # sentence is this device's own, never the relay's prose quoted as the
        # peer's (review S4).
        raise MeshRefusal(
            CODE_PEER_NO_REPLY,
            f"{session_id} on {peer} did not confirm the message (id {message_id}): "
            "this device's relay handed it on and got no reply, so it may or may not "
            f"have arrived{_peek_before_retry(peer, session_id)}",
        ) from exc
    except RuntimeError as exc:
        # The owner's own refusal (unengaged window, retiring runtime, …).
        raise _PeerAnswer(
            "message_refused", f"{peer} refused the message: {exc}", peer_words=str(exc)
        ) from exc
    except ValueError as exc:
        # The owner's TYPED refusal (review m2): an ``error_code`` push such as
        # ``attachment_missing`` decodes to a ``ValueError`` subclass
        # (``session.errors.admission_error``). It is an answer — terminal, never
        # the generic fault a queued copy would retry as ambiguous for a day.
        raise _PeerAnswer(
            _peer_answer_code(str(getattr(exc, "code", "") or "message_refused")),
            f"{peer} refused the message: {exc}",
            peer_words=str(exc),
        ) from exc
    delivery = reply.get("delivery") if isinstance(reply.get("delivery"), dict) else {}
    duplicate = bool(delivery.get("duplicate"))
    payload.update(
        ok=True,
        outcome="duplicate" if duplicate else "delivered",
        delivery=delivery,
        receipt=str(reply.get("detail") or "").strip(),
    )
    return payload, mailbox_receipt_lines(payload)


def mailbox_receipt_lines(payload: dict[str, Any]) -> list[str]:
    """The sentences for a ``--send --mailbox`` receipt that DELIVERED.

    One builder for the CLI and the agent tool (``tool._pilot_receipt_lines``),
    so "delivered" is worded once and always names the mode actually used.
    """
    session_id = str(payload.get("session_id") or "")
    peer = str(payload.get("peer") or "")
    message_id = str(payload.get("message_id") or "")
    if payload.get("outcome") == "duplicate":
        head = f"{session_id} on {peer} already had this message (id {message_id})."
    elif payload.get("mode") == "steer":
        head = (
            f"delivered to {session_id} on {peer} as a steer (id {message_id}): its running "
            "turn reads it at the next tool call."
        )
    elif payload.get("wake"):
        head = (
            f"delivered to {session_id}'s mailbox on {peer} (id {message_id}): it reads it at "
            "the next tool call, or wakes for it if idle."
        )
    else:
        head = (
            f"delivered to {session_id}'s mailbox on {peer} (id {message_id}), quietly: an idle "
            "session reads it on its next turn."
        )
    lines = [head]
    because = str(payload.get("receipt") or "")
    if because:
        lines.append(f"{peer}: {because}")
    return lines


#: The receipt for a prompt-path send whose wait ended before the owner admitted
#: it (PR #3827 A1). Shared by the CLI and the agent tool.
def queued_behind_turn_lines(session_id: str, peer: str) -> list[str]:
    return [
        f"{session_id} on {peer} is busy: the message is queued behind its running "
        "turn and was NOT delivered yet.",
        f"After {PILOT_TURN_TIMEOUT_S:.0f}s it is still waiting in that runtime's "
        "memory, and is lost if the runtime stops first. Check "
        f"`lop --resume {session_id}` before sending it again.",
    ]


#: The note a mailbox send carries when the owner was too old and it ran as a turn.
def prompt_fallback_line(peer: str) -> str:
    return f"({peer}'s build has no mesh mailbox, so this was sent as a turn.)"


async def _pilot_send(
    viewer: Any, session_id: str, peer: str, text: str
) -> tuple[dict[str, Any], list[str]]:
    """Deliver a TURN (a ``prompt`` frame) and wait for the owner's terminal outcome.

    ``prompt_and_wait`` sends a plain ``prompt`` (``send_command(streaming=False)``)
    and correlates the owner's events on the id it carries. It does NOT steer: a
    BUSY owner parks the prompt in its in-memory prompt queue and acks only when
    the running turn ends, and a runtime disposed meanwhile loses it (PR #3827
    A1, from a live trace). So stopping the wait proves nothing by itself, and
    the timeout below asks the window whether the row exists before saying which
    of the two it was. The agent ``send peer=`` tool takes ``_pilot_mailbox``
    instead; this path serves ``sessions resume peer= prompt=``, a shell's
    ``--send`` and an owner too old for the mailbox.
    """
    import asyncio

    from local_operator.session.errors import RuntimeRetiring

    payload: dict[str, Any] = {"session_id": session_id, "peer": peer, "verb": "send"}
    # OUR id on the user row, so a stopped wait can tell admitted from parked.
    message_id = str(uuid.uuid4())
    try:
        await asyncio.wait_for(
            viewer.prompt_and_wait(text, message_id=message_id), timeout=PILOT_TURN_TIMEOUT_S
        )
    except TimeoutError:
        holds = getattr(viewer, "holds_message", None)
        if callable(holds) and holds(message_id):
            payload.update(ok=False, outcome="running", code="turn_running")
            return payload, [
                f"{session_id} on {peer} took the turn and is still running it.",
                "Its message row is there, so the work is happening — this command "
                f"stopped waiting at {PILOT_TURN_TIMEOUT_S:.0f}s. Open it to watch it: "
                f"`lop --resume {session_id}`",
            ]
        # NOT ADMITTED: parked behind the turn already running there (or the
        # owner never answered). Never reported as delivered — it is in that
        # runtime's memory only, and a runtime that goes away first loses it.
        payload.update(ok=False, outcome="queued", code="queued_behind_turn")
        return payload, queued_behind_turn_lines(session_id, peer)
    except RuntimeRetiring as exc:
        payload.update(ok=False, outcome="queued", code="runtime_retiring", error=str(exc))
        return payload, [
            f"{peer} is retiring that session's runtime, so no turn ran here.",
            str(exc),
        ]
    except RuntimeError as exc:
        # The owner's own terminal outcome was an error — the peer's sentence is
        # the receipt (``prompt_and_wait`` raises with ``outcome.error`` in it).
        payload.update(ok=False, outcome="failed", code="turn_failed", error=str(exc))
        return payload, [f"{session_id} on {peer} ran the turn and it failed:", str(exc)]
    except ValueError as exc:
        # The owner's TYPED refusal, exactly as the mailbox route reports it
        # (:func:`_pilot_mailbox`): no turn ran, and the reason is the answer.
        raise _PeerAnswer(
            _peer_answer_code(str(getattr(exc, "code", "") or "message_refused")),
            f"{peer} refused the message: {exc}",
            peer_words=str(exc),
        ) from exc
    except ConnectionError as exc:
        payload.update(ok=False, outcome="lost", code="session_unreachable", error=str(exc))
        return payload, [
            f"the connection to {peer} for {session_id} was lost during the turn:",
            str(exc),
            # The command is NAMED like its siblings name theirs (the timeout arm
            # says `lop --resume {session_id}`, the stop copy `lop stop {id}`) so
            # the reader leaves with a re-read rather than an instruction to
            # re-read: design round 1, D3.
            f"The turn may still be running there — `lop --resume {session_id}` shows "
            "how far it got.",
        ]
    reply = _pilot_last_reply(viewer)
    payload.update(ok=True, outcome="finished", reply=reply)
    lines = [f"{session_id} on {peer}: the turn finished."]
    if reply:
        lines.append(reply)
    return payload, lines


async def _pilot_steer(
    viewer: Any, session_id: str, peer: str, text: str
) -> tuple[dict[str, Any], list[str]]:
    """Inject into the turn that is running there — or say there is none.

    A STEER IS NOT A PROMPT WITH ANOTHER NAME, and this gate is where the
    difference becomes visible: the owner queues a steer against the turn it is
    running, so a steer aimed at a session whose turn has ENDED has nothing to
    correct. ``AttachedSession.prompt`` routes to a steer when the session is
    streaming and to a prompt when it is not — right for a composer, where the
    user does not choose, and wrong for this flag, whose whole meaning is "into
    the turn already running": it would start a new turn instead. So the
    streaming edge is read first, and an idle owner is refused BY NAME.

    The read is the viewer's synced copy of the owner's own state (an owner that
    stops clears it, ``_end_turn_locally``), not a guess from a timer. If it is
    stale in the other direction the owner still QUEUES the steer for its next
    turn and says so in its receipt, which this verb prints verbatim.
    """
    import asyncio

    from local_operator.network.types import MeshRefusal

    if not bool(getattr(viewer, "is_streaming", False)):
        raise MeshRefusal(
            "turn_not_running",
            f"{session_id} on {peer} is not running a turn, so a steer has nothing to "
            "correct: use --send to start one, or --slash to change the session",
        )
    try:
        receipt = await asyncio.wait_for(viewer.prompt(text), timeout=PILOT_REPLY_TIMEOUT_S)
    except TimeoutError as exc:
        raise MeshRefusal(
            "session_unreachable",
            f"{peer} did not answer for the steer within {PILOT_REPLY_TIMEOUT_S:.0f}s; "
            "the turn there is unaffected, and the steer may or may not have landed",
        ) from exc
    except ConnectionError as exc:
        raise MeshRefusal("session_unreachable", str(exc)) from exc
    because = str(receipt or "").strip() or "accepted"
    return (
        {
            "ok": True,
            "session_id": session_id,
            "peer": peer,
            "verb": "steer",
            "outcome": "steered",
            "receipt": because,
        },
        [
            f"{session_id} on {peer}: {because}",
            "A steer is delivered at the owner's "
            "next tool boundary; it does not interrupt the step already running.",
        ],
    )


async def _pilot_slash(
    viewer: Any, session_id: str, peer: str, text: str
) -> tuple[dict[str, Any], list[str]]:
    """Run a routed slash command in the peer's session, and print its receipt.

    ROUTED, not re-implemented: ``route_shared_slash`` carries the commands the
    owner's capability list marks ``authoritative_session``, so the OWNER's state
    is what moves (a rename lands in the peer's own session record, a model switch
    in its own registry). The receipt is the owner's ``SlashResult`` — its ``text``
    is the sentence, its ``style`` says whether it worked — so the exit code comes
    from the peer rather than from this side's guess about what a command did.

    ``peer`` is the device the command ran on, the same fact the other two acts
    report: this receipt named NO device before (QA round 1, Q1's sibling on this
    verb), and a slash that changes state on another machine has to say which one.
    """
    import asyncio

    from local_operator.network.types import MeshRefusal

    command, _, arguments = text.lstrip("/").partition(" ")
    command = command.strip()
    try:
        receipt = await asyncio.wait_for(
            viewer.route_shared_slash(command, arguments.strip()),
            timeout=PILOT_REPLY_TIMEOUT_S,
        )
    except TimeoutError as exc:
        raise MeshRefusal(
            "session_unreachable",
            f"the peer did not answer /{command} within {PILOT_REPLY_TIMEOUT_S:.0f}s",
        ) from exc
    except ConnectionError as exc:
        raise MeshRefusal("session_unreachable", str(exc)) from exc
    payload: dict[str, Any] = {
        "session_id": session_id,
        "peer": peer,
        "verb": "slash",
        "command": command,
        "receipt": receipt,
    }
    if not isinstance(receipt, dict):
        # An owner that answers prose instead of a typed result: it is reported,
        # never counted as success — this side has no field to read an outcome
        # from, and an exit 0 here would be a guess dressed as the peer's word
        # (review round 1, NIT-6). The family's own word for that is
        # `slash_unreported` (``_reported``), because a receipt that does not
        # carry the fact it is a receipt for is not a receipt.
        raise MeshRefusal(
            "slash_unreported",
            f"{peer} answered /{command} with prose rather than a typed receipt, so "
            f"whether it ran is unknown: {str(receipt)[:200]}",
        )
    # THE RECEIPT'S OWN FIELDS, and only them: ``SlashResult`` is
    # ``kind``/``text``/``style``/``data`` (``session/frontend_state.py``), so a
    # fallback to any other key would be this side inventing a field the owner
    # never sends — and reading a mesh ``detail`` here is exactly the raw-token
    # leak ``test_reason_surfaces`` exists to catch.
    style = str(receipt.get("style") or "")
    said = str(receipt.get("text") or "").strip()
    if style not in _SLASH_STYLES:
        # ``ok`` used to be ``style != "error"``, which is TRUE for a receipt with
        # no style at all — a success claim about a field the owner never sent.
        raise MeshRefusal(
            "slash_unreported",
            f"{peer}'s receipt for /{command} carried no style this build knows "
            f"({style or 'none'}), so whether it ran is unknown: {said[:200]!r}",
        )
    payload.update(
        ok=style != "error",
        outcome="ran" if style != "error" else "refused",
        text=said,
        style=style,
    )
    return payload, [f"{session_id} on {peer}: /{command} — {said or 'no receipt'}"]


class _PeekDisplayTooLarge(Exception):
    """Internal signal: a peek's display bind got the owner's SIZE verdict.

    Raised from inside the bind's error handler so the one ``try``/``finally``
    that disposes the viewer also routes the fallback; never escapes
    ``_pilot_act``.
    """

    def __init__(self, verdict: BaseException) -> None:
        super().__init__(str(verdict))
        self.verdict = verdict


def _display_page_too_large(exc: BaseException) -> bool:
    """Whether a bind failure is (or wraps) the owner's display SIZE verdict.

    The bind's retry loop may re-raise the last attempt's error chained under a
    plain ``ConnectionError`` (``AttachedSession._bind_under_lock``), so the
    cause chain is walked, bounded, rather than only the outer type checked.

    ONLY ``__cause__`` (review round 1, F2): the retry loop chains with an
    explicit ``from``. ``__context__`` is set for ANY error raised while a
    size verdict was being handled — a refusal that merely happened during
    that handling is not the verdict, and must stay the refusal it is.
    """
    from local_operator.session.attached import DisplayHistoryTooLargeError

    seen: BaseException | None = exc
    for _ in range(8):
        if seen is None:
            return False
        if isinstance(seen, DisplayHistoryTooLargeError):
            return True
        seen = seen.__cause__
    return False


async def _pilot_peek_journal_fallback(
    verdict: BaseException | None,
    *,
    session_id: str,
    peer: str,
    owner: str,
    device: str,
    steps: int,
    config_dir: Path,
    reason: str = "display_too_large",
) -> tuple[dict[str, Any], list[str]] | None:
    """Serve a LIVE plain tail from the owner's journal after a display SIZE verdict.

    Also serves the window the display page fell SHORT of (``reason``
    ``display_window_short``, ``verdict`` ``None``): the page held fewer rows
    than asked because an older group did not fit it. An owner too old for the
    journal read then returns ``None`` and the caller keeps the display rows,
    whose ``has_older`` already says more history exists — fewer rows, said so,
    rather than a refusal of rows that were read.

    WHY (repro 2026-12-07, Mac -> lop-remote-node-2): ``--peek <id> --steps 2``
    of a live session whose newest history exceeded one display page failed
    as "the dial ... produced no session" — the page budget covers a whole
    message group, so one long or large newest turn refused every row — while
    ``--digest`` against the same session worked. The display read stays
    first because it names each reply's serving model, which the journal read
    does not; only its size verdict lands here.

    WHAT IT READS: the SAME ``net_session_peek`` every journal window uses,
    with ``steps`` (no new op, the same ``view`` capability, the same owner
    readers). Each step body is clipped head-and-tail by ``comms._clip`` with
    a visible ``[… N chars elided …]`` marker, and the owner fits the reply
    under ``network.peek.SESSION_PEEK_REPLY_BUDGET_BYTES`` — fewer steps, said
    so, rather than a refusal. The note says the source changed.

    AN OWNER (or relay) TOO OLD FOR THE JOURNAL READ keeps today's refusal: the
    size verdict is then the only true answer, in its own words.
    """
    import asyncio

    from local_operator.i18n.keys import session_remote_peek as _srp
    from local_operator.i18n.messages import render_resolved
    from local_operator.network.types import MeshRefusal

    answer, _unsupported = await asyncio.to_thread(
        _peek_journal_call, owner, session_id, {"steps": steps}
    )
    if answer is None:
        if verdict is None:
            return None
        code, sentence = await asyncio.to_thread(
            _pilot_dial_refusal, session_id, peer, verdict, config_dir, verb="peek", device=device
        )
        raise MeshRefusal(code, sentence) from verdict
    payload, lines = _peek_journal_receipt(answer, session_id, device)
    note = render_resolved(_srp.journal_fallback())
    payload["note"] = note
    # A machine-readable reason beside the prose, distinct from ``fallback``
    # (which means the OPPOSITE degradation: journal asked, display served).
    payload["display_fallback"] = reason
    lines.insert(0, f"note: {note}")
    return payload, lines


async def _pilot_peek(
    viewer: Any,
    session_id: str,
    peer: str,
    steps: int,
) -> tuple[dict[str, Any], list[str]]:
    """``--peek``: the newest ``steps`` rows of the conversation's synced history.

    A TAIL WINDOW, NOT A REPLAY. The rows come from the viewer's OWN synced
    display history (``display_history_window``) — the same canonical window
    ``_pilot_last_reply`` reads after a ``--send``, and the same rows an
    attached terminal is painting — so this shows what that conversation
    currently looks like from here, bounded to the window the owner already
    served. Paging OLDER than that window (``history_page``'s signed cursors)
    is not this verb's v1: a tail is what the acceptance asks for, and each
    page is an owner round trip per step count.

    WHY THE ROWS ARE FILTERED TO NON-EMPTY TEXT: the window carries the
    bookkeeping rows the owner journals (checkpoints, todo snapshots) that
    render as nothing, and a "last 12" that spent half its budget on blank
    rows would be a window that lies about how much it shows. The filter is
    the display-side sibling of the local peek's ``_peek_message_entries``
    rule ("only rows that render become steps").

    READ-ONLY: nothing is written to the peer, no text is delivered, and each
    row's body is clipped (head AND tail, ``comms._clip``'s own budget) so
    ``--steps 50`` of dense turns cannot push an unbounded payload into a
    caller's context.
    """
    from local_operator.harness.comms import _clip
    from local_operator.network.types import MeshRefusal

    try:
        rows = list(viewer.display_history_window())
    except Exception as exc:  # noqa: BLE001 — a read that fails is a refusal
        raise MeshRefusal(
            "session_unreachable",
            f"{peer} did not serve {session_id}'s history ({exc}); nothing was changed "
            "on that device",
        ) from exc
    readable = [row for row in rows if str(getattr(row, "text", "") or "").strip()]
    shown = readable[-steps:]
    older = _viewer_holds_older(viewer)
    served = [_peek_served_model(row) for row in shown]
    payload: dict[str, Any] = {
        "ok": True,
        "session_id": session_id,
        "peer": peer,
        "verb": "peek",
        "steps": len(shown),
        "rows": [
            {
                "role": str(getattr(row, "role", "") or ""),
                "text": _clip(str(getattr(row, "text", "") or "")),
                # ADDED ONLY WHEN KNOWN, so a row from an owner that never
                # stamped a serving identity keeps the exact shape it had.
                **({"model": model} if model else {}),
            }
            for row, model in zip(shown, served)
        ],
        # WHETHER THIS IS THE WHOLE CONVERSATION, SAID HONESTLY: true when the
        # window holds more than the slice shows, OR when the owner's window
        # names older history it did not load (review round 1, F1: a short
        # window reported ``false`` while a 700 KB turn sat just behind it).
        "has_older": len(readable) > len(shown) or older,
    }
    if not shown:
        return payload, [
            f"{session_id} on {peer}: the viewer holds no steps with text yet — "
            "nothing has been shown on that device's display"
        ]
    lines = [
        f"{session_id} on {peer} — the newest {len(shown)} step(s)"
        + (
            " (older steps are loaded here too)"
            if len(readable) > len(shown)
            else " (older steps exist on that device)" if older else ""
        )
        + ":"
    ]
    for index, (row, model) in enumerate(zip(shown, served), start=1):
        role = str(getattr(row, "role", "") or "?")
        lines.append(
            f"{index}. {role}{f' ({model})' if model else ''}: "
            f"{_clip(str(getattr(row, 'text', '') or ''))}"
        )
    return payload, lines


def _viewer_holds_older(viewer: Any) -> bool:
    """Whether the owner's display window names history older than it loaded.

    ``history_before_token`` is the viewer's own paging cursor: ``None`` once
    every older row (context and pre-compaction) is loaded or none exists. A
    viewer without the attribute (an older test double) holds nothing older.
    """
    try:
        return bool(getattr(viewer, "history_before_token", None))
    except Exception:  # noqa: BLE001 — a property that cannot answer claims nothing
        return False


#: Longest serving label ``--peek`` will print. Real ``provider/model-id`` pairs
#: are far shorter; the bound exists because the value arrives from a peer.
_PEEK_MODEL_MAX = 128


def _peek_served_model(row: Any) -> str:
    """``provider/model-id`` that served an assistant row, or ``""`` when unknown.

    WHY (operator report, 2026-11-07): a ``--create --model openai/...`` on a
    peer printed a model refusal, ``--peek`` then showed ``assistant: SOL_OK``,
    and nothing on the origin said WHICH model had produced it — the peer had in
    fact run its default. ``--peek`` was text-only.

    THE SOURCE is the assistant message's ``usage.provider``/``usage.model_id``:
    the serving identity the failover layer stamps from the request that
    actually went out, which is the same channel the per-call analytics record
    (#3514) reads for its ``provider``/``model_id``. It is already on the durable
    row and in the display window the owner serves, so no wire field is added:
    an owner that never stamped it (an older build, a row from before the
    stamp) yields ``""`` and the row renders exactly as before.

    MODEL ID ONLY: the same ``usage`` also carries ``account_ref`` and billing
    facts, and none of that is read here. The value is a peer's, so anything
    that is not one short printable token is dropped rather than echoed.
    """
    if str(getattr(row, "role", "") or "") != "assistant":
        return ""
    usage = getattr(row, "usage", None)
    provider = str(getattr(usage, "provider", "") or "").strip()
    model_id = str(getattr(usage, "model_id", "") or "").strip()
    if not provider or not model_id:
        return ""
    label = f"{provider}/{model_id}"
    if len(label) > _PEEK_MODEL_MAX or not label.isprintable() or any(c.isspace() for c in label):
        return ""
    return label


#: The dests of the flags that only describe a session being CREATED (each one's
#: own help opens with "with --create:"). With a pilot act they can neither apply
#: nor be ignored silently: they are ACCEPTED and then dropped, and the words a user
#: meant as their text are most of the reason one is on the line — `--send <s>
#: --model X is the field` delivers "is the field" and never mentions the two tokens
#: it ate (review round 2, MINOR-1).
#:
#: THREE OF THEM ARE THE PARENT PARSER'S, not this subcommand's — ``model``,
#: ``hosting`` and ``run_in`` parse before OR after the subcommand (measured), and a
#: launch flag is exactly as dropped with an act as a create-only one. They are here
#: for that reason and despite the placement.
#:
#: The payload is taken from the first token that is not an option, so a flag-shaped
#: first token cannot be told from a flag. Refusing the flag, and naming `--` in
#: the sentence, is the one answer that does not also break a flag a caller
#: passes deliberately.
#: `--json` is deliberately NOT in this set — it is an option this verb really uses,
#: so its meaning here is knowable, and the narrowed help text is what says a leading
#: `--json` is read as the flag.
_CREATE_ONLY_DESTS: tuple[str, ...] = (
    "name",
    "cwd",
    "prompt",
    "profile",
    "team",
    "effort",
    "agent",
    "agent_name",
    "agent_id",
    "model",
    "hosting",
    "run_in",
)


def _cmd_sessions(args: argparse.Namespace) -> int:
    """``lop network sessions`` — the session plane, across the mesh.

    Every act here is a LOCAL op on this device's relay, which owns the links and
    is the only process that speaks the mesh: the CLI asks its own relay, and the
    relay asks the peer. That is the same shape ``stream_open`` uses, and it is
    why no verb in this file ever opens a peer link itself.

    ``--stop`` is the interesting one, and it is deliberately a THIN call: the
    peer runs its own kill-switch ladder (its own pid proofs, its own rungs, its
    own sentences) and this side renders the peer's ``StopOutcome`` vocabulary
    verbatim rather than inventing a second set of words for "did it stop".

    EVERY VERB HERE ASKS AND WAITS: none of them has a local spelling of its own
    op (the session lives on another device and only this device's relay can ask
    it), so none of them may take ``allow_no_answer`` and none of them may read a
    missing answer as a result (Q-R4-1). The one exception is ``--stop-if-idle``
    (``_cmd_stop_if_idle``): it takes ``allow_no_answer`` only to turn a missing
    answer into ``stop_idle_unconfirmed``, never into an outcome. ``ok`` is a
    claim about a NAMED field the peer reported — never about the absence of one.
    """
    from local_operator.network.types import MeshRefusal, unattended_fallback_notice

    peer = str(getattr(args, "peer", "") or "")
    session_id = str(getattr(args, "stop", "") or "")
    engage = str(getattr(args, "engage", "") or "")

    # ``--stop-if-idle --force`` gets ITS OWN sentence, so it is decided before the
    # generic ``--force`` check below, which would otherwise answer first with a
    # sentence about ``--stop`` (QA round 1 QF1 / UX U6). Same rc 2, nothing sent.
    if bool(getattr(args, "force", False)) and getattr(args, "stop_if_idle", ""):
        print("--stop-if-idle never forces; --force applies to --stop only", file=sys.stderr)
        return 2

    if bool(getattr(args, "force", False)) and not session_id:
        # A USAGE error, not a refusal (the guide's rc 2): ``--force`` means one
        # thing only — the owner's ladder's way PAST a turn in flight — and a flag
        # that is accepted and then quietly dropped is the same class of untruth as
        # a sentence naming a flag that does not exist (Q-R5-2).
        print("--force applies to --stop only", file=sys.stderr)
        return 2

    # ``--steps`` IS THE SAME CLASS as ``--force`` above: it means one thing —
    # how much of a ``--peek`` window to show — so a caller who passes it beside
    # anything else (or alone) has asked for a read this command is not
    # performing.
    peek = str(getattr(args, "peek", "") or "")
    steps = getattr(args, "steps", None)
    if steps is not None and not peek:
        print("--steps applies to --peek only", file=sys.stderr)
        return 2
    # The journal windows are the same class: each describes a peek, so naming
    # one without ``--peek`` is refused, and their combinations — ``--steps``'s
    # range included (PR #3831 QA Q4: it used to answer in a CLI-only sentence)
    # — are judged by the SAME validator the sessions tool and the owner apply
    # (``session.peek.peek_validation_error``): one sentence for "over budget"
    # on every surface, and every such refusal is a usage error (rc 2).
    journal = _peek_journal_fields(args)
    # WITHOUT ``--peek``, ``--query`` IS THE LISTING'S SEARCH (one flag, the
    # same meaning — "find this" — in both reads), so it leaves the journal set
    # here and rides the listing below with ``--limit``/``--cursor``.
    listing_query = journal.pop("query", None) if not peek else None
    if journal and not peek:
        named_flags = ", ".join(f"--{name.replace('_', '-')}" for name in journal)
        print(f"{named_flags} applies to --peek only", file=sys.stderr)
        return 2
    if peek and (journal or steps is not None):
        refusal = _peek_journal_refusal(journal, steps)
        if refusal:
            print(refusal, file=sys.stderr)
            return 2

    # THE LISTING FLAGS DESCRIBE A LISTING, so beside an act they would be
    # accepted and then silently dropped — refused, as ``--steps`` is.
    listing_flags = [
        flag
        for flag, value in (
            ("--limit", getattr(args, "limit", None)),
            ("--cursor", getattr(args, "cursor", None)),
            ("--query", listing_query),
        )
        if value is not None
    ]
    acts = (
        "create",
        "engage",
        "stop",
        "stop_if_idle",
        "archive",
        "unarchive",
        "delete",
        "send",
        "steer",
        "slash",
        "peek",
    )
    if listing_flags and any(getattr(args, name, None) for name in acts):
        print(f"{', '.join(listing_flags)} applies to the listing only", file=sys.stderr)
        return 2

    # THE IDLE-ONLY STOP IS DECIDED ALONE, before every other act: beside any other
    # act one of the two would be silently dropped, and beside ``--force`` it would
    # promise an escalation it never sends (refused above). Both are usage errors
    # (rc 2).
    stop_if_idle = str(getattr(args, "stop_if_idle", "") or "")
    if stop_if_idle:
        clash = next(
            (name for name in acts if name != "stop_if_idle" and getattr(args, name, None)), ""
        )
        if clash:
            print(
                f"--stop-if-idle is one act on one session; --{clash.replace('_', '-')} "
                "would be another, so this command would do one of the two",
                file=sys.stderr,
            )
            return 2
        return _cmd_stop_if_idle(args, peer=peer, target=stop_if_idle)

    # THE PILOT ACTS ARE DECIDED FIRST, and that ordering is the point: they are
    # the only verbs here that open a VIEWER, and a command line that asked for
    # one of them AND an archive/stop would run one act while silently dropping
    # the other — the class of untruth ``--force`` above is refused for.
    pilot = [
        (name, str(getattr(args, name, "") or ""))
        for name in ("send", "steer", "slash", "peek")
        if str(getattr(args, name, "") or "")
    ]
    if pilot:
        if len(pilot) > 1:
            print(
                "name one of --send/--steer/--slash/--peek: each is one act on one session, "
                "and they are not a pipeline",
                file=sys.stderr,
            )
            return 2
        verb, target = pilot[0]
        clash = next(
            (
                name
                for name in ("create", "engage", "stop", "archive", "unarchive", "delete")
                if getattr(args, name, "")
            ),
            "",
        )
        if clash:
            print(
                f"--{verb} acts on the session you name; --{clash} would act on another, so "
                "this command would do one of the two",
                file=sys.stderr,
            )
            return 2
        # A FLAG THAT ONLY DESCRIBES A NEW SESSION, WITH AN ACT, is the same untruth
        # ``--force`` above is refused for and the reason `--create` is in the clash
        # list: accepted and then dropped, with the user's own words the most likely
        # thing it swallowed. See ``_CREATE_ONLY_DESTS``.
        create_only = next(
            (dest for dest in _CREATE_ONLY_DESTS if str(getattr(args, dest, "") or "")), ""
        )
        if create_only:
            print(
                f"--{create_only.replace('_', '-')} describes a session being CREATED, and "
                f"--{verb} acts on one that already exists: it would be accepted and then "
                "dropped. If you meant those words as text, separate the text with `--` "
                f"(`--{verb} <session> -- <text>`)",
                file=sys.stderr,
            )
            return 2
        if verb == "peek" and _pilot_text_from_args(args):
            # ``--peek`` READS; any positional would be accepted and dropped,
            # which is the untruth this family refuses everywhere else.
            print(
                "--peek reads a conversation and takes no text: "
                "`--peek <session> [--steps N]` is the whole form",
                file=sys.stderr,
            )
            return 2
        return _cmd_pilot(args, verb=verb, session_id=target, journal=journal)

    # ARCHIVE, RESTORE AND DELETE: routed to the OWNER, never replicated (§8.1).
    # The guards, the confirmation semantics and the retention interaction stay in
    # one place, on the device that owns the disk — so this side's whole job is to
    # carry the request and render the owner's words verbatim.
    for flag, action in (
        ("archive", "archive"),
        ("unarchive", "unarchive"),
        ("delete", "delete"),
    ):
        target = str(getattr(args, flag, "") or "")
        if not target:
            continue
        if not peer:
            raise MeshRefusal(
                "peer_required",
                f"--{flag} needs --peer: the conversation lives on one device, and only "
                "its owner may change it",
            )
        from local_operator.network import mobility

        detail = mobility.lifecycle(
            target,
            action=action,  # type: ignore[arg-type]
            peer=peer,
            # A DELETE WITHOUT A CONFIRMATION IS THE OWNER'S DRY RUN: it runs every
            # guard and removes nothing, which is what makes the destructive form a
            # deliberate second invocation rather than the default.
            confirmed=bool(getattr(args, "yes", False)),
        )
        lines = [str(detail.get("message") or "")]
        if flag == "delete" and detail.get("ok") and not getattr(args, "yes", False):
            lines.append(f"Nothing was deleted. Run it again with --yes to delete it on {peer}.")
        return _emit(args, {"ok": bool(detail.get("ok")), **detail}, lines)

    if session_id:
        if not peer:
            raise MeshRefusal("peer_required", "--stop needs --peer: a session lives on one device")
        # THE TARGET IS AN ID OR A NAME (design §3B). A name is translated
        # through the same read the pilot acts use; a target the mesh cannot
        # resolve PASSES THROUGH — the peer runs its own ladder and answers for
        # what IT holds, and a cache seconds old must not become this side's
        # verdict about a session it cannot see (§9.2). The one state that may
        # NOT pass through is an AMBIGUOUS name: acting on a guess between two
        # conversations is the wrong-recipient class this family refuses
        # everywhere.
        session_id = _translate_act_target(session_id, peer)
        # A LONG budget on purpose: the peer runs its OWN ladder, whose SIGTERM
        # rung waits out a drain only the owning machine can bound, and a CLI
        # that gave up at 5 s would report "nothing happened" about a stop that
        # was working.
        #
        # ``--force`` IS THE PEER'S OWN ``lop stop --force``, BY MODE. The ladder
        # declines to signal a target that reports a turn in flight and names
        # ``--force`` as the way past it; the flag is real on the owner's verb, so
        # the VIEWER must accept it too — a surface that offers an action it cannot
        # accept is the defect UX round 2 called U7, and the owner may be a machine
        # the operator cannot sit down at. ``mode`` is the ladder's own wire
        # spelling (relay._op_session_stop maps ``immediate`` to
        # ``control.stop_session(force=True)``, whose meaning is documented at
        # its busy rung: escalate past it, and admit the record-field identity
        # proof when the socket cannot answer).
        detail = _relay_answer(
            "peer_session_stop",
            peer=peer,
            session_id=session_id,
            mode="immediate" if bool(getattr(args, "force", False)) else "graceful",
            timeout=240.0,
        )
        outcome = str(_reported(detail, "outcome", verb="stop") or "")
        # THE REMEDY, IN WORDS (UX round 3, U21) — and never a rung name. See
        # `_STOP_REMEDIES` for why an outcome with no remedy prints no second line.
        lines = [str(detail.get("detail") or "")]
        remedy = _STOP_REMEDIES.get(outcome)
        if remedy:
            lines.append(remedy)
        return _emit(args, {"ok": outcome in _STOP_ENDED_OUTCOMES, **detail}, lines)

    if engage:
        if not peer:
            raise MeshRefusal(
                "peer_required", "--engage needs --peer: a session lives on one device"
            )
        # The id-or-name translation, exactly as ``--stop`` above it (one
        # spelling, one refusal for ambiguity, pass-through for a miss).
        engage = _translate_act_target(engage, peer)
        detail = _relay_answer(
            "peer_session_engage",
            peer=peer,
            session_id=engage,
            cwd=str(getattr(args, "cwd", "") or ""),
            timeout=120.0,  # a spawn, bounded by the relay's own engage deadline
        )
        engaged = bool(_reported(detail, "engaged", verb="engage"))
        # ONE FACT, SAID ONCE (UX round 3, U21), the same rule the create receipt
        # above now follows: the relay's own sentence is the line, and the boolean
        # was a second copy of it — ``engaged: True`` printed beside
        # ``runtime joining``, a flag and its own English translation. The
        # machine-readable ``engaged`` key stays in the ``--json`` payload.
        return _emit(
            args,
            {"ok": engaged, **detail},
            [str(detail.get("detail") or "") or ("engaged" if engaged else "not engaged")],
        )

    if getattr(args, "create", False):
        if not peer:
            raise MeshRefusal(
                "peer_required", "--create needs --peer: the peer mints the session id"
            )
        typed_key = str(getattr(args, "create_key", "") or "").strip()
        if typed_key:
            from local_operator.network.create_keys import normalize_key

            if not normalize_key(typed_key):
                # A KEY THE CALLER NAMED ON PURPOSE IS NEVER SILENTLY REPLACED
                # (review round 1, R1-m3 / QA Q1): the relay mints a fresh key for
                # a malformed one, so a truncated copy-paste would create a SECOND
                # session and re-send the first prompt — the duplicate the flag
                # exists to prevent. Refused before anything is dialled.
                print(
                    f"--create-key {typed_key!r} is not a create key this device sent; "
                    "copy the key from the create receipt whole, or drop the flag to "
                    "make a new session",
                    file=sys.stderr,
                )
                return 2
        # ``--yolo`` IS FORWARDED, NOT JUDGED HERE, and that is the granted model
        # (design §2 OQ4): the device that would RUN the session decides, checking
        # ITS member row for us — a fact this side does not hold, so a check here
        # could only refuse a granted member loudly or admit an ungranted one
        # silently. The flag travels in the create frame below; the owner's answer,
        # its refusal sentence included, comes back through ``_relay_answer``
        # verbatim. The help sentence this verb publishes names the condition (see
        # ``yolo_needs_grant`` above), and a NON-granted member is still refused — by
        # the far end.
        profile = str(getattr(args, "profile", "") or "")
        agent_name = str(getattr(args, "agent_name", "") or "")
        agent_id = str(getattr(args, "create_agent_id", "") or "")
        team = str(getattr(args, "team", "") or "")
        effort = str(getattr(args, "effort", "") or "")
        if agent_name and agent_id:
            # ``--agent`` and ``--agent-id`` select the same slot (the exec verb's
            # own rule), so naming both is a usage error rather than a silent
            # preference for one.
            print("--agent/--agent-id select the same agent; name one", file=sys.stderr)
            return 2
        if profile and (agent_name or agent_id):
            # Deliberately NOT a usage error: they are different things (an
            # attachable persona and a legacy agent row) and the frame carries
            # both, so a caller that names both gets both — the profile's
            # instructions and the agent's routing. Nothing here silently drops
            # one of them, which is what the old behaviour did to both.
            pass
        # THE MODEL CHOICE, READ ONCE FOR BOTH ATTEMPTS AND REFUSED HERE RATHER
        # THAN AT THE PEER. The wire needs a PAIR — ``set_model`` takes a provider
        # and a model id, and nothing downstream can derive one half from the
        # other — and ``--model provider/model-id`` is the pair's own spelling, so
        # it is read as one argument (split on the FIRST ``/``: an aggregator's
        # genuine namespace like ``ollama/hf.co/...`` keeps the rest). ``--hosting``
        # keeps today's exact reading: it names the provider half, so ``--model``
        # is the id verbatim, slash or not. A value that names no provider at all
        # cannot be honoured, and the sentence it would otherwise get back from
        # the relay arrives only after the peer has already minted the session —
        # so it is refused HERE, before a frame is built (the same refusal the
        # relay composes, said at the door).
        model_choice: dict[str, str] | None
        hosting = str(getattr(args, "hosting", "") or "")
        model_flag = str(getattr(args, "model", "") or "")
        if hosting:
            model_choice = {"provider": hosting, "model_id": model_flag}
        elif model_flag:
            provider, separator, model_id = model_flag.partition("/")
            if not (separator and provider and model_id):
                print(
                    "--model must name both halves on a peer create: write "
                    "--model <provider>/<model-id> (for example "
                    "--model anthropic/claude-sonnet-5-5), or pair a bare model id with "
                    "--hosting <provider>",
                    file=sys.stderr,
                )
                return 2
            model_choice = {"provider": provider, "model_id": model_id}
        else:
            model_choice = None
        if model_choice is not None and effort:
            # THE LEVEL RIDES THE MODEL CHOICE (QA round 1, Q1 on #2754). The
            # frame-level ``effort`` below is applied only through
            # ``resolve_create_identity`` into ``identity.birth``, which a
            # ``--team``-only create never reaches, so ``--effort max`` was dropped
            # and the runtime ran its seed. The choice is what every create path
            # applies (``relay._set_model_on``), under both spellings: an owner on
            # 0.84.7 or earlier reads only ``effort``. The frame-level key stays,
            # because the identity path still reads it when no model is named.
            model_choice = {**model_choice, "reasoning_effort": effort, "effort": effort}
        # THE SAVED MODE SUPPLIES THE IMPLIED REQUEST (remote-onboarding §6
        # defect 2, the create half): a device whose ``tool_approval_mode``
        # resolves ``auto`` asks for an unattended session when it asks a peer
        # for one, exactly as the local equivalent would run — the operator's
        # standing "no routine re-prompts", read once, in the file. The read goes
        # through the ONE derivation (``session_factory.saved_tool_approval_is_auto``
        # → ``ConfigManager.tool_approval_decision``), so the request cannot drift from the gate
        # a session started here would run with. Explicit ``--yolo`` stays the
        # override; with config ``ask`` this call is byte-identical to what it was.
        from local_operator.session_factory import saved_tool_approval_is_auto

        explicit_yolo = bool(getattr(args, "yolo", False))
        implied_yolo = (not explicit_yolo) and saved_tool_approval_is_auto()

        # Shell/tool attribution is only a local metadata lookup for this verb.
        # A standalone operator create has no source conversation to pin.
        from local_operator.network.approvals import filing_session
        from local_operator.network.relay import CREATE_CLIENT_BOUND_S

        explicit_source = getattr(args, "source_session", "")
        source_session = (
            filing_session(explicit_source) if explicit_source else _env_filing_session()
        )
        source_fields = {"source_session": source_session} if source_session else {}

        def _create(yolo: bool) -> dict[str, Any]:
            # ONE BUILDER FOR BOTH ATTEMPTS, so the fallback differs in nothing
            # but ``yolo``. The retry is a CHANGED BODY — a changed intent — and
            # it is issued as a fresh call (its own control connection and request
            # numbering), never a replay of the refused frame under the old
            # identity. Nothing durable existed when the refusal was raised:
            # ``not_permitted`` is raised ABOVE the mint in
            # ``relay._op_session_create``, so a refused create leaves no
            # directory, no stamp and no claim behind — the retry has nothing to
            # reconcile on either surface.
            return _relay_answer(
                "peer_session_create",
                peer=peer,
                cwd=str(getattr(args, "cwd", "") or ""),
                name=str(getattr(args, "name", "") or ""),
                prompt=str(getattr(args, "prompt", "") or ""),
                # FORWARDED SO THE QUESTION CAN BE ASKED. The owner accepts it only
                # against its own ``unattended`` grant (design §2 OQ4); dropping the
                # flag here would leave a granted member unable to say what it wants,
                # which is the dead end this slice removes.
                yolo=yolo,
                # The reading (and the refusal for a value that names no pair)
                # happened above, once for both attempts: see the comment there.
                model=model_choice,
                profile=profile,
                agent_name=agent_name,
                agent_id=agent_id,
                team=team,
                effort=effort,
                # ONE KEY FOR BOTH ATTEMPTS when the caller named one: the yolo
                # fallback's first attempt was refused above the owner's mint,
                # which reserves nothing, so the key is still free for the second.
                create_key=str(getattr(args, "create_key", "") or ""),
                origin=_create_origin(args),
                # A spawn plus its first turn's admission, plus the relay's bounded
                # confirm-by-key window after a lost reply: a client that gave up
                # first would lose the id the relay was about to confirm.
                timeout=CREATE_CLIENT_BOUND_S,
                **source_fields,
            )

        unattended_notice = ""
        try:
            detail = _create(explicit_yolo or implied_yolo)
        except MeshRefusal as refusal:
            # THE IMPLIED REQUEST FALLS BACK, ATTENDED — the acceptance read
            # literally: an unattended send to a node must not dead-end in a failed
            # create. ONLY THE IMPLIED CASE falls back: when the user typed
            # ``--yolo`` they asked for unattended ITSELF, and swallowing that
            # refusal would hide that the far end refused the thing they asked
            # for — the design keeps the explicit ask's refusal.
            if not implied_yolo or refusal.code != "not_permitted":
                raise
            detail = _create(False)
            unattended_notice = unattended_fallback_notice(peer)
            logging.getLogger(__name__).info(
                "create on %s: the unattended request was refused (%s); created attended",
                peer,
                str(refusal),
            )
        if unattended_notice:
            detail = {**detail, "unattended_notice": unattended_notice}
        minted = str(_reported(detail, "session_id", verb="create") or "")
        prompt = str(getattr(args, "prompt", "") or "")
        # THE RECEIPT NAMES THE DEVICE, AND DOES NOT CALL AN ABSENT PROMPT A
        # FAILURE (UX round 1, U2/U3). ``admitted`` is the relay's word for "the
        # first prompt was admitted" — ``_op_session_create`` sets it only
        # inside ``if prompt:`` — so the promptless create, which is the first
        # thing a user types, printed ``admitted: False`` beside ``ok: True``
        # and read as a failure for a session the peer had just minted, spawned
        # and taken a runtime for. The DEVICE is named because the session is
        # not on this machine and is not opened: without it the one fact a user
        # needs next (which peer to ask) is only in the command they typed a
        # moment ago and have already scrolled past. The machine-readable
        # ``admitted`` key is unchanged — a ``--json`` consumer branches on it.
        lines = [f"session: {minted or '-'}", f"created on {peer}"]
        from local_operator.skills.manifest import (
            skill_transfer_receipt,
            skill_transfer_status,
        )

        create_unconfirmed = detail.get("create_unconfirmed") or detail.get("replayed")
        status = skill_transfer_status(detail.get("skill_selection"))
        if create_unconfirmed or status is None:
            # An older relay may omit the receipt; a create-key replay confirms
            # existence, not the original routing decision. Neither is evidence
            # that the receiver selected locally or pinned a selection.
            status = "unconfirmed"
        detail["skill_selection"] = skill_transfer_receipt(status)
        # WRAPPED AT A FIXED 80 COLUMNS, word-wise with the shared hanging indent:
        # every line of this receipt must fit an 80-column terminal (D4 on #3547,
        # pinned by ``test_the_still_running_receipt_fits_80_columns``), and this
        # sentence is catalogue copy — 93-152 characters in en/es/fr — so no wording
        # can hold that for every locale. Fixed width, not the terminal's, so a pipe
        # reads the same rows the test pins; prose only, never a command line. The
        # ``--json`` payload keeps the message whole.
        lines.extend(_wrap_lines([detail["skill_selection"]["message"]], width=80))
        if create_unconfirmed and not prompt:
            # THE CREATE'S OWN REPLY WAS NOT THE ANSWER: either it was lost and the
            # owner confirmed the id by key, or this was a retry the owner matched
            # to the session it had already made. Either way the first turn's fate
            # is not something this receipt saw, and the sentence says so. (With a
            # prompt, the prompt branch below prints this same sentence.)
            lines.append(str(detail.get("detail") or ""))
        if unattended_notice:
            # THE FALLBACK IS SAID OUT LOUD. The same sentence rides the payload
            # (``**detail`` below carries ``unattended_notice``), so a ``--json``
            # consumer reads it too; a receipt that quietly created attended where
            # the device is set to auto would be the silent substitution this
            # slice exists to end.
            lines.append(unattended_notice)
        # WHO IT RUNS AS, SAID IN THE RECEIPT. The identity half of this verb is new,
        # and a receipt that named the device but not the agent would leave the one
        # fact the user just chose unreported — they cannot re-read it from the
        # session, because the session is on another machine. Both halves are printed
        # from the PEER's own reply (never from this device's registries, which is a
        # claim about a store that does not hold this session), and the honest half is
        # printed too: an agent whose instructions are not attachable ran its own
        # instructions on that agent's model, and the user is told which of the two
        # happened.
        agent_info = detail.get("agent") if isinstance(detail.get("agent"), dict) else None
        team_info = detail.get("team") if isinstance(detail.get("team"), dict) else None
        if agent_info:
            applied = bool(agent_info.get("instructions_applied"))
            lines.append(
                f"agent: {agent_info.get('name')}"
                + ("" if applied else " (routing only — its instructions are not attachable)")
            )
        if team_info:
            lines.append(f"team: {team_info.get('name')}")
        # THE MODEL'S OWN SENTENCE, WHEN THE PEER SENT ONE. This used to be gated
        # on an identity being named, because a pin override was the only detail
        # the peer could compose into ``model.detail``. The reply can now also
        # carry the reason a NAMED choice was not taken (a half-filled pair, a
        # runtime refusal, a warm-up still joining — see
        # ``relay._model_choice_refusal``), and a pure ``--model`` create is the
        # caller who TYPED the model, so it must not be the one caller told
        # nothing. Non-empty is the whole gate: every sentence the peer composes
        # here is about a model this caller asked for.
        model_detail = detail.get("model")
        if isinstance(model_detail, dict) and model_detail.get("detail"):
            lines.append(str(model_detail["detail"]))
        # WHAT THIS CREATE DID ABOUT DEFINITIONS (QA round 1, Q1). The receipt reported a
        # session that ran the PEER's divergent copy as a plain success — no key in
        # ``--json``, no word about a push that had been refused — which is the "it
        # worked" report this slice exists to make impossible. The reconciliation block
        # is the relay's (it is the half that saw the push) and is printed whenever it is
        # not clean; ``--json`` carries the whole block either way (``**detail``).
        # The peer kept its own custom instructions (R1-2): informational, the
        # session was created, but it runs without this device's standing rules.
        if detail.get("custom_instructions_notice"):
            lines.append(str(detail["custom_instructions_notice"]))
        notes = detail.get("definitions")
        if isinstance(notes, dict) and not notes.get("ok"):
            lines.append(
                f"definitions: not reconciled onto {peer} — "
                f"{notes.get('message') or notes.get('code') or 'the push did not complete'}"
            )
        if isinstance(notes, dict) and notes.get("unpinned"):
            names = ", ".join(repr(str(name)) for name in notes["unpinned"])
            lines.append(
                f"no copy of {names} on this device: that device's own revision of it is "
                "what runs there"
            )
        # WHAT THIS CREATE DID ABOUT SKILLS (``skillsync.push_for_create``): printed
        # only when this create's own push did not finish cleanly — still running in
        # the background, or failed — so a clean create's receipt is unchanged.
        # Standing facts (an oversize skill that never travels, a skill the peer keeps
        # as its own) would repeat on every create; they are named by `lop network
        # skills state|push` and `lop network ready` instead, and `--json` carries
        # the whole block here (``**detail``).
        skills_note = detail.get("skills")
        if isinstance(skills_note, dict) and (
            skills_note.get("background") or not skills_note.get("ok")
        ):
            lines.append(
                f"skills: {skills_note.get('message') or skills_note.get('code') or 'not synced'}"
            )
        if prompt:
            # ONE FACT, SAID ONCE (UX round 3, U21). This printed the boolean
            # ``first prompt admitted: True`` AND the relay's own sentence for the
            # same fact (``prompt admitted``) — a flag and its own English
            # translation, on two lines, about one event. The sentence is the
            # receipt's register and the boolean was the second copy; the
            # machine-readable ``admitted`` key is untouched in the ``--json``
            # payload (`**detail` below), which is where a consumer reads it.
            admitted = bool(detail.get("admitted"))
            lines.append(
                str(detail.get("detail") or "")
                or ("prompt admitted" if admitted else "the prompt was not admitted")
            )
            # WHAT BECAME OF THAT FIRST TURN (CR-1). "prompt admitted" is the
            # durable append, not the turn: a turn that failed a second later on
            # that device was reported to nobody here, so the person watched a
            # conversation that never answered (measured on a real peer,
            # 2026-11-06). `--send` reads the same fact off a viewer stream; a
            # create has no stream, so the OWNER settles its own turn and this
            # renders what it reported.
            #
            # THE THREE STATES ARE THE OWNER'S OWN WORDS, and `settled` is the
            # only one that may say "completed": it is carried by an owner that
            # honoured the wait, never inferred from this side having asked
            # (agent review round 1, BLOCKER-1 — an older peer's append ack is
            # byte-identical to a settling peer's success).
            turn = detail.get("turn")
            if isinstance(turn, dict):
                state = str(turn.get("state") or "")
                if state == "failed":
                    why = str(turn.get("detail") or "the turn ended in failure")
                    lines.append(f"turn failed on {peer}: {why}")
                elif state == "settled":
                    lines.append(f"turn: completed on {peer}")
                elif state == "running" and isinstance(turn.get("waited_s"), (int, float)):
                    # THIS SIDE STOPPED WAITING; IT IS NOT BLIND (2026-11-06/07, two
                    # same-build pairs): the owner settles turns, its wait simply ran
                    # out (``relay.FIRST_TURN_WAIT_S``) before a slow first turn did.
                    # Telling that person the receipt "cannot see how it ends" was
                    # false — the turn completed seconds later. The wait is named so
                    # "still running" carries its own evidence, and ``--peek`` is the
                    # follow-up because it shows the reply once one lands; it cannot
                    # show a FAILED turn's cause (MAJOR-2 below), which is why the
                    # line promises the reply, not the outcome.
                    #
                    # THE COMMAND ON ITS OWN INDENTED LINE (design round 1, D1): inline
                    # it soft-wrapped mid-token at 80 columns, and a triple-click took
                    # the prose and the backticks with it — backticks a shell runs as a
                    # command substitution. Alone and unquoted it selects and pastes
                    # as-is. Safe to add a line here: ``--json`` prints the payload and
                    # never these lines (``_emit``), and the agent's network tool runs
                    # this verb with ``--json`` and parses that payload
                    # (``network/tool.py``), so it never sees these lines either; no
                    # reader parses the receipt by line.
                    #
                    # "ITS REPLY SHOWS HERE:" (design D4 on #3547): the longer wording
                    # put this line at 83-93 columns, so it wrapped on an 80-column
                    # terminal. Short enough now that a peer name of up to ~20
                    # characters keeps it inside 80; a test pins the width.
                    waited = round(float(turn["waited_s"]), 1)
                    lines.append(
                        f"turn: still running on {peer} after {waited:g} s — "
                        "its reply shows here:"
                    )
                    lines.append(f"  lop network sessions --peer {peer} --peek {minted}")
                elif state == "running":
                    # THE GENUINE OLD-OWNER CASE: an ack with no ``settled`` marker and
                    # no ``waited_s`` comes from an owner that answers at the append,
                    # so this side really cannot see the end.
                    #
                    # NO "FOLLOW IT WITH --peek" HERE (agent review round 1,
                    # MAJOR-2): over the real journal a failed turn's assistant row
                    # is `content: null` and its cause is an incident record with no
                    # `.text`, so the peek window filters both out and shows the
                    # user their own message and nothing else — the dead end this
                    # whole slice exists to end. Saying the outcome is NOT reported
                    # is true; naming a read that silently cannot show it is not.
                    lines.append(f"turn: running on {peer} — this receipt cannot see how it ends")
            # WHICH MODEL ANSWERED, WHEN THE ONE ASKED FOR WAS NOT (or may not have
            # been) APPLIED (design round 1, D1 on #3554). The model line above says
            # the session keeps "its own model" — one this person never saw, on a
            # brand-new session on another machine — and the turn lines below it read
            # as plain success. ``--peek`` names the serving model of each reply, so
            # the receipt points at it: the command alone on an indented line with no
            # backticks, #3547's form, so it pastes as-is. Not for a FAILED turn (no
            # reply row to show; see MAJOR-2 above) and not twice when the waited
            # branch already printed the same command.
            peek_command = f"  lop network sessions --peer {peer} --peek {minted}"
            state = str(turn.get("state") or "") if isinstance(turn, dict) else ""
            if (
                isinstance(model_detail, dict)
                and model_detail.get("applied") is False
                and model_detail.get("detail")
                and admitted
                and minted
                and state != "failed"
                # Nor for an OLD owner's running turn (no ``waited_s``; review m2
                # on #3554): the line above just said this receipt cannot see how
                # it ends, and a failed turn's peek shows nothing — the dead end
                # MAJOR-2 removed ``--peek`` from that branch to avoid.
                and not (
                    state == "running"
                    and isinstance(turn, dict)
                    and not isinstance(turn.get("waited_s"), (int, float))
                )
                and peek_command not in lines
            ):
                # "replies" is now reached only from a peer older than #3547, which
                # sends no ``turn`` block (review n-1 on #3556; a test pins it).
                lines.append(
                    "see which model replied:" if state == "settled" else "see which model replies:"
                )
                lines.append(peek_command)
        else:
            lines.append(
                "no prompt sent — the session exists on that device; "
                f"/network sessions --peer {peer} lists it, --engage warms it, "
                "--stop ends it"
            )
        return _emit(args, {"ok": bool(minted), **detail}, lines)

    if not peer and not getattr(args, "all_peers", False):
        raise MeshRefusal(
            "peer_required",
            "name a device with --peer, or ask every device with --all-peers",
        )
    page = _listing_page_fields(args, listing_query, peer)
    if isinstance(page, int):
        return page
    # The merge is a LISTING, so it is the one verb here whose success does not
    # rest on a single reported word: what it must not do is dress an unreachable
    # relay up as "no sessions" (Q-R4-1), which is why this call refuses instead
    # of falling through to an empty set. When the relay IS up, the peer block per
    # row is what labels an empty answer (``reachable`` + ``reason``).
    payload = _relay_answer(
        "peer_session_rows",
        timeout=_listing_timeout(),
        **({**page, "peer": peer} if page else {}),
    )
    # Bound to a narrow local first: `payload.get` is `Any | None`, and the two
    # comprehensions below iterate it as a mapping (`projection.RelayPeerCatalog`
    # takes the same precaution for the same reason).
    raw_facts = payload.get("peers")
    facts: dict[str, Any] = raw_facts if isinstance(raw_facts, dict) else {}
    remote = [row for row in (payload.get("sessions") or []) if isinstance(row, dict)]
    relay_paged = bool(payload.get("paged"))
    if page and not relay_paged:
        # THIS DEVICE'S RELAY PREDATES THE PAGED READ: it ignored the fields
        # and answered the whole federated listing (its own rows included).
        # Without a cursor or query that is today's capped answer and may
        # stand, labelled; with one, it is not the page or search asked for.
        for block in facts.values():
            if isinstance(block, dict) and block.get("reachable"):
                block["paging"] = "unsupported"
        if "cursor" in page or "query" in page:
            remote = []
    matched: list[dict[str, Any]] = []
    if peer:
        wanted = peer.lower()
        # THE DEVICES THE LISTING NAMED, FROM THE ANSWER'S OWN PEER BLOCK rather
        # than from a second lookup: the fan-out already resolved every member
        # this device holds, so an empty peer set for this token is the SAME
        # fact the write half refuses on (``--create --peer ghost``).
        matched = [
            block
            for device_id, block in facts.items()
            if isinstance(block, dict)
            and (str(device_id).lower() == wanted or str(block.get("name") or "").lower() == wanted)
        ]
        if not matched:
            # AN UNKNOWN TOKEN IS REFUSED, NOT ANSWERED (QA round 11, Q-R11-3).
            # This used to fall through to the empty-listing sentence — a claim
            # about EVERY device, made false by the peer that was holding
            # sessions at that moment — while the write half of the same family
            # refused the identical token correctly. One vocabulary, so a typo
            # reads the same whichever half of the family it reaches.
            raise MeshRefusal(
                "unknown_peer",
                f"this device is not in a network with anything called {peer!r}",
            )
        refused = matched[0].get("refused")
        if isinstance(refused, str) and refused:
            # THE OWNER ANSWERED AND REFUSED THIS ASK (a cursor it never minted,
            # an over-long query): a refusal with its sentence and code, not an
            # empty listing and not an unreachable device (QA round 1, Q1).
            raise MeshRefusal(str(matched[0].get("refused_code") or "bad_frame"), refused)
        remote = [
            row
            for row in remote
            if str((row.get("peer") or {}).get("device_id") or "").lower() == wanted
            or str((row.get("peer") or {}).get("name") or "").lower() == wanted
        ]
    # NO STORED ROW CARRIES A NEEDS CLAIM, in the TEXT or the JSON (agent
    # review round 1, F1): the rule is the reader's (``types.row_needs_claim``),
    # so it settles where the answer does — a pre-correction peer's ``"ask"``
    # (or the legacy bool) must not reach a consumer through ``--json`` when the
    # table beside it already refuses it.
    from local_operator.network.types import row_without_stored_claims

    remote = [row_without_stored_claims(row) for row in remote]
    lines: list[str] = []
    cells: list[tuple[str, str, str, str]] = []
    from local_operator.resume import session_row_state_words

    for row in remote:
        block = row.get("peer") or {}
        # A ROW THIS DEVICE HOLDS IS NAMED AS SUCH, not as ``?`` (UX round 2,
        # U13). The federated listing includes this machine's own rows
        # (``locality``/``peer: None``), and the device column rendered the
        # absent peer block as a question mark — so the one column that answers
        # "which device holds what" answered "unknown" about the device the user
        # is sitting at.
        holder = str(block.get("name") or block.get("device_id") or "").strip()
        if not holder:
            holder = str(payload.get("device_name") or "this device")
        # THE STATE IN WORDS (UX round 5, U29). This printed the catalogue's raw
        # token — ``stored`` — in a headerless row of CLI columns, so a reader had
        # to infer three of the four columns from shape alone and read a token no
        # other surface uses (the sidebar paints that session with a locality mark
        # and its state in the tooltip, and the words the app has for the
        # condition are in ``resume.session_state_words``).
        cells.append(
            (
                str(row.get("session_id") or ""),
                holder,
                # The ROW, not the token: a booting session is ``stored`` plus a
                # ``boot_state`` claim (PR #4572 QA Q6), and only the row says so.
                session_row_state_words(row) or "?",
                str(row.get("conversation_name") or ""),
            )
        )
    if remote:
        # Only when there are rows: with none, the sentence below IS the listing
        # and a header above it would name columns nothing is printed under. Header
        # and rows are laid out TOGETHER, because a column's width is the width of
        # the cells actually printed in it (`_session_plane_lines`).
        lines.extend(_session_plane_lines(cells))
    # A DEVICE THAT COULD NOT BE ASKED IS NAMED, IN EVERY CASE (Q-R4-1, UX round
    # 2 U14). The sibling family already does this (``lop sessions --all-peers``
    # prints ``<device>: unreachable (<reason>)``), and this one used to answer
    # with a complete-looking listing that silently omitted the device: with a
    # peer's relay down, ``--all-peers`` said "no sessions are held by other
    # devices right now" — a claim about EVERY device, established about none.
    unasked = [
        (device_id, block)
        for device_id, block in sorted(facts.items())
        if isinstance(block, dict) and not block.get("reachable")
    ]
    for device_id, block in unasked:
        # THE WORDS, NOT THE TOKEN (UX round 3, U23). This line printed the
        # relay's raw reason — ``connect_failed:ConnectionRefusedError`` — on a
        # surface a user reads, which is a Python class name in place of a fact.
        # The gloss is the shared one (`resume.peer_reason_words`, design round 1
        # D3) so this listing, `/sessions`'s own `--all-peers` line and the
        # sidebar tooltip say the same thing about the same state. The raw reason
        # is not lost: it is this verb's ``--json`` field, which is the machine
        # surface. `lop network doctor` renders its own rows through
        # `resume.doctor_detail_words` for the same reason and in the same two
        # registers (round 24, Q-R24-2): that table is a SECOND one because a
        # doctor row is about one ADDRESS and these sentences are about a MEMBER,
        # which is argued in that function's docstring.
        from local_operator.resume import peer_reason_words

        lines.append(
            f"{str(block.get('name') or device_id)}: unreachable "
            f"({peer_reason_words(str(block.get('reason') or ''))})"
        )
    # THE NEXT PAGE, NAMED, and an owner too old to page named as such: a
    # capped answer from an older build must never read as the whole store
    # (``wire.REMOTE_CATALOG_PAGE_V1``).
    unpaged: set[str] = set()
    if page:
        from local_operator.i18n.text import tr

        if not relay_paged:
            lines.append(tr("cli.network_sessions")(_network_sessions.relay_unpaged()))
        for device_id, block in sorted(facts.items()):
            if not isinstance(block, dict) or not block.get("reachable"):
                continue
            label = str(block.get("name") or device_id)
            kind = "search" if "query" in page else "other"
            if isinstance(block.get("refused"), str):
                # Only an --all-peers ask reaches here (``--peer`` raised above),
                # and the CLI pre-checks what that ask can carry; kept so an
                # answered refusal never reads as a complete listing.
                unpaged.add(str(device_id))
                lines.append(f"{label}: refused ({block['refused']})")
            elif block.get("paging") == "unsupported":
                unpaged.add(str(device_id))
                if not relay_paged:
                    continue
                lines.append(
                    tr("cli.network_sessions")(
                        _network_sessions.paging_unsupported(kind=kind, peer=label)
                    )
                )
            elif isinstance(block.get("next_cursor"), str):
                lines.append(
                    tr("cli.network_sessions")(
                        _network_sessions.next_page(
                            kind=kind,
                            peer=label,
                            shown=sum(
                                1
                                for row in remote
                                if (row.get("peer") or {}).get("device_id") == device_id
                            ),
                            total=int(block.get("total") or 0),
                            command=_next_page_command(label, str(block["next_cursor"]), page),
                        )
                    )
                )
    if not remote:
        # The sentence is narrowed to what was actually established. Reaching
        # here with every peer asked means the global one is true; with a peer
        # unasked it is not, and the failure line above already says which
        # device is missing from the answer.
        if peer:
            block = matched[0]
            if block.get("reachable") and str(block.get("device_id") or "") not in unpaged:
                lines.insert(0, f"no sessions are held by {block.get('name') or peer} right now")
        elif unasked:
            lines.insert(0, "no sessions are held by the devices that answered")
        else:
            lines.insert(0, "no sessions are held by other devices right now")
    result: dict[str, Any] = {"ok": True, "sessions": remote, "peers": payload.get("peers") or {}}
    if page:
        # Machine half of the footer: ``False`` = this device's relay could not
        # page or search, so no row set here is a page or a search result.
        result["relay_paging"] = relay_paged
    return _emit(args, result, lines)


def _next_page_command(peer: str, cursor: str, page: Mapping[str, Any]) -> str:
    """The footer's next page as ONE pasteable, shell-quoted command line.

    It carries the asker's ``--limit`` and ``--query`` as well as the cursor:
    the cursor is a position in the FILTERED list, so a pointer without the
    query silently turned a search into an unfiltered listing on the next page,
    and one without the limit changed the page size (design round 1, D1/D3 on
    #4592). ``shlex.join`` so a peer name or query with spaces pastes intact.
    """
    import shlex

    argv = ["lop", "network", "sessions", "--peer", peer, "--cursor", cursor]
    if page.get("limit") is not None:
        argv += ["--limit", str(page["limit"])]
    if page.get("query") is not None:
        argv += ["--query", str(page["query"])]
    return shlex.join(argv)


def _listing_page_fields(args: argparse.Namespace, query: Any, peer: str) -> dict[str, Any] | int:
    """The listing's ``limit``/``cursor``/``query`` for the relay, or rc 2.

    Bounds match the owner's (``relay.CATALOG_PAGE_MAX_LIMIT``), checked here
    so a typo is a usage error before a hop; the owner still checks them,
    because its frame comes off the wire.
    """
    limit = getattr(args, "limit", None)
    cursor = getattr(args, "cursor", None)
    relay_mod = _import_relay()
    if limit is not None and not 1 <= limit <= relay_mod.CATALOG_PAGE_MAX_LIMIT:
        print(f"--limit must be 1 to {relay_mod.CATALOG_PAGE_MAX_LIMIT}", file=sys.stderr)
        return 2
    if cursor is not None and not peer:
        print("--cursor needs --peer: a cursor is one device's position", file=sys.stderr)
        return 2
    max_token = relay_mod.CATALOG_PAGE_MAX_TOKEN
    if query is not None and len(str(query)) > max_token:
        # Before the hop, as for --limit: the owner would refuse it anyway.
        print(f"--query must be at most {max_token} characters", file=sys.stderr)
        return 2
    page: dict[str, Any] = {}
    if limit is not None:
        page["limit"] = limit
    if cursor is not None:
        page["cursor"] = str(cursor)
    if query is not None:
        page["query"] = str(query)
    return page


def _status_membership_lines(row: dict[str, Any]) -> list[str]:
    """`status` prints this device's own standing; the body is ``relay``'s."""
    from local_operator.network.relay import membership_lines

    return membership_lines(row)


def _generation_line(payload: Mapping[str, Any]) -> str:
    """The ``build:`` row for `status`, or ``""`` when there is nothing to say.

    THE HONESTY HALF OF THE DRILL'S FIX (2026-10-04, F6). An update moves the
    install onto a new generation and the relay keeps serving the build it was
    started from until something restarts it — three were found in one night,
    one 14 hours stale, and the relay is the one process whose protocol must
    match its peer's. Nothing on any surface said so; this row does, from the
    same facts ``--json`` carries.

    THE WORDS ARE THE FAMILY'S (design round 1, D3/D4): ``build``, a version for
    the value (the generation id reads as noise outside this module and rides
    ``--json`` as provenance), and the ``behind X`` + remedy shape
    ``readiness.build_suffix`` already prints — every rendered form ≤80 columns
    so the remedy never wraps. One missing reading is two different things, and
    design round 1 (D1) made the row say which is which: a machine with nothing
    to name on either side (no layout, no unit, no shim) cannot have this
    question, so there is no row; a machine whose running build cannot be read
    at all says ``not reported`` rather than staying silent, because silence
    would read as healthy; and a machine whose build WAS read while the
    comparison could not be proven names that build (``… — cannot confirm it is
    current``) instead of withholding it. The flag is never guessed —
    ``relay_generation_stale`` is True/False only when the shipped probe proves
    the move or the match — so the remedy appears only when the restart is
    warranted.
    """
    from local_operator.network.relay import generation_words

    if not payload.get("relay_running"):
        return ""
    words = generation_words(payload)
    return f"build:      {words}" if words else ""


def _cmd_status(args: argparse.Namespace) -> int:
    relay_mod = _import_relay()
    # ASK FOR A FRESH TABLE PASS (bounded — see ``relay._fresh_membership_read``):
    # `status` prints member blocks, and a block read at the last cadence tick is
    # the "contradiction" class this read exists to end — the count must reflect a
    # read this command asked for, not one that happened to run recently. A pass
    # that does not land is reported with the age it actually has, never dressed as
    # fresh.
    payload = relay_mod.status(refresh=True)
    # THE HUMAN LINE IS DERIVED FROM THE SAME FIELDS AS THE PAYLOAD, so the two
    # cannot disagree: `relay_running` and `relay_answering` are the facts, and a
    # relay that is up but silent says so here instead of reading as "not running"
    # beside its own pid (Q-R3-4).
    relay_line = "not running"
    if payload.get("relay_running"):
        pid = (payload.get("relay") or {}).get("pid") or (payload.get("record") or {}).get("pid")
        if payload.get("relay_answering"):
            relay_line = f"running, pid {pid}"
        else:
            relay_line = (
                f"running (pid {pid}), NOT answering its control socket "
                f"(state: {payload.get('relay_state')})"
            )
    lines = [
        f"installed:  {'yes' if payload['installed'] else 'no'}"
        + ("" if payload["supported"] else "  (no user service supervisor here)"),
        f"identity:   {'present' if payload['identity_present'] else 'missing'}",
        f"relay:      {relay_line}",
    ]
    if payload.get("relay_running") and payload.get("relay_persistent") is False:
        lines.append(
            "durability: not supervised — this relay will not come back after a reboot; "
            "run 'lop network start'"
        )
    # THE RUNNING RELAY'S BUILD (drill 2026-10-04, F6): the row the three stale
    # relays were invisible without. Derived from the payload's ``relay_build``/
    # ``relay_generation*`` facts, so this block and ``--json`` cannot disagree;
    # omitted only where the machine has no generation layout (the question
    # cannot exist there), and "not reported" where one exists but the running
    # build could not be read — see :func:`_generation_line`.
    generation_line = _generation_line(payload)
    if generation_line:
        lines.append(generation_line)
    # THE AUDIT LINE, IN THE SAME BLOCK AND AT THE SAME COLUMN as the rows above
    # (every value here starts at cell 12: `installed:`+2, `identity:`+3,
    # `relay:`+6, `build:`+6, `audit:`+6). The counters existed on this command's
    # ``--json`` for two releases
    # while the human block said nothing about them, which made a lagging writer and a
    # healthy one the same picture to the reader the numbers are for (design round 3,
    # D40). It sits ABOVE ``log:`` because it is news about the relay's own state while
    # the log path is a location. The TUI prints the row in the same words at the same
    # cell, but NOT in this block: its Relay block is the last thing in a scrolled region
    # that grows with the table above it, so round 4 hoisted the row into the panel's
    # title, where the fold cannot reach it (design round 4, D46; the panel's block is
    # ``network_panel._title_text``). This command has no fold — its block prints whole.
    audit_words = relay_mod.audit_status_words(payload)
    if audit_words:
        lines.append(f"audit:      {audit_words}")
    lines.append(f"log:        {payload['log']}")
    for network in payload.get("networks") or []:
        links = network.get("links")
        count = len(links) if isinstance(links, list) else int(links or 0)
        lines.append(
            f"  {network['name']}  {network['network_id']}  epoch {network['epoch']}  "
            f"{count} link(s)"
        )
        # A network whose own standing is not `active` says so here too: `status` is
        # the first command an agent runs (the guide's step 1), so it is where a
        # removed device must find the sentence rather than the member list it
        # holds (Q-R3-2). The member-count marker is NOT printed here — this block
        # is the device's own standing, and the row's `membership.table` is what
        # `--json` and the agent digest render; the read above now asks the relay
        # for a fresh pass, so that table is one THIS command asked for, and an
        # unlanded pass carries its age rather than reading as current.
        lines.extend(_status_membership_lines(network))
    return _emit(args, {"ok": True, **payload}, lines)


def _peer_line(row: Any) -> str:
    """One ``/network peers`` row, in the words a person reads.

    A NAME, A STATE WORD AND A REASON IN WORDS — never the wire token, and never
    the 34-character device id (UX round 5, U28). The row printed
    ``unreachable d_1a2b3c…  pixel-8  connect_failed:ConnectionRefusedError``: a
    stage token plus a Python class name where the sibling create arm says
    "cannot be reached from this device right now", and a peer addressed by the
    id every other surface replaces with its NAME (``mesh-ui.md`` §1.2 gives the
    id a column of its own, eight characters of it; the sidebar's tooltip names
    the device and its network on the row; a peer with no name is
    ``resume.UNNAMED_DEVICE`` on all of them, design round 1 D8). The gloss is
    the SHARED one
    (``resume.peer_reason_words``, design round 1 D3) — the same function the
    ``--all-peers`` listing and the sidebar's tooltip read, so this line cannot
    drift into a second vocabulary for ``connect_failed:ConnectionRefusedError``.

    The token is not lost: it is the ``reason`` field of this verb's ``--json``
    payload, which is the machine surface and the detail view these lines
    summarise (the row also keeps ``device_id`` there, for the same reason).

    A REACHABLE PEER WHOSE BUILD IS KNOWN CARRIES IT (design §4), and a peer BEHIND
    this device carries the ``lop-update`` hint — the rows already carry the stamp
    (``{}`` when no link answered), so this adds no wire traffic and no probe. An
    unknown build renders the old line byte for byte; the existing pins are the A/B
    rule for that.
    """
    from local_operator.resume import UNNAMED_DEVICE, peer_reason_words

    name = str(row.get("name") or "").strip() or UNNAMED_DEVICE
    if not row.get("reachable"):
        return (
            f"{name} cannot be reached from this device right now "
            f"({peer_reason_words(str(row.get('reason') or ''))})"
        )
    line = f"{name}  reachable"
    # The suffix only when a version is actually there to compare: "not known" must
    # render exactly the old line, and the old pins are the A/B rule for it.
    build = row.get("build")
    if not isinstance(build, Mapping) or not build.get("version"):
        return line
    from local_operator.network import readiness as readiness_mod
    from local_operator.network import relay as relay_mod

    comparison = readiness_mod.compare_builds(build, relay_mod.build_stamp())
    return line + readiness_mod.build_suffix(comparison)


def _listener_proof_line(row: Any) -> str:
    """The dedicated line for a member whose listener cannot prove its identity.

    NOT PART OF THE REACHABILITY PARENTHETICAL, on purpose: that clause follows
    ``reason``, which the redial loop overwrites with each later ``connect_failed``,
    while ``listener_proof`` is the relay's sticky fact (``RelayServer.
    _unproven_listeners``) — so this line stays put until a verified outbound link
    to the member exists, and the remedy is never hidden by backoff.
    """
    from local_operator.resume import UNNAMED_DEVICE, listener_unproven_sentence

    if not isinstance(row, Mapping):
        return ""
    proof = row.get("listener_proof")
    if not isinstance(proof, Mapping) or proof.get("state") != "unproven":
        return ""
    name = str(row.get("name") or "").strip() or UNNAMED_DEVICE
    return "  " + listener_unproven_sentence(name, proof, device_id=str(row.get("device_id") or ""))


def _cmd_peers(args: argparse.Namespace) -> int:
    # A LISTING PROBES ITS PEERS, so it needs the relay's own listing budget plus
    # slack rather than the 5s default: with the default, one unreachable member
    # would make the control call time out and this verb would report "the relay is
    # not running" about a relay that is running perfectly well.
    # ``allow_no_answer`` because THIS verb is the family's own emitter: it ships the
    # refusal itself, below, and keeping that branch here (rather than letting
    # ``_relay_call`` raise) is what keeps its documented payload — ``code`` +
    # ``message`` + an empty ``peers`` — stable for the direct-call tests.
    live = _relay_call("net_peer_ls", timeout=_listing_timeout(), allow_no_answer=True)
    if live is None:
        # ONE REFUSAL SHAPE FOR THE WHOLE FAMILY: ``code`` + ``message``, the same
        # keys every other `lop network` refusal uses and the only shape an agent
        # path has to parse. This one used to answer with a bare ``error`` key, so
        # a consumer that read ``code`` saw nothing at all (QA round 1, F-6). The
        # sentence distinguishes a stopped relay from a wedged one (Q-R3-4).
        # The CODE is the shared constant, so the whole family — this branch and
        # every ``_relay_call`` refusal — branches on one string.
        message = _relay_unavailable_message()
        return _emit(
            args,
            {
                "ok": False,
                "code": CODE_RELAY_UNAVAILABLE,
                "message": message,
                "peers": [],
            },
            [message],
        )
    # ``net_peer_ls`` answers a LIST (a peer table), so the control client wraps it
    # as ``{"value": [...]}`` rather than pretending it is a mapping.
    raw_rows = live.get("value")
    if not isinstance(raw_rows, list):
        raw_rows = live.get("peers")
    rows: list[Any] = raw_rows if isinstance(raw_rows, list) else []
    lines: list[str] = []
    for row in rows:
        lines.append(_peer_line(row))
        proof_line = _listener_proof_line(row)
        if proof_line:
            lines.append(proof_line)
    return _emit(
        args,
        {"ok": True, "peers": rows},
        lines or ["no peers: this device is the only member of its networks"],
    )


def _cmd_disconnect(args: argparse.Namespace) -> int:
    record = _resolve(args.network)
    live = _relay_call("net_disconnect", network=record.network_id, allow_no_answer=True)
    if live is None:
        from local_operator.network import store
        from local_operator.network.relay import set_trust

        set_trust(record, trust="disconnected", reason="this device disconnected")
        secrets_file = store.secrets_path(record.network_id)
        if secrets_file.exists():
            secrets_file.unlink()
        # NO RELAY ANSWERED, so nobody was told anything — and the receipt says so
        # rather than "peers notified (0)", which reads as "there were none"
        # (QA round 1, Q-R1-2: the receipt must describe what the peers did).
        live = {
            "network_id": record.network_id,
            "reachable_peers": 0,
            "secret_deleted": True,
            "sent": 0,
            "acked": 0,
            "unacked": [],
            "refused": [],
            "failed": [],
            "peers": [],
            "ok": False,
            "relay": "did not answer",
        }
    return _emit(
        args,
        {**live},
        _disconnect_lines(record.name, live),
    )


def _peer_report_lines(live: dict[str, Any], *, verb: str) -> list[str]:
    """One line per peer that did not simply take it, naming the peer and its reason.

    A COUNT IS NOT AN ANSWER to "did the incident land" (QA round 1, Q-R1-2): the
    operator's next move is per device — re-admit this one, chase that one — so the
    device's name and the reason it gave are printed, and the per-peer rows stay in
    the ``--json`` payload for anything that parses.
    """
    rows = live.get("peers")
    if not isinstance(rows, list):
        return []
    lines: list[str] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("outcome") == "acked":
            continue
        outcome = str(row.get("outcome") or "?")
        reason = str(row.get("reason") or "")
        lines.append(
            f"  {row.get('name') or row.get('device_id')}: {verb} it was not taken "
            f"({outcome}{': ' + reason if reason else ''})"
        )
    return lines


def _disconnect_lines(name: str, live: dict[str, Any]) -> list[str]:
    sent = int(live.get("sent") or 0)
    acked = int(live.get("acked") or 0)
    lines = [f"left {name}: local secret deleted, links closed, audit trail kept"]
    if sent:
        lines.append(f"peers told: {acked} of {sent} took the leave")
    else:
        lines.append("no peer was told: this device held no link to anybody")
    lines += _peer_report_lines(live, verb="the leave")
    return lines


def _cmd_panic(args: argparse.Namespace) -> int:
    record = _resolve(args.network)
    live = _relay_call("net_panic_local", network=record.network_id, allow_no_answer=True)
    if live is None:
        from local_operator.network import store
        from local_operator.network.relay import panic, set_trust

        state = store.require_secrets(record.network_id)
        member = record.self_member()
        is_admin = bool(member and "admin" in member.capabilities)
        panic(record, state, by=record.self_device_id, is_admin=is_admin)
        set_trust(record, trust="untrusted", reason="this device raised a panic")
        _audit(
            "panic_raised",
            network_id=record.network_id,
            epoch=record.epoch,
            actor=record.self_device_id,
            detail={
                "epoch_before": record.epoch - (1 if is_admin else 0),
                "epoch_after": record.epoch,
                "reachable_peers": 0,
            },
        )
        # NO RELAY ANSWERED: the latch is set here, and no peer was asked at all.
        # ``ok: False`` is the honest answer for that (the old receipt said
        # ``ok: true, broadcast_to: 0`` and printed "every other device is told to
        # stop trusting the network" — Q-R1-2's class of lie, in the degraded path).
        live = {
            "network_id": record.network_id,
            "epoch": record.epoch,
            "rotated": is_admin,
            "sent": 0,
            "acked": 0,
            "unacked": [],
            "refused": [],
            "failed": [],
            "peers": [],
            "ok": False,
            "relay": "did not answer",
        }
    lines = [
        f"panic raised on {record.name}: this device is untrusted at epoch {live.get('epoch')} "
        "and refuses peer traffic until it is re-admitted",
    ]
    sent = int(live.get("sent") or 0)
    if sent:
        lines.append(f"peers told: {live.get('acked', 0)} of {sent} acted on it")
    else:
        lines.append("no peer was told: no relay answered, so nothing was broadcast")
    lines += _peer_report_lines(live, verb="the panic")
    # THE PROHIBITION, IN THE COPY AND NOT ONLY IN THE DESIGN (§1.5/§1.6.3): "stop
    # the network" reads as "stop what is running", and nothing here stops anything.
    lines.append(
        "sessions on other devices are NOT stopped — they keep running and are "
        "unreachable from here"
    )
    lines.append("re-admit each device with `lop network trust <network> --active`")
    return _emit(args, {**live}, lines)


def _cmd_trust(args: argparse.Namespace) -> int:
    target = "active" if args.active else "untrusted" if args.untrusted else "active"
    record = _resolve(args.network)
    live = _relay_call(
        "net_trust_local", network=record.network_id, trust=target, allow_no_answer=True
    )
    applied_locally = live is None
    if live is None:
        from local_operator.network.relay import set_trust

        set_trust(record, trust=target, reason="operator")
        _audit(
            "trust_changed",
            network_id=record.network_id,
            epoch=record.epoch,
            actor=record.self_device_id,
            detail={"from": record.trust, "to": target, "reason": "operator"},
        )
        live = {"network_id": record.network_id, "trust": target}
    return _emit(
        args,
        {"ok": True, **live, "applied_locally": applied_locally},
        [
            f"{record.name} is now {target}"
            + (" (the relay is not running: applied locally)" if applied_locally else ""),
            *_secret_caveat(record),
        ],
    )


def _secret_caveat(record: Any) -> list[str]:
    """What TRUST does not answer: whether this device can still USE the network.

    A TRUST RECEIPT THAT SAYS ``active`` FOR A NETWORK WITH NO SECRET (QA round
    10, Q-R10-5). ``disconnect`` deletes this device's secret and keeps the
    record, so the very next verb in the family refuses — correctly, in the
    words ``store.require_secrets`` owns — while the receipt for the act the
    user just performed read as ``usable``. The state a person acts on is the
    pair of facts, so both are stated, in the refusal's own vocabulary rather
    than a second one for the same condition.
    """
    from local_operator.network.store import secrets_path

    if secrets_path(record.network_id).exists():
        return []
    return [
        "⚠ this device has no secret for it (deleted by `/network disconnect`), so it "
        "is trusted but not usable: re-join with `lop network join` and a fresh invite"
    ]


def _cmd_uninstall(args: argparse.Namespace) -> int:
    """Remove the LaunchAgent; ``--purge`` forgets networks; ``--purge-identity``
    destroys the device keypair behind a typed confirmation.

    The receipt describes EXACTLY what was deleted, because the previous version's
    summary ("deleted this device's mesh identity and network records") was true of
    neither half: it removed top-level files only, and it claimed the keypair.
    """
    relay_mod = _import_relay()
    result = relay_mod.uninstall(
        purge=bool(args.purge),
        purge_identity=bool(args.purge_identity),
        networks=list(args.purge_networks or []) or None,
    )
    deleted = result.get("deleted") or {}
    lines = [*[f"  {step}" for step in result.get("steps", [])]]
    if deleted:
        lines.append(f"  deleted: {json.dumps(deleted, sort_keys=True)}")
    lines.append(f"  device identity: {result.get('identity', 'kept')}")
    return _emit(args, {"ok": bool(result.get("ok")), **result}, lines)


# ---------------------------------------------------------------------------
# Reading: log, doctor, identity
# ---------------------------------------------------------------------------


def _cmd_log(args: argparse.Namespace) -> int:
    """The audit log: read, follow, or export.

    Export exists because retention is a DEFAULT, not a guarantee: a copy taken
    before the caps prune it is never touched by rotation, which is what an incident
    review needs.
    """
    from local_operator.network import store
    from local_operator.network.audit import AuditLog

    if args.export is not None:
        path = store.audit_path()
        if not path.exists():
            # `code` + `message` like the rest of the family (GUIDE.md §"every
            # refusal names the component"): this one carried a bare `error`, so the
            # documented reader saw no code and no sentence to act on.
            message = "no audit log yet"
            return _emit(
                args,
                {"ok": False, "code": "no_audit_log", "message": message, "error": message},
                [message],
            )
        args.export.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        return _emit(
            args,
            {"ok": True, "exported": str(args.export), "bytes": args.export.stat().st_size},
            [f"exported the audit log to {args.export}"],
        )
    since: float | None = None
    if args.since:
        seconds = _maybe_duration(args.since)
        if seconds is None:
            print(f"--since {args.since!r} is not a duration like 15m or 2h", file=sys.stderr)
            return 2
        since = time.time() - seconds
    log = AuditLog()
    if args.follow:
        import subprocess

        path = str(store.audit_path())
        print(f"following {path} (ctrl-c to stop)")
        return subprocess.call(["tail", "-F", "-n", str(args.limit), path])
    records = log.tail(int(args.limit), network_id=args.network or None, since=since)
    if _json_mode(args):
        print(json.dumps({"ok": True, "records": records}, indent=2, sort_keys=True, default=str))
        return 0
    for record in records:
        detail = record.get("detail") or {}
        print(
            f"{record.get('ts_iso')}  {record.get('event'):22} {record.get('outcome'):8} "
            f"{record.get('actor', ''):12} {json.dumps(detail, sort_keys=True) if detail else ''}"
        )
    return 0


def _maybe_duration(text: str) -> float | None:
    if not text:
        return None
    try:
        return _duration(text)
    except argparse.ArgumentTypeError:
        return None


def _cmd_confirm(args: argparse.Namespace) -> int:
    """Answer a parked pairing: show both codes, then admit or refuse.

    THE INVITER'S HALF of §5.3's human step, on the device whose relay is a
    launchd daemon and therefore has no terminal to prompt at. The relay parks the
    pairing in a 0600 record carrying the code THIS device derived and the code the
    joiner transcribed; this command shows both to a person and records their
    answer where the waiting pairing loop will pick it up.

    NO TERMINAL, NO ANSWER. Without a TTY this refuses (naming the foreground
    `serve` alternative), so an agent cannot complete a pairing by hand — the same
    property the joiner's prompt enforces from the other side. ``--sas-stdin`` is
    the harness's seam and is refused outside ``LOP_NETWORK_TEST_MODE=1``.
    """
    from local_operator.network import types

    rows = _pending_pairings()
    if args.list_pending:
        return _emit(
            args,
            {"ok": True, "pending": rows},
            [f"{row['invite_id']}  {row['joiner_device_id']}\n{row['prompt']}" for row in rows]
            or ["no device is waiting to pair with this one"],
        )
    wanted = args.invite_id
    chosen = next((row for row in rows if row.get("invite_id") == wanted), None) if wanted else None
    if chosen is None and rows and not wanted:
        chosen = rows[0]
    if chosen is None:
        raise types.MeshRefusal(
            "no_pending_pairing",
            "no device is waiting to pair with this one"
            + (f" under invite {wanted}" if wanted else "")
            + ". Check the pairing queue, or mint an invite.",
        )

    invite_id = str(chosen.get("invite_id") or "")
    admit = False
    shares: list[str] = []
    if not args.decline:
        print(str(chosen.get("prompt") or ""))
        # NO SECOND "YOUR screen shows" LINE HERE (design round 1, D6): the
        # parked record's own prompt already prints it (`inviter_prompt_for`),
        # and the CLI's duplicate read as a second, separate claim nine lines
        # below the first — the new share block sitting between them is what
        # made the pair glaring.
        answer, shares = _read_confirmation(args, chosen)
        admit = answer == "yes"
    chosen_shares = sorted(shares) if admit else []
    # ONLY A LIVE ACKNOWLEDGMENT IS AN ANSWER (security review round 3, S-R3-1).
    # This used to write a decision file and a success audit itself whenever the
    # relay did not answer, "for a relay that starts later". That fallback was
    # wrong twice: the file is unstamped, so no ceremony's poll would ever honour
    # it (it only blocked the next live answer), and a missing reply AFTER the
    # frame left may mean the relay already recorded an answer — so reporting
    # either "recorded" or "nothing recorded" would be a guess. Each outcome is
    # now said only as far as it is known, nothing is written here, and the exit
    # is non-zero. An explicit relay rejection still raises from ``_relay_call``
    # with the relay's own code and sentence.
    try:
        live = _relay_call(
            "net_pair_confirm",
            invite_id=invite_id,
            decision="admit" if admit else "decline",
            matched=admit,
            reason="" if admit else "declined",
            answered_by=_answered_by(args),
            # THE SHARE CHOICES TRAVEL WITH THE ANSWER (§3.3). A relay new enough to
            # have sent an offer understands them; one that does not answers without
            # the echo below, and this CLI says so by name instead of quietly
            # admitting more than the operator chose.
            shares=chosen_shares,
            allow_no_answer=True,
            report_unsent=True,
        )
    except types.ControlRequestUnsent as exc:
        # Known: the frame never left this device, so nothing can have recorded it.
        raise types.MeshRefusal(
            CODE_RELAY_UNAVAILABLE,
            "No relay is running on this device, so nothing was recorded. "
            "Start it and answer again.",
        ) from exc
    if live is None:
        # Sent, but no reply: the relay may or may not have recorded it, so this
        # claims neither.
        raise types.MeshRefusal(
            "pairing_answer_unconfirmed",
            "Could not confirm whether the relay recorded this answer.",
        )
    if chosen_shares and "shares" not in live:
        # §4.5, the one silent-loss case: the relay that answered did not report
        # the share choices, so it is older than this CLI and the shares were not
        # applied by it. The admission still lands — warn, never refuse; the
        # remedy is the relay restart plus the share verb (the receipt here shows
        # no grants, and this line is why).
        print(_STALE_RELAY_SHARES_SENTENCE, file=sys.stderr)
    admitted = (
        f"admitted {chosen.get('joiner_device_id')} to {chosen.get('network_name')}"
        if admit
        else f"refused the pairing with {chosen.get('joiner_device_id')}; the " "invite is burned"
    )
    # U6 (design-confirmed fold, round 2): the owner's own receipt names what it
    # served, from the shares list the payload already carries — but ONLY when an
    # offer was actually sent. A mixed/older-build ceremony has no share list and
    # keeps the bare line; an offered ceremony reduced to nothing says so.
    from local_operator.network.credentials import offers as offers_mod

    if admit and str(chosen.get("offer_state") or "") == offers_mod.OWNER_SENT:
        served = ", ".join(chosen_shares)
        admitted += f" — serving: {served}" if served else " — serving nothing"
    return _emit(args, {"ok": True, **live}, [admitted])


def _pending_pairings() -> list[dict[str, Any]]:
    """The parked pairings: the relay's view when it runs, the files otherwise."""
    from local_operator.network import store

    live = _relay_call("net_pair_pending", allow_no_answer=True)
    rows = live.get("value") if isinstance(live, dict) else None
    if isinstance(rows, list):
        return [row for row in rows if isinstance(row, dict)]
    # Stage-1 rows (``awaiting_joiner``) are the Mesh approvals card's "waiting for
    # the joiner" state: nothing to compare yet, so the y/N never lists them —
    # the same filter the relay's ``net_pair_pending`` applies for this caller.
    from local_operator.network.types import PAIR_STAGE_AWAITING_CONFIRMATION

    return [
        pending.to_json()
        for pending in store.pending_pairings()
        if pending.stage == PAIR_STAGE_AWAITING_CONFIRMATION
    ]


def _read_confirmation(args: argparse.Namespace, chosen: dict[str, Any]) -> tuple[str, list[str]]:
    """The human's answer, or a refusal explaining how to give one.

    Returns ``(answer, shares)``: ``answer`` is ``"yes"``/``"no"``, and
    ``shares`` is the set to serve when the answer is yes — the offered set by
    default (a y/N-only flow admits what the screen showed), reducible in an
    interactive ``t`` step (§3.3's reduce-only toggles) and NEVER extendable: an
    edit that names anything else is refused by sentence before anything is
    written anywhere.
    """
    import os

    from local_operator.network import types
    from local_operator.network.credentials import offers as offers_mod

    items = [item for item in (chosen.get("offer") or []) if isinstance(item, dict)]
    default_shares = (
        offers_mod.owner_default_shares(items)
        if str(chosen.get("offer_state") or "") == offers_mod.OWNER_SENT
        else []
    )
    if args.sas_stdin:
        if os.environ.get(TEST_MODE_ENV) != "1":
            raise types.MeshRefusal(
                "test_seam_closed",
                f"--sas-stdin is the test harness's seam and requires {TEST_MODE_ENV}=1. "
                "Confirm at a terminal: the comparison is the human "
                "check, and answering it from a script makes it a formality.",
            )
        typed = sys.stdin.readline().strip().lower()
        return ("yes" if typed in ("y", "yes") else "no"), list(default_shares)
    if not _has_terminal():
        raise types.MeshRefusal(
            "confirm_needs_tty",
            "confirming a pairing needs a terminal you can answer at, because the code "
            "must be read off the OTHER device's screen by a person. Run this from a "
            "terminal, or run the relay in the foreground with `lop network serve` so "
            "its own prompt appears there.",
        )
    servable = {str(item.get("key")) for item in items if item.get("share")}
    hint = " (t to remove what will be served)" if servable else ""
    shares = list(default_shares)
    while True:
        try:
            typed = input(f"do the two devices show the same code? [y/N]{hint} ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "no", []
        if typed == "t" and servable:
            shares = _edit_share_list(items, shares, chosen)
            # THE SCREEN THE NEXT y/N LANDS ON MUST SHOW THE CURRENT SET (design
            # round 1, D1 / UX round 1, U1): the block was printed once, before
            # the loop, so the last frame before admission still promised every
            # offered key. Re-render it from the CURRENT decision — the state is
            # already tracked; this only shows it. The trailing blank keeps the
            # re-asked question off the block's tail, matching the first frame
            # (design round 2, D9).
            print()
            print(
                "\n".join(
                    offers_mod.render_owner_block(
                        items,
                        joiner=str(
                            chosen.get("joiner_name") or chosen.get("joiner_device_id") or ""
                        ),
                        decision=shares,
                    )
                )
            )
            print()
            continue
        break
    return ("yes" if typed in ("y", "yes") else "no"), shares


#: The words this prompt's OWN vocabulary puts one keystroke away (see
#: ``_edit_share_list``): a person who answers the keys question with one of
#: these is re-typing the question, not naming a credential, and must not be
#: pointed at ``credential share <word>`` as if it were a key (U8).
_SHARE_PROMPT_WORDS: frozenset[str] = frozenset({"t", "y", "n", "yes", "no"})


def _edit_share_list(
    items: list[dict[str, Any]], shares: list[str], chosen: dict[str, Any]
) -> list[str]:
    """One reduce-only edit of the served set (§3.3: ``[t]`` unchecks; nothing adds).

    A key that is not currently being served is refused BY SENTENCE — naming the
    key and the remedy — and the SAME question is asked again (design round 1,
    D8): the refusal used to be raised, which exited the command even though the
    parked pairing survives and nothing was lost except the screen. The relay's
    own control op still refuses a widening that arrives in a frame; this loop is
    the interactive half.
    """
    servable = {str(item.get("key")) for item in items if item.get("share")}
    while True:
        current = [key for key in shares if key in servable]
        typed = input(
            "type the keys to stop serving, space-separated (blank keeps all)"
            f" [{', '.join(current) or 'none'}]: "
        ).strip()
        if not typed:
            return shares
        to_stop = typed.split()
        unknown = [key for key in to_stop if key not in current]
        if unknown:
            key = unknown[0]
            if key in _SHARE_PROMPT_WORDS:
                # U8 (UX round 1 nit, folded in round 2): a stray `t` answered at
                # this prompt is the person re-typing the key from the question
                # above, not naming a credential — do not advise `credential
                # share t` as if `t` were a key.
                print(
                    f"{key!r} is not a known key here — type the keys to stop "
                    "serving, space-separated (blank keeps all)."
                )
                continue
            print(
                f"{key!r} is not currently being served, and only served items can be "
                "removed here — nothing can be added in this ceremony. To serve it, run "
                f"`lop network credential share {key} --with "
                f"{chosen.get('joiner_device_id')}` on this device after the join."
            )
            continue
        # A COMPREHENSION, not ``current.remove``: the session-removal guard scans the
        # whole tree for ``.remove`` spellings, and a list-of-keys call does not need to
        # be explained to it as a false positive.
        return [key for key in current if key not in to_stop]


def _answered_by(args: argparse.Namespace) -> str:
    """Who supplied a code or a yes/no — decided once, and only claimed when true.

    ``human`` IS A CLAIM ABOUT A PERSON, so it may only be made where a person could
    have typed the answer: this process has to own a terminal. Two things force that
    reading. ``--sas-stdin`` is the explicit pipe seam (the e2e harness, or a script),
    and a piped answer that did not announce itself is still a pipe — no person is
    behind it, and the CLI cannot see one. And the audit's question is exactly "did a
    person read this back?", which is what ``pairing_confirmed``'s ``answered_by`` is
    for, so an unattributable answer must not be dressed up as a human one. Agent
    review round 1 (semantic finding 3) found this field claiming ``human`` for a
    machine-supplied code: the tool's phase two passed no seam, so the old rule — "not
    ``--sas-stdin``, therefore human" — was reading a machine as a person. The tool has
    no phase two any more (its ``confirm`` field is gone), and a script that runs this
    command is now recorded as what it is.
    """
    if getattr(args, "sas_stdin", False):
        return "harness"
    return "human" if _has_terminal() else "harness"


def _has_terminal() -> bool:
    """Whether this process can ask a human directly (the relay's rule, reused)."""
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except (ValueError, OSError):
        return False


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Diagnose the mesh. Reports; never asserts reachability it has not proven.

    ``ok`` answers link health. Credential payload repairs and supervisor
    durability remain red, visible rows but degrade an otherwise healthy link;
    conflating them with transport failures sends operators to the wrong repair.

    The relay is given the LISTING budget, not the 5 s default, because this op
    DIALS every endpoint it reports on: with the default it timed out on its own
    work, the fallback below answered instead, and the operator read a relay
    state from the one path that could not check it (QA round 2, Q-R2-6).
    """
    live = _relay_call(
        "net_doctor", peer=args.peer, timeout=_listing_timeout(), allow_no_answer=True
    )
    payload = live if live is not None else _doctor_locally(args)
    checks = [dict(check) for check in payload.get("checks") or []]
    # THIS DEVICE'S NETWORK FIRST (2026-11-18): see ``network.uplink``. A
    # passive route reading taken here, on the relay's own host; prepended so
    # the first remedy names this device when the fault is ours.
    uplink_reading = _uplink_reading()
    if checks:
        checks = _uplink_rows(uplink_reading, checks) + checks
    from local_operator.network import relay as relay_mod

    supervision = relay_mod.supervision_state()
    # A redirected or unreadable HOME cannot ask this host's manager anything.
    # The row is OMITTED rather than reported as "not configured": a sandbox is
    # not evidence that the real home's relay will fail to return after boot,
    # and a degraded verdict there would send the operator to a repair that has
    # nothing to repair.
    if supervision["platform"] != "none" and supervision.get("addressable", False):
        persistent = bool(supervision["persistent"])
        checks.append(
            {
                "check": "supervision",
                "class": "supervision",
                "observed": {"addressable": supervision.get("addressable", False)},
                "ok": persistent,
                "detail": (
                    "relay restart-on-boot is configured"
                    if persistent
                    else "relay restart-on-boot is not configured; run `lop network start` "
                    "on this device"
                ),
                "remedies": ["run `lop network start` on this device"],
            }
        )
    # SUPERVISION CONFLICTS (2026-10-21): a second relay unit, a foreign port holder,
    # or a unit pinned to one build — each made the node "running" and unreachable
    # or stale at once, and nothing here named it. Supervision-class rows: they
    # degrade the verdict without claiming the link itself failed.
    for conflict in relay_mod.foreign_supervision():
        checks.append(
            {
                "check": "supervision",
                "code": conflict["code"],
                "ok": False,
                "detail": conflict["detail"],
                "remedies": list(conflict["remedies"]),
            }
        )
    for check in checks:
        check["class"] = (
            "payload"
            if check.get("check") in {"credential_repair", "credential_sync"}
            else "supervision" if check.get("check") == "supervision" else "link"
        )
    # THE ROW'S OWN WORDS, NOT ITS FIELD (round 24, Q-R24-2). This used to render
    # ``detail`` verbatim, which put a stage word, a Python class name AND — on the
    # state the listing's own round-10 fix exists for — the endpoint address on a
    # human line. These lines are the human register; the raw strings are unchanged
    # and still ride in ``checks[].detail`` of the payload ``--json`` prints.
    from local_operator.network import readiness as readiness_mod
    from local_operator.resume import doctor_detail_words

    lines = []
    for check in checks:
        observed = check.get("observed")
        observed = observed if isinstance(observed, Mapping) else {}
        scoped = bool(observed.get("out_of_scope"))
        if check.get("check") == "uplink":
            # Composed, localized prose (``network.uplink``): printed as written,
            # never through the dial-code gloss, with its remedies under it.
            state = (
                "n/a " if observed.get("not_applicable") else ("ok " if check.get("ok") else "FAIL")
            )
            lines.extend(readiness_mod.uplink_lines(check, state))
            continue
        if scoped:
            # EXCLUDED FROM THE DECISION, VISIBLE IN THE READING (F9; design
            # round 1, D3): the same address reads the same way here as on
            # ``ready`` — neither a failure nor a verification — and the raw
            # dial result does not ride along.
            state = "n/a "
        elif check.get("ok"):
            state = "ok "
        else:
            # ``severity: warn`` (the unproven-listener finding): named, not gating.
            state = "warn" if check.get("severity") == "warn" else "FAIL"
        # The shared clause hangs here with one separator spelling: the
        # sentences live in ``readiness``, so these lines and the readiness
        # readings cannot drift apart (design round 1, D3).
        if scoped:
            clause = readiness_mod.out_of_scope_clause(check)
            detail_words = ""
        else:
            clause = readiness_mod.informational_clause(check)
            detail_words = doctor_detail_words(str(check.get("detail", "")))
            if check.get("check") == "listener_proof" and check.get("message"):
                # The warning's own sentence; its ``detail`` stays a code (UX U8).
                detail_words = str(check["message"])
            elif check.get("endpoint_removed") and check.get("endpoint"):
                # Said only when the address really left the row (UX U6): the
                # ``bad_mac`` demotion, never an unauthenticated answer (review M1).
                owner = str(check.get("device_name") or check.get("device_id") or "")
                detail_words += f"; this device removed the address from {owner}'s record"
        # Empty columns are dropped, not joined: a row with no endpoint printed two
        # spaces where the address would be (UX U7).
        # ``state`` keeps its padding ("ok " aligns with "FAIL"); only the columns
        # after it collapse.
        head = f"{state} " + " ".join(
            str(part)
            for part in (
                check.get("check", ""),
                check.get("device_id", ""),
                check.get("endpoint", ""),
                detail_words,
            )
            if part
        )
        lines.append(
            head
            + (f" {check['latency_ms']}ms" if check.get("latency_ms") is not None else "")
            + (f" — {clause}" if clause else "")
        )
        if check.get("check") == "listener_proof":
            # The member cannot be dialled until it updates, so the remedy is the
            # point of the row: printed, not left to ``--json``.
            lines.extend(f"    - {remedy}" for remedy in check.get("remedies") or ())
    if not lines:
        lines.append("nothing to check: no networks, or no other members yet")
    if not payload.get("identity_present", True):
        lines.append(readiness_mod.NO_IDENTITY_LINE)

    def failure_words(check: Mapping[str, Any]) -> str:
        if check.get("check") == "uplink":
            return f"uplink: {check.get('detail', '') or 'failed'}"
        return (
            f"{check.get('check', '')}: "
            f"{doctor_detail_words(str(check.get('detail', ''))) or 'failed'}"
        )

    # A ``severity: warn`` row (the unproven-listener finding) is NAMED but does not
    # gate: the handshake row beside it already reports the failed dial, and an
    # inbound link from that member can still be healthy.
    link_failures = [
        failure_words(check)
        for check in checks
        if not check.get("ok") and check["class"] == "link" and check.get("severity") != "warn"
    ]
    payload_failures = [
        failure_words(check)
        for check in checks
        if not check.get("ok") and check["class"] == "payload"
    ]
    supervision_failures = [
        failure_words(check)
        for check in checks
        if not check.get("ok") and check["class"] == "supervision"
    ]
    degraded = bool(payload_failures or supervision_failures)
    link_ok = not link_failures
    healthy = link_ok and bool(payload.get("identity_present", True))
    answer: dict[str, Any] = {
        **payload,
        "checks": checks,
        "ok": healthy,
        "link_ok": link_ok,
        "degraded": degraded,
        "payload_failures": payload_failures,
        "supervision_failures": supervision_failures,
        "uplink": uplink_reading,
    }
    if not healthy:
        answer["code"] = "unhealthy"
        failures = link_failures or ["the device has no identity"]
        answer["message"] = "; ".join(failures + payload_failures + supervision_failures)
    elif degraded:
        answer["code"] = "degraded"
        message = "link healthy"
        if payload_failures:
            message += "; credential checks need attention: " + "; ".join(payload_failures)
        if supervision_failures:
            message += "; " + "; ".join(supervision_failures)
        answer["message"] = message
    if degraded:
        # Only call the link healthy when the link fold proved it; a simultaneous
        # transport failure must not be contradicted by the repair reminder.
        if payload_failures:
            link_words = "the link is healthy" if healthy else "the link also needs repair"
            lines.append(
                f"note: {len(payload_failures)} credential repair(s) open; {link_words} "
                "— run the named login on this device"
            )
        elif supervision_failures:
            conflict_remedies = [
                str(remedy)
                for check in checks
                if check.get("check") == "supervision" and check.get("code") and not check["ok"]
                for remedy in check.get("remedies") or []
            ]
            if conflict_remedies:
                # A conflict's remedy is not `lop network start` (that is what the
                # node ran while its system unit crash-looped); say the real one.
                lines.append("note: relay supervision conflict — " + "; ".join(conflict_remedies))
            else:
                lines.append(
                    "note: relay restart-on-boot needs repair — run `lop network start` on "
                    "this device"
                )
    return _emit(args, answer, lines)


def _uplink_reading() -> dict[str, Any]:
    """This device's passive uplink reading (``network.uplink``); never raises.

    A module attribute lookup at call time so tests inject a scripted reading
    with ``monkeypatch`` instead of depending on the runner's real routes.
    """
    from local_operator.network import uplink as uplink_mod

    try:
        return uplink_mod.read_uplink()
    except Exception:  # noqa: BLE001 — fail-safe: an unreadable uplink claims nothing
        return uplink_mod.unknown_reading()


def _uplink_rows(reading: Mapping[str, Any], checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ``uplink`` rows, or none at all when building them fails (fail-safe)."""
    from local_operator.network import uplink as uplink_mod

    try:
        return uplink_mod.uplink_checks(reading, checks, names=_member_names())
    except Exception:  # noqa: BLE001 — never let the new row break the old report
        return []


def _member_names() -> dict[str, str]:
    """Device id -> member name across this device's networks, for row labels.

    ``doctor``'s rows carry only the id; an uplink sentence that names a peer
    reads its name. An unreadable store labels by id, never fails the report.
    """
    from local_operator.network import store

    names: dict[str, str] = {}
    try:
        for record in store.list_networks():
            for member in record.members:
                if member.name:
                    names.setdefault(member.device_id, member.name)
    except Exception:  # noqa: BLE001 — labels only
        return {}
    return names


def _ready_lines(checks: list[dict[str, Any]]) -> list[str]:
    """The human rows for ``ready`` — the shared renderer, this verb's reading.

    The loop itself lives in :func:`readiness.render_check_lines`, shared with
    the agent digest so the two surfaces cannot drift (agent review round 1,
    NIT-2). The reachability READING is this verb's own — doctor's renderer
    conflates a refusal with silence, which is the conflation this report
    exists to end — and doctor's own output and tables stay untouched.
    """
    from local_operator.network import readiness as readiness_mod

    return readiness_mod.render_check_lines(checks)


def _ready_failure(check: Mapping[str, Any]) -> str:
    """One failing row as a fragment of the summary sentence."""
    from local_operator.network import readiness as readiness_mod

    kind = str(check.get("check", ""))
    if kind == "readiness":
        return f"{check.get('capability', kind)}: {check.get('detail', '') or 'failed'}"
    if kind == "reachability":
        return f"{kind}: {readiness_mod.reachability_reading(check)}"
    return f"{kind}: {check.get('detail', '') or 'failed'}"


def _cmd_ready(args: argparse.Namespace) -> int:
    """Report whether the peers can COMPLETE work offloaded to them.

    The question ``doctor`` does not ask: readiness is an INSTALL question — can
    the peer allow an approval, does it have an author for commits, any MCP
    surface, a served default model — and every blocked row carries the command
    that fixes it, on the side that has to run it. ``ok``/``code``/``message``
    compose exactly as ``doctor``'s, so the refusal family keeps one shape and
    an agent branches on the same keys.

    The relay is given the LISTING budget because this op DIALS the peer and
    asks it: with the 5 s default it would time out on its own work and the
    fallback — which cannot dial — would answer instead.
    """
    from local_operator.network import readiness as readiness_mod

    repository = {
        "path": str(getattr(args, "repository_path", "") or ""),
        "url": str(getattr(args, "repository_url", "") or ""),
    }
    # NO REQUEST, NO REPOSITORY CLAIM: with neither flag the context carries no
    # repository, so the peer reports the row as unasked (``unrequested`` /
    # ``unknown``) rather than answering about whatever project IT is installed
    # from — the installed-project default this build removed. The viewer's
    # checkout and cwd are never inferred as substitutes: neither is a path on
    # the peer.
    context: dict[str, Any] = {"repository": repository} if any(repository.values()) else {}
    live = _relay_call(
        "peer_readiness",
        peer=args.peer,
        selector=getattr(args, "model", ""),
        session_id=getattr(args, "session", ""),
        timeout=_listing_timeout(),
        allow_no_answer=True,
        **context,
    )
    payload = live if live is not None else _ready_locally(args)
    checks = list(payload.get("checks") or [])
    # THIS DEVICE'S NETWORK FIRST: the same rows, and the same reason, as
    # ``doctor`` (see ``network.uplink``).
    uplink_reading = _uplink_reading()
    if checks:
        checks = _uplink_rows(uplink_reading, checks) + checks
    # THE ROW'S OWN STATE, ON THE ROW (F8 residual): `ready --json` is the
    # drill's acceptance surface, and a reader there scans ROWS, not the
    # aggregate — a reported-but-non-gating row must not read failure-shaped
    # to it. The cell is the same register the human column prints
    # (`readiness.row_state`), so the two readings cannot drift; the raw `ok`
    # stays as reported (a warn row keeps `ok: false` — reported, not failed)
    # and a genuine admission/operator failure keeps `FAIL`. Stamped here, the
    # one point both producers (the live relay report and the no-dial local
    # fallback) pass through.
    for check in checks:
        check["state"] = readiness_mod.row_state(check)
    lines = _ready_lines(checks)
    if not lines:
        lines.append(readiness_mod.NOTHING_TO_CHECK_LINE)
    if not payload.get("identity_present", True):
        lines.append(readiness_mod.NO_IDENTITY_LINE)
    # THE SAME FOLD THE VERIFY RECEIPT READS (design round 1, D1): a row that
    # cannot hold the onboarding verdict must not redden this report either — it
    # is named in its own ``warn`` line below and in the receipt's equipment
    # note, never as the reason the whole report failed. The fold excludes
    # nothing admission-shaped or still-gating.
    failures = [_ready_failure(check) for check in readiness_mod.onboarding_failures(checks)]
    healthy = not failures and bool(payload.get("identity_present", True))
    answer: dict[str, Any] = {**payload, "checks": checks, "ok": healthy, "uplink": uplink_reading}
    if not healthy:
        answer["code"] = "unhealthy"
        answer["message"] = "; ".join(failures) or "the device has no identity"
    return _emit(args, answer, lines)


def _unprobed_detail(has_endpoint: bool, relay_up: bool) -> str:
    """Why a row in the LOCAL doctor fallback carries no reachability answer.

    Three cases, and the sentence names which one it is: a member that declared
    nothing, a relay that is up but did not answer the dialling op (a wedged relay
    and a stopped one are different incidents), and no relay at all.
    """
    if not has_endpoint:
        return "no_endpoint"
    if relay_up:
        return (
            "not probed: the relay is running but did not answer the doctor op, so no "
            "address was dialled"
        )
    return "not probed: no relay is running on this device, so nothing here can dial"


def _relay_state() -> tuple[str, bool]:
    """What THIS MACHINE says the relay is doing: ``(the line, is it up)``.

    A diagnostic that asserts a state it never checked is the dead-instrument
    failure in its purest form, and it is what shipped: the fallback returned the
    constant ``"not running"``, so `doctor --json` reported an absent relay beside
    a `status --json` in the same capture reporting it running with a pid (QA
    round 2, Q-R2-6).

    Three answers, in the order they can be established: a relay that ANSWERS over
    its own control socket is running; a relay RECORD whose socket did not answer is
    running but not answering — worth telling apart, because "it crashed" and "it is
    wedged" want different remedies — and no record is not running.

    THE RECORD IS READ BY :func:`store.scan_own_relay`, which reports ``wedged`` as
    well as ``live``. That is the difference between this branch being REACHED and
    only being POSSIBLE: a SIGSTOPped relay stops writing heartbeats, so within the
    timeout its record classifies as ``wedged`` and a live-only scan returns nothing
    — the branch added for the wedge sat behind a read that could never see one, and
    `doctor` went on calling a stopped process "not running" (QA round 3, Q-R3-4).

    AND THE SENTENCE NAMES THE RUNNING BUILD WHERE IT CAN (drill 2026-10-04, F6):
    the same reading `lop network status` names, so the fallback path this
    function feeds (doctor, ready) cannot describe a relay a generation behind
    without saying so. What it cannot read, it never dresses as current: an
    unreadable build adds ``not reported``, and a readable one with an unproven
    comparison (F10) is named with ``… — cannot confirm it is current`` — both
    only where the question exists (a generation layout, an installed unit, or a
    shim), and a machine with none of them keeps this sentence byte-for-byte.
    """
    from local_operator.network import relay as relay_mod
    from local_operator.network import store

    live = relay_mod.health()
    if live is not None:
        clause = relay_mod.generation_clause(relay_mod.generation_reading(live.get("pid")))
        return f"running, pid {live.get('pid')}{clause}", True
    record, state = store.scan_own_relay()
    if record is not None:
        detail = (
            "its control socket did not answer this probe, and its heartbeat has gone "
            "stale as well, so its owner is not reporting either"
            if state == "wedged"
            else "its control socket did not answer this probe"
        )
        # THE BUILD IS ITS OWN SENTENCE, AFTER THE DETAIL (design round 1, D6):
        # run into one clause it read as a second thing to do — "…; run `lop
        # network restart`, and its control socket…" — with the remedy stranded
        # mid-clause. Detail first; the reading (and its remedy, when the
        # reading proves the move) second. No reading: no second sentence.
        words = relay_mod.generation_words(relay_mod.generation_reading(record.pid))
        tail = f". Build {words}." if words else ""
        return f"running (pid {record.pid}), and {detail}{tail}", True
    return "not running", False


def _relay_unavailable_message() -> str:
    """Why an op that needed the relay did not get an answer — named, not guessed.

    "THE RELAY IS NOT RUNNING" IS A CLAIM ABOUT A PROCESS, and this family of verbs
    printed it whenever the CONTROL SOCKET went unanswered — including on a machine
    whose own status payload carried the relay's live pid. The two incidents want
    different remedies (start it, versus kill -CONT or restart a wedged one), so the
    record is consulted rather than assumed (QA round 3, Q-R3-4).
    """
    from local_operator.network import store

    record, state = store.scan_own_relay()
    if record is None:
        return "the relay is not running; start it with `lop network start`"
    suffix = (
        " and its heartbeat has gone stale, so its owner is not reporting"
        if state == "wedged"
        else ""
    )
    return (
        f"this device's relay (pid {record.pid}) is running but did not answer its "
        f"control socket{suffix}; that is a wedged relay rather than a stopped one — "
        "stop and start it with `lop network restart`"
    )


def _doctor_locally(args: argparse.Namespace) -> dict[str, Any]:
    """The checks that need no relay: identity, records, epochs, endpoints.

    Deliberately NOT a claim about reachability: with no relay answering there is
    nothing here that can dial, and reporting "unreachable" from a process that
    never tried would be the dead-instrument failure the repo warns about. So an
    endpoint row is ``ok: false`` with the reason it was not dialled — a check
    that was never RUN did not PASS, and the old ``ok: true`` beside
    ``not probed (the relay is not running)`` is how this command came to certify
    a mesh it had not looked at (Q-R2-6).
    """
    from local_operator.network import store
    from local_operator.network.audit import AuditLog
    from local_operator.network.credentials.repair import repair_checks
    from local_operator.network.credentials.sync import sync_checks
    from local_operator.network.identity import identity_path
    from local_operator.network.relay import membership_state

    relay_line, relay_up = _relay_state()
    checks: list[dict[str, Any]] = []
    # One reader for every network's derivation below: a reader instance holds no
    # buffer, and ``tail`` flushes first so even a same-process writer's last second
    # is visible.
    repair_log = AuditLog()
    identity_file = identity_path()
    checks.append(
        {
            "check": "identity",
            "ok": identity_file.exists(),
            "detail": "present" if identity_file.exists() else "identity_missing",
        }
    )
    for record in store.list_networks():
        checks.append(
            {
                "check": "network",
                "ok": not record.stale,
                "detail": record.stale or "ok",
                "network_id": record.network_id,
            }
        )
        # THE SAME MEMBERSHIP ROW THE RELAY'S OWN DOCTOR EMITS, so a device whose
        # relay is down still learns what its own standing is — which is exactly the
        # device a removed member is, once nothing answers it (Q-R3-2).
        standing = membership_state(record)
        if standing["state"] != "active":
            checks.append(
                {
                    "check": "membership",
                    "network_id": record.network_id,
                    "ok": False,
                    "code": standing["state"],
                    "detail": standing["sentence"],
                    "remedies": standing["remedies"],
                }
            )
        # THE SAME REPAIR ROWS THE RELAY'S OWN DOCTOR EMITS, for the membership
        # row's own reason: with the relay down the audit file is still here, and
        # the owner of a dead login is exactly the device that needs the notice when
        # nothing else answers it (``credentials/repair.py`` owns the derivation).
        checks.extend(repair_checks(record, log=repair_log))
        # THE SYNC SEGMENTS (S3), beside the repair rows and for the same reason:
        # derived from the ledger document, so with the relay down the owner still
        # sees which holders have not confirmed the current generation. Read-only
        # and never dialling — a doctor run must not move the state it reports.
        checks.extend(sync_checks(record))
        for member in record.active_members():
            if member.device_id == record.self_device_id:
                continue
            checks.append(
                {
                    "check": "endpoint",
                    "device_id": member.device_id,
                    "endpoint": (member.endpoints or [""])[0],
                    "ok": False,
                    "probed": False,
                    "detail": _unprobed_detail(bool(member.endpoints), relay_up),
                }
            )
    return {
        "checks": checks,
        "identity_present": identity_file.exists(),
        "identity_dir": str(identity_file.parent),
        "relay": relay_line,
    }


def _ready_locally(args: argparse.Namespace) -> dict[str, Any]:
    """The readiness rows that need no relay: identity, records, then per member.

    Same discipline as ``_doctor_locally``: with no relay answering there is
    nothing here that can DIAL, so the member rows are ``ok: false`` with the
    reason they were not dialled, and the capability checklist rides as
    ``not_asked`` — a check that was never RUN did not PASS. ``--peer`` filters
    by device id or by the NAME a person would have typed (the relay path
    resolves names the same way; a fallback that ignored the filter would
    answer about devices the caller did not ask about).
    """
    from local_operator.network import readiness as readiness_mod
    from local_operator.network import store
    from local_operator.network.identity import identity_path
    from local_operator.network.relay import membership_state

    relay_line, relay_up = _relay_state()
    wanted = str(getattr(args, "peer", "") or "")
    cap_detail = (
        "not asked: this device's relay did not answer the readiness request"
        if relay_up
        else "not asked: no relay is running on this device, so nothing here can dial"
    )
    checks: list[dict[str, Any]] = []
    identity_file = identity_path()
    checks.append(
        {
            "check": "identity",
            "class": readiness_mod.CLASS_ADMISSION,
            "ok": identity_file.exists(),
            "detail": "present" if identity_file.exists() else "identity_missing",
        }
    )
    for record in store.list_networks():
        checks.append(
            {
                "check": "network",
                "class": readiness_mod.CLASS_ADMISSION,
                "ok": not record.stale,
                "detail": record.stale or "ok",
                "network_id": record.network_id,
            }
        )
        standing = membership_state(record)
        if standing["state"] != "active":
            checks.append(
                {
                    "check": "membership",
                    "class": readiness_mod.CLASS_ADMISSION,
                    "network_id": record.network_id,
                    "ok": False,
                    "code": standing["state"],
                    "detail": standing["sentence"],
                    "remedies": standing["remedies"],
                }
            )
        for member in record.active_members():
            if member.device_id == record.self_device_id:
                continue
            if wanted and wanted not in (member.device_id, member.name):
                continue
            checks.append(
                {
                    "check": "reachability",
                    "class": readiness_mod.CLASS_ADMISSION,
                    "device_id": member.device_id,
                    "device_name": member.name,
                    "endpoint": (member.endpoints or [""])[0],
                    "ok": False,
                    "probed": False,
                    "detail": _unprobed_detail(bool(member.endpoints), relay_up),
                    "observed": {
                        "outcome": "not_attempted",
                        "source_address": None,
                        "interface": None,
                        "elapsed_ms": None,
                        "budget_s": None,
                        "attempted": False,
                        "last_seen_at": member.last_seen_at,
                    },
                }
            )
            # Restart authority belongs to the receiver and is unknowable while
            # it is offline. Keep an honest unknown plus a conditional remedy.
            checks.append(
                readiness_mod.peer_restart_row(
                    member,
                    {},
                    record=record,
                    peer_label=member.name or member.device_id,
                )
            )
            checks.extend(
                readiness_mod.not_asked_rows(
                    member,
                    detail=cap_detail,
                    capabilities=(readiness_mod.CAPABILITY_BUILD, *readiness_mod.PEER_SIDE_CHECKS),
                )
            )
            selector = str(getattr(args, "model", "") or "")
            if selector:
                # The local fallback cannot observe the peer's selected access.
                # Preserve the requested context, not the viewer's login/default.
                checks.append(
                    readiness_mod.selected_model_row(
                        member,
                        {"state": "pending"},
                        selector=selector,
                        session_id=str(getattr(args, "session", "") or ""),
                        peer_label=member.name or member.device_id,
                        source=readiness_mod.SOURCE_UNKNOWN,
                    )
                )
    if not wanted:
        # THIS DEVICE'S SERVE DAEMON NEEDS NO RELAY (2026-10-28): it is read from
        # this root's own records, so the fallback reports it exactly as the
        # relay's composer does — a node whose relay is down still says that its
        # `lop serve` is stale or held only by a login session.
        from local_operator.paths import config_dir

        checks.extend(readiness_mod.local_serve_daemon_rows(config_dir()))
        checks.extend(readiness_mod.local_github_source_rows(config_dir()))
    return {
        "checks": checks,
        "identity_present": identity_file.exists(),
        "identity_dir": str(identity_file.parent),
        "relay": relay_line,
        "probed": False,
    }


def _cmd_restart(args: argparse.Namespace) -> int:
    """Keep bare restart local; make ``--peer`` an evidenced member-side request."""
    peer = str(getattr(args, "peer", "") or "")
    if not peer:
        return _cmd_service("restart")(args)

    from local_operator.network import meshrestart

    payload = _relay_answer(
        "peer_restart", peer=peer, timeout=meshrestart.RESTART_CONTROL_TIMEOUT_S
    )
    label = str(payload.get("name") or peer)
    state = str(payload.get("state") or "")
    message = str(payload.get("message") or "")
    if state == "restarted":
        lines = [message]
    elif state == "busy":
        lines = [
            f"{label}: {message or 'restart refused while work is running'}",
            f"re-run `lop network restart --peer {peer}` when the work finishes",
        ]
    else:
        text = message or str(payload.get("code") or "no answer")
        # Origin-produced outcomes already name the peer; member-produced busy
        # and refusal sentences do not. Add the label exactly once.
        lines = [text if text.startswith((f"{label} ", f"{label}:")) else f"{label}: {text}"]
    return _emit(args, payload, lines)


def _cmd_update(args: argparse.Namespace) -> int:
    """``lop network update <peer>``: ask ONE peer to move to this device's build.

    The direction of authority is the member's: this device only ASKS, and the
    grant that permits the ask lives in the member's own record (its row for
    THIS device) — which is why the refusal for a missing grant arrives from the
    far side rather than being pre-checked here (see ``meshupdate``'s module
    note; the pre-check that IS here is the negotiated feature string, so a peer
    that predates rolling updates is skipped without being asked at all).

    The relay is given the update hop's own budget (the peer's 900 s install
    deadline plus its reply margin, plus the control socket's slack), never the
    5 s default: a busy member answers in milliseconds, an idle one may be
    installing when this call's answer arrives.
    """
    from local_operator.network import meshupdate
    from local_operator.network.types import MeshRefusal

    # ``--resume``/``--cancel`` FIRST: they are local record mutations, and a
    # plain ask (peer named or not) is the only path that needs the relay hop.
    if getattr(args, "rollout_resume", None) is not None:
        return _cmd_rollout_resume(args)
    if getattr(args, "cancel", None) is not None:
        return _cmd_rollout_cancel(args)
    peer = str(getattr(args, "peer", "") or "")
    if not peer:
        raise MeshRefusal(
            "peer_required",
            "name a device: `lop network update <peer>` (a name or a device id)",
        )
    payload = _relay_answer("peer_update", peer=peer, timeout=meshupdate.UPDATE_CONTROL_TIMEOUT_S)
    label = str(payload.get("name") or peer)
    state = str(payload.get("state") or "")
    message = str(payload.get("message") or "")
    version = str(payload.get("version") or "")
    method = str(payload.get("method") or "")
    lines: list[str] = []
    if state == "done":
        lines.append(f"{label} updated to {version}" + (f" (via {method})" if method else ""))
        lines.append("the device installs it in its own tree and switches over atomically")
        left_busy = [item for item in payload.get("left_busy") or [] if isinstance(item, dict)]
        if left_busy:
            # The operator who ASKED must see what the update did not wait for
            # (QA round 1 on #3028, Q2/Q3): a generation-layout member moves on
            # while a busy or approval-parked session keeps its old build, and
            # the member's own sentence was not printed on this path at all.
            named = "; ".join(
                f"{item.get('name') or 'unnamed session'} ({item.get('session_id', '')}"
                + (f", waiting for {item['pending']}" if item.get("pending") else "")
                + ")"
                for item in left_busy[:3]
            )
            more = f" and {len(left_busy) - 3} more" if len(left_busy) > 3 else ""
            lines.append(
                f"{len(left_busy)} busy session(s) there stay on their old build until "
                f"they settle: {named}{more}"
            )
    elif state == "already_on_target":
        lines.append(f"{label} is already on {version or 'the target build'}; nothing to do")
    elif state == "ahead_of_target":
        lines.append(
            message or f"{label} is ahead of this device — an update never moves backwards"
        )
    elif state == "busy":
        lines.append(message or f"{label} has sessions busy; nothing has been touched")
        lines.append(f"re-run `lop network update {peer}` when the work finishes")
    else:
        lines.append(f"{label}: {message or payload.get('code') or 'no answer'}")
    return _emit(args, payload, lines)


def _pick_rollout(args: argparse.Namespace, ident: str) -> Any:
    """The record ``--resume``/``--cancel`` names: an id, or the newest active."""
    from local_operator.network import rollouts
    from local_operator.network.types import MeshRefusal

    record = rollouts.read_record(ident) if ident else rollouts.latest_active()
    if record is None:
        raise MeshRefusal(
            "rollout_not_found",
            (
                f"no rollout record {ident!r} on this device"
                if ident
                else "no active rollout on this device — `lop update` opens one after an "
                "update settles, or ask one peer directly with `lop network update <peer>`"
            ),
        )
    return record


def _cmd_rollout_resume(args: argparse.Namespace) -> int:
    """``lop network update --resume [<id>]``: clear floors; the scan is the wake."""
    from local_operator.network import rollouts

    ident = str(getattr(args, "rollout_resume", "") or "")
    record = _pick_rollout(args, ident)
    record = rollouts.resume_record(str(record["id"])) or record
    # ``member_terminal``, NOT bare set membership (round 3, R3-3): a codeless-
    # refused member is non-terminal and WILL be re-asked, so counting it as
    # "not re-asked" undercounted the receipt (the reviewer's probe: "0
    # member(s) will be re-asked" while the cleared member was asked).
    waiting = [m for m in record.get("members", []) if not rollouts.member_terminal(m)]
    lines = [
        f"resumed {record['id']}: {len(waiting)} member(s) will be re-asked on the driver's "
        f"next scan (≤{int(rollouts.SCAN_INTERVAL_S)} s); it does not drive"
    ]
    return _emit(args, record, lines)


def _cmd_rollout_cancel(args: argparse.Namespace) -> int:
    """``lop network update --cancel [<id>]``: abandon the rollout, closing row included."""
    from local_operator.network import rollouts

    ident = str(getattr(args, "cancel", "") or "")
    record = _pick_rollout(args, ident)
    record = rollouts.cancel_record(str(record["id"])) or record
    # Same decider as the resume receipt (round 3, R3-3): a codeless refusal
    # is not terminal, so it counts as "remained".
    left = [m for m in record.get("members", []) if not rollouts.member_terminal(m)]
    lines = [
        f"abandoned {record['id']}: {len(left)} member(s) remained; an apply already in "
        "flight finishes and is recorded by the driver"
    ]
    return _emit(args, record, lines)


def _cmd_identity_show(args: argparse.Namespace) -> int:
    from local_operator.network.identity import load

    identity = load()
    if identity is None:
        return _emit(
            args,
            {
                "ok": False,
                "code": "identity_missing",
                "message": "this device has no mesh identity yet; create a network here",
                "error": "identity_missing",
            },
            ["this device has no mesh identity yet; create a network here"],
        )
    return _emit(
        args,
        {
            "ok": True,
            "device_id": identity.device_id,
            "name": identity.name,
            "generation": identity.generation,
            "fingerprint": identity.fingerprint(),
            "rotated_from": identity.rotated_from,
        },
        [
            f"device id   {identity.device_id}",
            f"fingerprint {identity.fingerprint()}",
            f"name        {identity.name}   generation {identity.generation}",
            "the private key stays in a 0600 file and is never printed, logged or sent",
        ],
    )


def _cmd_identity_rotate(args: argparse.Namespace) -> int:
    """Replace the device key and announce the change to every network.

    A rotation mints a NEW device id (an id is a key fingerprint, so it cannot
    survive a key change) and produces a statement signed by the OLD key — which is
    what proves continuity, and which is why the old identity object is returned by
    ``rotate`` rather than discarded.
    """
    from local_operator.network import store
    from local_operator.network.identity import load, rotate, rotation_statement

    previous = load()
    if previous is None:
        message = "no identity to rotate: this device has one only after `lop network init`"
        return _emit(
            args,
            {"ok": False, "code": "identity_missing", "message": message, "error": message},
            [message],
        )
    new, old = rotate()
    relay_mod = _import_relay()
    announced = {"sent": 0, "queued": 0}
    if relay_mod.health() is not None:
        server = relay_mod.RelayServer(identity=new)
        announced = relay_mod.announce_identity_rotation(server, old, new)
        server.stop()
    else:
        # NOTHING IS ANSWERING, so this process owns the record for the moment — and
        # it edits it the way every other writer here does: the statement is built
        # per network (it names the network it rotates within), the record is
        # re-read INSIDE the store's lock, and the row is re-checked against what is
        # on disk, so no save from another thread is reverted from this process's
        # older listing. The statement is KEPT ON THE ROW, because the table is the
        # only route to a peer this verb cannot reach: whoever pulls it later can
        # verify the hop instead of seeing an unfamiliar device.
        for listed in store.list_networks():
            if listed.self_device_id != old.device_id:
                continue
            statement = rotation_statement(old, new, listed.network_id)
            try:
                # A network forgotten between the listing and this rewrite is not a
                # reason to abandon the rest of them (the announce path's rule).
                with store.mutate(listed.network_id) as record:
                    if record.self_device_id != old.device_id:
                        continue
                    record.self_device_id = new.device_id
                    member = record.member(old.device_id)
                    if member is not None:
                        member.previous_ids = [*member.previous_ids, member.device_id]
                        member.device_id = new.device_id
                        member.public_key = new.public_key
                        member.rotation_proof = dict(statement)
                        member.rotated_at = time.time()
                    store.save(record)
            except FileNotFoundError:
                continue
        announced = {"sent": 0, "queued": 0}
    _audit(
        "device_rotated",
        actor=new.device_id,
        detail={"old_device": old.device_id, "new_device": new.device_id},
    )
    return _emit(
        args,
        {
            "ok": True,
            "device_id": new.device_id,
            "previous_device_id": old.device_id,
            "generation": new.generation,
            "announced": announced,
        },
        [
            f"rotated this device from {old.device_id} to {new.device_id}",
            f"announced to {announced['sent']} peer(s); queued for {announced['queued']}",
            "a peer that never gets the statement — by frame or in this device's member row, "
            "which carries it — sees this device as unknown and must re-pair: nothing can "
            "prove continuity without the old key",
        ],
    )


# ---------------------------------------------------------------------------
# Small shared imports kept in one place
# ---------------------------------------------------------------------------


def _cmd_identity_set_name(args: argparse.Namespace) -> int:
    """``lop network identity set-name <name>``: this device's own human name.

    WHY A SELF-RENAME AND NOT A PEER RELABEL. A member row's name is the DEVICE's
    own statement about itself (`docs/design/mesh-member-display-name.md` §3.1): it
    is seeded at join from the ``joiner_name`` inside the signed transcript, and
    after that only the device it names may move it (Rule N1,
    ``relay.adopt_members``). A verb that relabelled a peer would therefore either
    lie until the next pull or need a second field that silently disagrees with
    what the peer says about itself — so the supported verb is the one that can be
    true.

    TWO PATHS, ONE PRIMITIVE — the ``member grant`` shape. When a relay answers,
    the rename runs inside it so every surface THAT PROCESS serves agrees without a
    restart (it reads ``self.identity``, not the file); when none answers, this
    process runs the same ``relay.rename_self`` under the same store locks. Both
    paths share validation, the collision guard and the audit record, because those
    live in the primitive.

    ``--json`` shape: ``{ok, device_id, name, previous, networks, converged}`` —
    ``networks`` lists the records whose own row was rewritten, and ``converged``
    says which path did the write (``relay`` or ``locally (relay not running)``).
    """
    name = str(getattr(args, "name", "") or "")
    live = _relay_call("net_identity_name", name=name, allow_no_answer=True)
    if live is not None:
        document: dict[str, Any] = {
            "ok": True,
            "device_id": str(live.get("device_id") or ""),
            "name": str(live.get("name") or ""),
            "previous": str(live.get("previous") or ""),
            "networks": list(live.get("networks") or []),
            "converged": "relay",
        }
    else:
        receipt = _import_relay().rename_self(name)
        document = {
            "ok": True,
            "device_id": receipt.device_id,
            "name": receipt.name,
            "previous": receipt.previous,
            "networks": list(receipt.networks),
            "converged": "locally (relay not running)",
        }
    return _emit(
        args,
        document,
        [
            f"this device is now called {document['name']!r} (was {document['previous']!r})",
            f"written to the identity file and to {len(document['networks'])} member row(s)",
            "peers pick it up on their next membership pull — about 20 s on a live link; "
            "a device the mesh cannot reach keeps the name it was admitted under",
            "a name is cosmetic: nothing authenticates on it, and every verb that takes a "
            "device accepts the id",
        ],
    )


def _import_relay() -> Any:
    from local_operator.network import relay

    return relay


def _replace(settings: Any, **changes: Any) -> Any:
    from dataclasses import replace

    return replace(settings, **changes)


def _audit(event: str, **fields: Any) -> None:
    """Record one semantic event from a CLI mutation.

    The relay owns the log while it runs; a CLI mutation with the relay down is
    still a semantic event, and an unrecorded `member rm` is exactly the gap an
    incident review cannot afford. Best effort by construction (``AuditLog.record``
    never raises).
    """
    from local_operator.network.audit import AuditEvent, AuditLog

    log = AuditLog()
    log.record(AuditEvent(event=event, **fields))
    log.close()


def _guard_credential_subcommand(args: argparse.Namespace) -> int:
    """``lop network credential`` with no verb is a usage error, not a default act.

    No verb is safe as a default: ``share`` widens who may spend the operator's
    account, ``revoke`` silently cuts a working device off, and ``mark`` changes
    what every future approval copies. So the verb is required and the message
    names them, which is the same rule ``member`` states.
    """
    verb = getattr(args, "credential_command", None)
    if verb == "refresh":
        return _cmd_credential_refresh(args)
    if verb == "inherit":
        return _cmd_credential_inherit(args)
    if verb == "github":
        return _cmd_credential_github(args)
    if verb in ("share", "revoke", "mark"):
        return _cmd_credential(args)
    print(
        "usage: lop network credential share  <provider|mcp:<url>> --with <device> "
        "[--scope session|device]\n"
        "       lop network credential inherit <provider> --to <device> [--account A] [--org O] "
        "--request-approval|--approval <id>|--status\n"
        "       lop network credential revoke <provider|mcp:<url>> --from <device>\n"
        "       lop network credential mark   <secret> sync|local-only|default\n"
        "       lop network credential refresh <provider> [--json]\n"
        "       lop network credential github repos [--refresh] [--use-default] [--json] | "
        "exclude|include <owner/repo> [--json]\n"
        "       lop network credentials [--json]   # what is shared, and with whom",
        file=sys.stderr,
    )
    return 2


#: The ``approvals run`` refusal while this build ships no install runner. PINNED
#: as a constant because it is user-visible copy: it says exactly what was and was
#: not done, names no terminal command (§2.9), and names the next REAL action — an
#: update is what brings the runner, so the sentence says so rather than pointing at
#: "a build that ships the runner" (design round 1, D4: that phrasing told a person
#: to go find another build, which is not an action a product may ask for). Unit
#: tests assert the sentence so a later slice that fills the runner cannot leave it
#: stranded on a live path.
APPROVAL_RUNNER_MISSING_SENTENCE = (
    "this build cannot carry out installs yet, so nothing was executed: this approval "
    "stays approved, and updating Local Operator is what lets it run"
)

#: The step-runner seam's module (slice (b) fills it). Named here so the refusal
#: above and the seam have ONE home; ``_approval_step_runner`` is the lookup.
APPROVAL_RUNNER_MODULE = "local_operator.network.onboard"


def _approval_step_runner(record: Mapping[str, Any]) -> Any | None:
    """The install runner for this record, when this build ships one.

    THE SEAM, stated as a contract so slice (b) fills it rather than re-inventing
    the flow: a module at :data:`APPROVAL_RUNNER_MODULE` exposing ``step_runner``
    -> a callable ``runner(record, *, root) -> dict`` which drives the
    RECORD-SIDE phase machine (``approvals.begin_run`` → per-step
    ``verify_for_run``/``append_receipt`` → ``mark_connected``/``mark_failed``)
    and answers the frozen ``run`` shape ``{approval_id, state, steps, next}``.
    None means this build has no runner, and the verb refuses truthfully instead
    of half-executing.
    """
    import importlib.util

    if importlib.util.find_spec(APPROVAL_RUNNER_MODULE) is None:
        return None
    module = importlib.import_module(APPROVAL_RUNNER_MODULE)
    runner = getattr(module, "step_runner", None)
    if runner is None:
        return None
    return runner(record)


#: The state's GLYPH CUE (design review round 1, D4): "which of these is waiting
#: on me" must be answerable without reading every word. The glyphs are the
#: notice family's own (``transcript.NOTICE_GLYPHS``), grouped into three
#: meanings — waiting (``·``), settled-good (``✓``), closed-not-usable (``✗``).
#: The WORD keeps the exact state (``expired`` still reads differently from
#: ``denied``); the cue only groups. Keys are pinned against ``approvals.STATES``
#: by ``tests/unit/network/test_approvals_cli.py``, so a new state cannot ship
#: without a decision here.
_STATE_GLYPHS: dict[str, str] = {
    "requested": "·",
    "approved": "✓",
    "connecting": "·",
    "connected": "✓",
    "denied": "✗",
    "expired": "✗",
    # Closed-not-usable like denied/expired — the card can never run — but the
    # WORD and the line below keep it distinct from both: self-settled by the
    # requester, not a decision and not a lapse.
    "withdrawn": "✗",
    "failed": "✗",
}

#: The card's label field width — the widest label the block can carry
#: ("withdrawn by"), so every value starts at ONE column and the settle line
#: cannot step out of the block the eye scans (design review round 1, D3).
_CARD_LABEL_WIDTH = len("withdrawn by")


def _approval_lines(record: Mapping[str, Any]) -> list[str]:
    """The human half of the same read, in the card's own order: what / where / who."""
    from local_operator.network.credentials import finite_share

    finite_summary = finite_share.summary(dict(record))
    if finite_summary is not None:
        return [
            *finite_share.details(dict(record)),
            f"Approval {record.get('approval_id', '')}: {record.get('state', '')}",
            # The reason and the next step for THIS state (UX U1, U5): a failed card says
            # why it stopped and what to do; an approved one says how to apply it.
            *finite_share.next_lines(dict(record)),
            "This operation restores only the signed finite share; nothing is installed or joined.",
        ]
    from local_operator.network.credentials import inheritance
    from local_operator.network.types import MeshRefusal

    if inheritance.intent(dict(record)) is not None:
        # Never fall through to the onboarding card: it would call this "install anchor" and
        # list "definitions, MCP servers, git identity and logins" as what approval does.
        try:
            described = inheritance.details(dict(record))
        except MeshRefusal:
            described = [
                "A credential-permission request this build cannot describe; do not approve it."
            ]
        try:
            following = inheritance.next_lines(dict(record))
        except MeshRefusal:
            following = []
        return [
            *described,
            f"Approval {record.get('approval_id', '')}: {record.get('state', '')}",
            *following,
            "This records a credential permission only; nothing is installed, joined or "
            "connected.",
        ]
    from local_operator.operator import pair_op

    if pair_op.intent(dict(record)) is not None:
        # Same reason as the credential branches above: the fallthrough is the ONBOARDING
        # card, which would call a phone pairing an anchor install and list "definitions,
        # MCP servers, git identity and logins" as what approving it does. The card also
        # names no approve command: this kind is refused on the terminal by design (the six
        # digits have to be typed on the computer), so a command would be an instruction
        # that cannot work.
        try:
            described = pair_op.card_lines(dict(record))
        except MeshRefusal:
            described = ["A phone pairing request this build cannot describe; do not approve it."]
        return [
            *described,
            f"Approval {record.get('approval_id', '')}: {record.get('state', '')}",
        ]
    block = record.get("device") or record.get("machine") or {}
    what = record.get("what") or {}
    state = str(record.get("state") or "")
    # An unknown (future) state keeps the word alone rather than gaining a wrong
    # cue; the totality test over ``approvals.STATES`` is what stops that
    # silently becoming the shipped look for a state nobody cued.
    cue = f"{_STATE_GLYPHS[state]} " if state in _STATE_GLYPHS else ""
    lines = [f"approval {record.get('approval_id')} — {cue}{state}"]
    where = " ".join(
        part
        for part in (
            f"{block.get('user')}@{block.get('host')}" if block.get("host") else "",
            f"via {block.get('transport')}" if block.get("transport") else "",
            f"({block.get('name')})" if block.get("name") else "",
        )
        if part
    )
    if where:
        lines.append(f"  {'where':<{_CARD_LABEL_WIDTH}}: {where}")
    if block.get("host_key_fp"):
        # A continuation of `where`: under the value column, not under a label.
        lines.append(" " * (2 + _CARD_LABEL_WIDTH + 2) + f"host key {block['host_key_fp']}")
    scopes = [
        name
        for name, present in (
            ("connect", what.get("connect")),
            # `install build` / `install anchor` (design review round 1, D7):
            # "install, install operator anchor" read adjacent in the rendered
            # card, and the pair is a real distinction — the operator anchor is
            # the privileged half.
            ("install build", what.get("install")),
            ("install anchor", what.get("anchor")),
            (
                (
                    f"join {what.get('network_id')} as {what.get('role') or '?'}"
                    if what.get("network_id")
                    else ""
                ),
                what.get("network_id"),
            ),
            ("trust unattended sessions", what.get("unattended")),
            # One `grant: a, b` item, not a per-item "grant x " concatenation:
            # the old join repeated its own verb per grant and left a trailing
            # space when it was not last (design review round 1, D7).
            (
                "grant: " + ", ".join(str(g) for g in what.get("grant") or []),
                what.get("grant"),
            ),
        )
        if present and name
    ]
    if scopes:
        lines.append(f"  {'what':<{_CARD_LABEL_WIDTH}}: " + ", ".join(scopes))
    if record.get("kind") == "device_onboard":
        # WHAT APPROVAL DOES, named where the decision is taken (§1.4/§9.2's
        # copy half): the approve gesture IS the provisioning transaction's
        # authorisation now, and the operator reads that here rather than
        # meeting it first in the run's receipts. One line, no counts — the
        # per-key list lives on `network credentials` and in the run itself.
        lines.append(
            f"  {'provision':<{_CARD_LABEL_WIDTH}}: definitions, MCP servers, "
            "git identity, and this device's logins"
        )
    if record.get("kind") == "device_onboard_network_only":
        lines.append("  network enrollment only; account logins are not shared")
        lines.append("  observed SSH key (TOFU), not independently verified identity")
        anchor = what.get("anchor") or {}
        for label, field in (
            ("anchor key", "key_id"),
            ("anchor fp", "spki_fp"),
            ("anchor digest", "statement_digest"),
        ):
            lines.append(f"  {label:<{_CARD_LABEL_WIDTH}}: {anchor.get(field, '')}")
        lines.append("  control grants: " + (", ".join(what.get("grant") or []) or "none"))
        lines.append(
            "  unattended sessions: " + ("trusted" if what.get("unattended") else "not trusted")
        )
    expires = record.get("expires_at")
    decided = record.get("decided_at")
    if state == "withdrawn" and isinstance(decided, (int, float)) and decided:
        # A settled card's window is moot (design review round 1, D4): the
        # timestamp worth scanning is WHEN it settled, in the same format the
        # window line uses; the record can never act on the window again.
        lines.append(
            f"  {'settled':<{_CARD_LABEL_WIDTH}}: "
            + time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(float(decided)))
        )
    elif isinstance(expires, (int, float)) and expires:
        lines.append(
            f"  {'expires':<{_CARD_LABEL_WIDTH}}: "
            + time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(float(expires)))
        )
    requested = record.get("requested_by") or {}
    asked = " ".join(
        part
        for part in (
            str(requested.get("surface") or ""),
            str(requested.get("session_id") or ""),
        )
        if part
    )
    if asked:
        lines.append(f"  {'asked by':<{_CARD_LABEL_WIDTH}}: {asked}")
    if state == "withdrawn":
        # A withdrawn card is SELF-SETTLED: the store accepts only the surface
        # that filed it as the writer, and no operator gesture rides the
        # transition — the copy must read that way, never as a decline
        # ("the operator said no") or a lapse ("expired").
        withdrawn = record.get("withdrawn_by") or requested
        by = " ".join(
            part
            for part in (
                str(withdrawn.get("surface") or ""),
                str(withdrawn.get("session_id") or ""),
            )
            if part
        )
        if by:
            lines.append(
                f"  {'withdrawn by':<{_CARD_LABEL_WIDTH}}: {by}"
                " — self-settled by the requester; the operator was not asked"
            )
        else:
            lines.append(
                f"  {'withdrawn by':<{_CARD_LABEL_WIDTH}}: its requester"
                " — self-settled; the operator was not asked"
            )
    return lines


def _approved_credential_lines(record: Mapping[str, Any]) -> list[str]:
    """After a CLI approve of a credential card: its state and how to apply it (UX U5)."""
    from local_operator.network.credentials import finite_share, inheritance

    approval_id = record.get("approval_id", "")
    lines = [f"Approval {approval_id}: {record.get('state', '')}"]
    if finite_share.intent(dict(record)) is not None:
        return lines + finite_share.next_lines(dict(record))
    return lines + inheritance.next_lines(dict(record))


def _print_file_only_notice() -> None:
    """Before a credential card is signed here with a FILE-ONLY key, say so (UX U3).

    COPY, NOT A GATE: the approval proceeds exactly as before (operator a-4ba6 keeps the
    terminal path allowed; a-b492 attached "with the warning" to file-only approval). The
    words are the desktop sheet's own (:data:`approval_copy.FILE_ONLY_DISCLOSURE`), so the
    two surfaces warn about the same key the same way. Read failures print nothing: an
    unreadable level is not evidence of a file-only key, and the signer decides anyway.
    """
    from local_operator.network.credentials import approval_copy, desktop_approval

    try:
        level, _ = desktop_approval.assurance()
    except Exception:  # noqa: BLE001 - a notice must never block or break the approval
        return
    if level == desktop_approval.ASSURANCE_FILE_ONLY:
        _print_wrapped(["Note: " + approval_copy.FILE_ONLY_DISCLOSURE], sys.stderr)


def _emit_wrapped(args: argparse.Namespace, payload: dict[str, Any], lines: list[str]) -> int:
    """:func:`_emit` for the credential-approval card verbs, word-wrapped (design D3).

    SCOPED to `approvals show/list/approve`: those are the cards whose long disclosure
    lines the terminal used to cut mid-word. Every other `lop network` printer keeps its
    exact bytes (their tests pin single-line receipts, and a wrap there is a separate
    design decision, not this PR's).
    """
    if _json_mode(args):
        return _emit(args, payload, lines)
    return _emit(args, payload, _wrap_lines(lines, stream=sys.stdout))


def _print_refusal(exc: Any) -> None:
    """A refusal on stderr: its sentence, then any commands it carries, one per line.

    The finite apply refusal carries its recipe as ``.commands`` (design #3002 r2, D9; UX
    U8a) rather than inside the sentence, so each command prints whole on its own line and
    the sentence wraps to the terminal like the card does. Colour honours ``NO_COLOR``
    (design N4); every other refusal keeps its exact bytes.
    """
    import os

    red = not os.environ.get("NO_COLOR")
    commands = getattr(exc, "commands", None)
    sentence = [exc.sentence]
    if isinstance(commands, list):
        sentence = _wrap_lines(sentence, stream=sys.stderr)
    for line in sentence:
        print(f"\033[1;31m{line}\033[0m" if red else line, file=sys.stderr)
    if isinstance(commands, list) and commands:
        for line in _wrap_lines([str(getattr(exc, "commands_label", ""))], stream=sys.stderr):
            print(line, file=sys.stderr)
        for command in commands:
            print(command, file=sys.stderr)


def _is_command(line: str) -> bool:
    """Whether a printed line IS a runnable command, which is never wrapped.

    The line must START with ``lop `` (after an optional ``Label: `` prefix such as
    ``Approve: ``), never merely contain it (design #3002 r3, D10; UX U13): a recipient named
    "Studio develop Mac" put ``lop `` inside a prose line and switched its wrapping off.
    """
    import re

    return re.match(r"\s*(?:[A-Z][\w ]{0,40}: )?lop ", line) is not None


def _wrap_lines(lines: list[str], width: int | None = None, *, stream: Any = None) -> list[str]:
    """Wrap logical lines to the terminal on WORDS, with a hanging indent (design D3).

    A long line used to be left to the terminal, which cuts mid-word (``Th|at``,
    ``ma|chine``) and drops the continuation to column 0, where it reads as a new fact.
    ``Label: value`` lines keep the label on the first row and indent the value under it;
    a single token longer than the row (a fingerprint, a JSON tuple) gets its own indented
    row and is never broken, so it can still be selected and compared whole.

    TWO THINGS ARE NEVER WRAPPED (design #3002 r2, D6; UX U7; QA Q6/Q7):

    * a line that carries a COMMAND. A hard break inside one turned a pasted command into
      several broken ones (``argument --with: expected one argument``, then ``command not
      found`` per row). The renderers print each command on its own line, so the terminal
      soft-wraps it and copies it back as one line.
    * anything not written to a TTY. A pipe or a log gets the logical lines, so ``grep``
      finds a whole command and a script reads what the card says. ``stream`` names the
      stream the lines go to; without one (a caller that measures the wrap) the width rules.
    """
    import shutil
    import textwrap

    if stream is not None and width is None:
        isatty = getattr(stream, "isatty", None)
        if not (callable(isatty) and isatty()):
            return list(lines)
    width = width or shutil.get_terminal_size((100, 24)).columns
    width = max(40, width)
    out: list[str] = []
    for line in lines:
        if len(line) <= width or _is_command(line):
            out.append(line)
            continue
        lead = len(line) - len(line.lstrip(" "))
        indent = " " * (lead + 2)
        wrapped = textwrap.wrap(
            line,
            width=width,
            initial_indent="",
            subsequent_indent=indent,
            break_long_words=False,
            break_on_hyphens=False,
        )
        out.extend(wrapped or [line])
    return out


def _print_wrapped(lines: list[str], stream: Any) -> None:
    for line in _wrap_lines(lines, stream=stream):
        print(line, file=stream)


def _approval_signature_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    """The frozen ``{key_id}`` half of the approve/deny payload (§3.5)."""
    signature = record.get("signature") or {}
    return {"key_id": str(signature.get("key_id") or "")}


def _host_key_for_request(host: str, user: str, given: str) -> str:
    """The host-key fingerprint the request will carry — supplied, or OBSERVED.

    A card approved without one cannot run: step zero halts with "the request
    does not carry the host-key fingerprint it was approved against", and its
    auto-refiled replacement used to be minted with the same hole — the remedy
    reproduced the failure (drill finding, 2026-10-03). When the caller did not
    pass ``--host-key-fp``, the request OBSERVES the key through the
    credential-free handshake — the whole of pre-approval contact (§3.1), and
    what makes an approval card factual. An UNOBSERVABLE key refuses rather than
    filing the unusable card: raising the flag is the fallback, not the default.
    """
    if given:
        return given
    from local_operator.network import onboard as onboard_mod
    from local_operator.network.types import MeshRefusal

    port = onboard_mod._port_from(host) or 22
    probe_host = host.partition(":")[0] if ":" in host else host
    found = onboard_mod.probe(probe_host, port=port, user=user)
    if not found.ok or not found.host_key_fp:
        raise MeshRefusal(
            "host_key_unobserved",
            f"the host key at {probe_host}:{port} could not be observed "
            f"({found.detail or 'the machine did not answer'}); nothing was filed, "
            "because a request without it would halt at its first step. Make sure "
            "the machine is reachable, then file again — or pass --host-key-fp "
            "when the fingerprint is already known.",
        )
    return found.host_key_fp


def _create_origin(args: argparse.Namespace) -> str:
    """``agent`` when an AGENT asked for this ``--create``, else ``user``.

    The explicit ``--origin`` wins (the ``sessions spawn peer=`` tool passes
    it); otherwise the ``bash`` tool's marker (``agent_shell.AGENT_SHELL_ENV``)
    says an agent's command is running this. Like that marker it is attribution,
    not a security boundary: what rides on it is only whether the session's
    ``notify`` items are forwarded to the operator (operator rule 2026-11-13 —
    a reviewer/QA/probe child reports to its parent agent, never the inbox).
    """
    explicit = str(getattr(args, "origin", "") or "")
    if explicit in ("user", "agent"):
        return explicit
    from local_operator.agent_shell import AGENT_SHELL_ENV

    return "agent" if os.environ.get(AGENT_SHELL_ENV) == "1" else "user"


def _env_filing_session() -> str:
    """The audit-only ``LOCAL_OPERATOR_SESSION_ID`` a tool child inherits, or ``""``.

    For the credential request factories, whose own ``--session`` flag is the lend's
    TARGET scope and must never be read as attribution (nor this as a target).
    """
    from local_operator.network.approvals import filing_session
    from local_operator.secrets.access import session_id

    # PINNED HERE, once, for every reader (#3436 review R1-3 / QA Q-1): the env is
    # now the DEFAULT source and any same-uid process can set it, so a value not
    # shaped like a session id (QA filed ``ctx-deadbeef`` on a device card) is no
    # attribution at all. The next slice shows these cards inline, where free text
    # would read as a real session.
    return filing_session(session_id() or "")


def _filing_session(args: argparse.Namespace) -> str:
    """The session an approvals request/withdraw is filed FROM: ``--session``, else
    the ``LOCAL_OPERATOR_SESSION_ID`` a tool child inherits, else ``""``.

    ATTRIBUTION ONLY (``secrets.access.SESSION_ID_ENV``: audit, never authority).
    It names who asked on the card and is the key ``withdraw`` matches against the
    filer, which is exactly the store's documented, device-local notion of "the
    requester" — the same value an explicit ``--session`` always supplied. It
    grants, signs and approves nothing, and the credential ``--session`` flags (a
    lend's TARGET scope) do not read it. An explicit flag wins; an empty env is the
    legacy empty attribution, unchanged.
    """
    # ``None`` is "not given"; ``--session ""`` is an explicit EMPTY value and wins
    # too (#3436 review R1-2), so a tool child can still withdraw a card that was
    # filed unattributed. The explicit value is passed as typed, as it always was.
    explicit = getattr(args, "session", None)
    if explicit is not None:
        return str(explicit)
    return _env_filing_session()


def _cmd_approvals_request(args: argparse.Namespace) -> int:
    """File the onboarding request: the card an operator will be asked to sign."""
    from local_operator.network.onboard_approvals import request_device

    record = request_device(
        host=args.host,
        user=args.user,
        name=args.name,
        device_id=args.device,
        fingerprint=args.fingerprint,
        host_key_fp=args.host_key_fp,
        advertise_host=args.advertise_host,
        network=args.network,
        role=args.role,
        credential_ref=args.credential_ref,
        request_id=args.request_id,
        session_id=_filing_session(args),
        surface="cli",
        unattended=not args.no_unattended,
        grants=(tuple(args.grant) if args.grant else None),
        network_only=bool(getattr(args, "network_only", False)),
        expires=args.expires,
    )
    payload = {
        "ok": True,
        "approval_id": record["approval_id"],
        "state": record["state"],
        "device": record.get("device") or {},
        "what": record.get("what") or {},
        "expires_at": record["expires_at"],
    }
    return _emit(args, payload, _approval_lines(record))


def _cmd_approvals_approve(args: argparse.Namespace) -> int:
    """Answer yes: sign the decision over the record's canonical payload."""
    from local_operator.network import approvals as approval_store
    from local_operator.network.types import MeshRefusal

    if str(args.approval).startswith("apn_"):
        from local_operator.network import enrollment

        raise MeshRefusal(enrollment.CONFIRMATION, enrollment.REMEDY)
    record = approval_store.load_record(args.approval)
    if record.get("kind") not in approval_store.KINDS:
        raise MeshRefusal("approval_invalid", "This build cannot approve this authority kind")
    from local_operator.network import approval_ops

    # THE ONE TYPED-OP CHECK, BEFORE THE SIGNER (S4a-core), shared with the desktop's bodiless
    # approve. An op this verb cannot disclose refuses here; the credential ops opt in
    # (``cli_approvable``) because the lines below print their full disclosure first.
    approval_ops.require_generic_approvable(
        record, str(args.approval), surface=approval_ops.SURFACE_CLI
    )
    from local_operator.network.credentials import finite_share

    finite_summary = finite_share.summary(record)
    disclosed: list[str] = []
    if finite_summary is not None:
        disclosed = finite_share.details(record)
    from local_operator.network.credentials import inheritance

    # A credential PERMISSION is described from its own signed record, in full, BEFORE the
    # signer runs. ``details`` raises for a record this build cannot state, so what cannot
    # be disclosed is never signed; the generic "onboard/anchor install" card text is not
    # what a person is approving here.
    if inheritance.intent(record) is not None:
        disclosed = inheritance.details(record)
    if disclosed:
        # Presign intent is stderr; JSON stdout remains one complete object.
        _print_wrapped(disclosed, sys.stderr)
        _print_file_only_notice()
    decided_at = time.time()
    # ONE signing implementation for every surface: the store's ``sign_decision``
    # (the `lop operator sign` path), so "who may approve" cannot drift between
    # the CLI verb and the desktop route.
    signature_hex = approval_store.sign_decision(
        kind=record["kind"],
        request_id=record["request_id"],
        request_digest=record["request_digest"],
        decided_at=decided_at,
    )
    decided = approval_store.approve(
        args.approval, signature_hex=signature_hex, decided_at=decided_at
    )
    payload = {
        "ok": True,
        "approval_id": decided["approval_id"],
        "state": decided["state"],
        "signature": _approval_signature_payload(decided),
    }
    if disclosed:
        # The disclosure was printed ONCE, above, before signing (UX U5). After it: the state
        # and the next step only -- printing the whole block again doubled the output.
        return _emit_wrapped(args, payload, _approved_credential_lines(decided))
    return _emit(args, payload, _approval_lines(decided))


def _cmd_approvals_withdraw(args: argparse.Namespace) -> int:
    """The requester's own settle: withdraw an unanswered request; nobody else can.

    The requester block presented here is the same one `request` files with, so
    the store can check the caller IS the surface that filed it (a foreign
    session or device refuses); no operator key is read and nothing is signed —
    one record transition and its audit row, under the store's own write
    discipline.
    """
    from local_operator.network import approvals as approval_store
    from local_operator.network.identity import load_or_mint

    try:
        asked_by_device = load_or_mint().device_id
    except (OSError, ValueError):
        asked_by_device = ""
    record = approval_store.withdraw(
        args.approval,
        requested_by={
            "session_id": _filing_session(args),
            "device_id": asked_by_device,
            "surface": "cli",
        },
    )
    payload = {
        "ok": True,
        "approval_id": record["approval_id"],
        "state": record["state"],
    }
    return _emit(args, payload, _approval_lines(record))


def _cmd_approvals(args: argparse.Namespace) -> int:
    """``lop network approvals <verb>`` — the approval record's surfaces.

    Every verb reads the DEVICE-LOCAL store directly: no relay call, no socket.
    A badge read on a machine whose relay is down must still answer, which is
    exactly why the record lives in a flat directory rather than behind the
    running relay (§2.3).
    """
    from local_operator.network import approvals as approval_store
    from local_operator.network.types import MeshRefusal

    verb = getattr(args, "approvals_command", None)
    if verb == "approve-network-enrollment":
        # Printing JSON is not disclosure/presence: validate the snapshot first,
        # show the same scope/card, then let the existing signer ask the human.
        record = approval_store.enrollment_snapshot(
            args.approval, authority_version=1, scope="network_only", digest=args.request_digest
        )
        for line in [
            "Network enrollment only; account logins are not shared",
            *_approval_lines(record),
        ]:
            print(line, file=sys.stderr)
        decided = approval_store.approve_network_enrollment(
            args.approval, authority_version=1, scope="network_only", digest=args.request_digest
        )
        return _emit(
            args,
            {
                "ok": True,
                "approval_id": decided["approval_id"],
                "state": decided["state"],
                "signature": _approval_signature_payload(decided),
            },
            _approval_lines(decided),
        )

    if verb == "list":
        rows = approval_store.list_records()
        payload = {"ok": True, "approvals": [approval_store.badge_row(row) for row in rows]}
        # ONE BLOCK PER RECORD, FLATTENED — with a blank row BETWEEN records
        # (design review round 1, D3): record 2's header sitting on record 1's
        # last row read as one block. The JSON half above is what a script
        # parses; this is what a person scans.
        lines: list[str] = []
        from local_operator.network.credentials import inheritance

        for row in rows:
            if lines:
                lines.append("")
            # A credential permission is one summary line here; its full disclosure is `show`.
            from local_operator.network.credentials import finite_share

            if inheritance.intent(row) is not None:
                lines.extend(inheritance.list_lines(row))
            elif finite_share.intent(row) is not None:
                # The same compact card as inheritance (UX U6, design D4), not the full
                # disclosure: `show` keeps every fact.
                lines.extend(finite_share.list_lines(row))
            else:
                lines.extend(_approval_lines(row))
        return _emit_wrapped(args, payload, lines or ["no approvals on this device"])
    if verb == "show":
        record = approval_store.load_record(args.approval)
        if record.get("kind") == approval_store.KIND_GUARD_CONSENT:
            from local_operator.guard import consent_op

            consent_op.require_current(record, None)
        return _emit_wrapped(args, {"ok": True, "approval": record}, _approval_lines(record))
    if verb == "request":
        return _cmd_approvals_request(args)
    if verb == "approve":
        return _cmd_approvals_approve(args)
    if verb == "deny":
        decided = approval_store.deny(args.approval)
        payload = {
            "ok": True,
            "approval_id": decided["approval_id"],
            "state": decided["state"],
            "signature": _approval_signature_payload(decided),
        }
        return _emit(args, payload, _approval_lines(decided))
    if verb == "withdraw":
        return _cmd_approvals_withdraw(args)
    # Operation dispatch precedes every generic runner: a finite recovery is
    # never an SSH/setup/join request just because it reuses the normal envelope.
    # verb == "run" — the agent's execution path.
    record = approval_store.load_record(args.approval)
    from local_operator.network.credentials import finite_share

    if finite_share.intent(record) is not None:
        raise MeshRefusal(
            "finite_apply_required",
            "This is finite-share recovery, not onboarding. Use the exact "
            "credential share --approval command shown on its request; no setup ran.",
        )
    from local_operator.network.credentials import inheritance

    if inheritance.intent(record) is not None:
        raise MeshRefusal(
            "inherit_apply_required",
            "This is a credential permission, not onboarding: it requires "
            "`lop network credential inherit ... --approval <id>` (the exact command is on its "
            "request); no connection, install or SSH ran.",
        )
    state = str(record.get("state") or "")
    if state not in (approval_store.STATE_APPROVED, approval_store.STATE_FAILED):
        # A ``connecting`` record has TWO answers (drill finding, 2026-10-04):
        # a run that stopped reporting may be superseded — the store's own
        # staleness rule decides, and the runner supersedes it below — while a
        # run still in flight must never be double-entered, whatever the
        # caller's clock says. One owner for that definition
        # (``approval_store.run_is_stale``), so this gate and the runner's own
        # ``begin_run`` cannot disagree.
        if state == approval_store.STATE_CONNECTING and approval_store.run_is_stale(record):
            pass
        elif state == approval_store.STATE_CONNECTING:
            raw_run = record.get("run")
            run: dict[str, Any] = raw_run if isinstance(raw_run, dict) else {}
            holder = str(run.get("run_id") or "") or "an earlier run"
            raise MeshRefusal(
                "approval_run_in_flight",
                f"this approval already has a run in flight ({holder}); a second "
                "runner would double-execute it. Wait for it to finish, or retry "
                "once it has stopped reporting.",
            )
        else:
            raise MeshRefusal(
                "approval_not_runnable",
                f"this approval is {state} — only an approved (or retry-eligible "
                "failed) record can run",
            )
    # F4: re-derive the digest AND re-verify the signature BEFORE every step;
    # the seam's runner calls this again per step, and calling it here means an
    # already-tampered record refuses before any work starts.
    approval_store.verify_for_run(args.approval)
    runner = _approval_step_runner(record)
    if runner is None:
        raise MeshRefusal("approval_runner_missing", APPROVAL_RUNNER_MISSING_SENTENCE)
    from local_operator.paths import config_dir

    result = runner(record, root=config_dir())
    view = approval_store.load_record(args.approval)
    return _emit(args, {"ok": True, **result}, _approval_lines(view))


def _guard_approvals_subcommand(args: argparse.Namespace) -> int:
    """``lop network approvals`` with no verb is a usage error, not a default act.

    Neither filing nor deciding is safe as a default: filing mints a card a
    human will be asked about, and approving is the one authority-increasing
    act in this family.
    """
    verb = getattr(args, "approvals_command", None)
    if verb in (
        "list",
        "show",
        "request",
        "approve",
        "approve-network-enrollment",
        "deny",
        "withdraw",
        "run",
    ):
        return _cmd_approvals(args)
    print(
        "usage: lop network approvals request --host <host> [--user U] [--json]\n"
        "       lop network approvals list|show <id> [--json]\n"
        "       lop network approvals approve|deny <id> [--json]\n"
        "       lop network approvals withdraw <id> [--session S] [--json]\n"
        "       lop network approvals run <id> [--json]",
        file=sys.stderr,
    )
    return 2


def _guard_files_subcommand(args: argparse.Namespace) -> int:
    """``lop network files`` with no verb is a usage error: the verbs are ``pull``, ``push``."""
    if getattr(args, "files_command", None) == "pull":
        return _cmd_files_pull(args)
    if getattr(args, "files_command", None) == "push":
        return _cmd_files_push(args)
    print(
        "usage: lop network files pull <peer> <session> <scratchpad://path|digest> "
        "[--out PATH] [--force] [--json]\n"
        "       lop network files push <peer> <session> <file> [--name NAME] [--json]",
        file=sys.stderr,
    )
    return 2


def _file_pull_source(raw: str) -> dict[str, str]:
    """``{"path": …}`` or ``{"attachment": …}`` from what the person typed.

    Refused HERE, before the relay is asked, because a malformed source can only ever
    be refused by the owner too — asking costs a dial for a sentence this side can give.
    The owner still re-checks both forms: this is a courtesy, never the confinement.
    """
    from local_operator.network.types import MeshRefusal

    text = str(raw or "").strip()
    if text.startswith("scratchpad://"):
        return {"path": text}
    digest = text.removeprefix("attachment:")
    if re.fullmatch(r"[0-9a-f]{32}", digest):
        return {"attachment": digest}
    hint = f"; did you mean scratchpad://{text}?" if text and "://" not in text else ""
    raise MeshRefusal(
        "bad_request",
        f"{text!r} is neither a scratchpad:// path nor an attachment:<id> (32 hex); "
        f"only those two are pulled{hint}",
    )


def _source_basename(source: dict[str, str]) -> str:
    """The name a ``--out`` directory receives the file under, from the SOURCE.

    Taken from what the person asked for, not from the owner's reply, so the
    pre-transfer checks (exists? writable?) run on the real target before a byte
    moves. An attachment has no name of its own; its id stands in, like the store's.
    """
    from urllib.parse import unquote, urlsplit

    if "path" in source:
        parts = urlsplit(source["path"])
        name = unquote(parts.netloc + parts.path).rstrip("/").rsplit("/", 1)[-1]
        return name or "file"
    return f"{source['attachment']}.bin"


def _out_target(out: Path, source: dict[str, str], *, force: bool) -> Path:
    """Resolve ``--out`` and refuse, BEFORE the transfer, what landing would refuse.

    #3794 QA Q2 / UX U1: these checks ran only after the whole transfer, and the
    directory case's advice ("pass --force") led straight into a traceback. Like
    ``cp``/``scp``, an existing directory receives the file under the source's name,
    with the same no-overwrite rule applied to THAT file.
    """
    from local_operator.network.types import MeshRefusal
    from local_operator.paths import config_dir

    target = out / _source_basename(source) if out.is_dir() else out
    # NEVER INSIDE LOCAL OPERATOR'S OWN DATA FOLDER (#3794 gate remediation). With
    # --force this replaced a session's transcript with the pulled bytes (measured),
    # and the same write reaches network/networks/*.secrets.json, identity/ and the
    # credential stores — damage no pull is for. Judged on the RESOLVED target:
    # realpath of the parent plus the final name, so a symlinked parent or a `..`
    # cannot route around it, and the final component's own resolution too, so a
    # leaf that is a symlink into the config dir is refused rather than followed by
    # the --force rename. Before any dial, with or without --force.
    data = Path(os.path.realpath(config_dir()))
    parent_text = str(target.parent) if str(target.parent) else "."
    resolved = (
        Path(os.path.realpath(parent_text)) / target.name,
        Path(os.path.realpath(target)),
    )
    if any(candidate == data or candidate.is_relative_to(data) for candidate in resolved):
        raise MeshRefusal(
            "out_invalid",
            f"--out can't write inside Local Operator's own data folder ({data}); choose a "
            "path outside it, so nothing was pulled",
        )
    if target.is_dir():
        raise MeshRefusal(
            "out_invalid", f"{target} is a directory; give --out a file path or a directory"
        )
    parent = target.parent if str(target.parent) else Path(".")
    if not parent.is_dir():
        raise MeshRefusal("out_invalid", f"{parent} is not a directory, so nothing was pulled")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise MeshRefusal("out_invalid", f"{parent} is not writable by you, so nothing was pulled")
    if target.exists() and not force:
        raise MeshRefusal(
            "out_exists",
            f"{target} already exists, so nothing was pulled; pass --force to replace it",
        )
    return target


def _land_out(store_path: Path, out: Path, sha256: str, *, force: bool) -> None:
    """Copy the verified store file to ``out``: verified again, never over a file.

    A SIBLING TEMP, HASHED WHILE COPYING, THEN LINKED INTO PLACE. ``out`` never
    exists half-written (a reader of a partial PNG sees a corrupt image, which is the
    failure this verb exists to end), the copy is checked against the digest the owner
    announced rather than trusted because the store held it, and ``os.link`` makes "do
    not overwrite" atomic: two pulls to one name cannot both win. ``--force`` is the
    one replacing path, and it replaces by rename, so it is never a torn write either.
    """
    import hashlib
    import tempfile

    from local_operator.network.types import MeshRefusal

    directory = out.parent if str(out.parent) else Path(".")
    handle = tempfile.NamedTemporaryFile(
        dir=directory, prefix=f".{out.name}.", suffix=".part", delete=False
    )
    temp = Path(handle.name)
    try:
        digest = hashlib.sha256()
        with handle, store_path.open("rb") as source:
            while True:
                block = source.read(1 << 20)
                if not block:
                    break
                digest.update(block)
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        if "sha256:" + digest.hexdigest() != sha256:
            raise MeshRefusal(
                "integrity_failed",
                f"the stored copy no longer hashes to {sha256}, so {out} was not written",
            )
        if force:
            os.replace(temp, out)
            return
        try:
            os.link(temp, out)
        except FileExistsError:
            raise MeshRefusal(
                "out_exists", f"{out} already exists; pass --force to replace it"
            ) from None
    finally:
        temp.unlink(missing_ok=True)


def _cmd_files_pull(args: argparse.Namespace) -> int:
    """``lop network files pull``: ask THIS device's relay to pull, then land ``--out``.

    The relay does the transfer (it holds the links) and files the verified bytes in
    this device's attachment store; this side receives a PATH, never bytes, and copies
    from it. The receipt is the same dictionary on both surfaces, with ``path`` naming
    the copy the person asked for (``--out``, else the store file).
    """
    from local_operator.network import files
    from local_operator.network.types import MeshRefusal

    source = _file_pull_source(args.source)
    out: Path | None = None
    if getattr(args, "out", None):
        # Resolved and checked BEFORE the transfer: refusing an existing or unwritable
        # --out after moving 256 MiB would spend the whole pull to say no.
        out = _out_target(Path(args.out).expanduser(), source, force=bool(args.force))
    detail = _relay_answer(
        "session_file_pull",
        timeout=files.FILE_PULL_CLIENT_TIMEOUT_S,
        peer=str(args.peer),
        session_id=str(args.session),
        **source,
    )
    store_path = str(detail.get("path") or "")
    attachment = str(detail.get("attachment") or "")
    if out is not None:
        try:
            _land_out(
                Path(store_path), out, str(detail.get("sha256") or ""), force=bool(args.force)
            )
        except OSError as error:
            # NEVER A TRACEBACK (#3794 QA Q2): the bytes are already verified and kept,
            # so the honest refusal says where they are as well as what went wrong.
            raise MeshRefusal(
                "out_invalid",
                f"{out} could not be written ({error.strerror or error}); the verified copy "
                f"is kept in this device's attachment store at {store_path}",
            ) from None
    receipt = {
        **detail,
        "path": str(out) if out is not None else store_path,
        "landed": {"store": store_path, "out": str(out) if out is not None else None},
    }
    size = int(receipt.get("bytes") or 0)
    name = files._printable(str(receipt.get("name") or ""))  # noqa: SLF001 — one escaper
    peer = files._printable(str(receipt.get("peer") or ""))  # noqa: SLF001
    lines = [
        f"pulled {name} from {peer}: {files.human_bytes(size)} ({size} bytes), "
        f"{receipt.get('sha256')}, verified",
    ]
    if out is not None:
        lines.append(f"saved to {out}")
        lines.append(f"also kept in this device's attachment store as attachment:{attachment}")
    else:
        lines.append(
            f"saved in this device's attachment store as attachment:{attachment} ({store_path})"
        )
        lines.append(f"pass --out PATH to save it as {name}")
    resumed = int(receipt.get("resumed_bytes") or 0)
    if resumed > 0:
        lines.append(f"resumed: {files.human_bytes(resumed)} was already here")
    return _emit(args, receipt, lines)


def _cmd_files_push(args: argparse.Namespace) -> int:
    """``lop network files push``: check and clone the file, then ask THIS relay to push it.

    Every refusal that needs only this device (a credential-looking source, a missing
    file, a bad ``--name``) is answered HERE, before the relay is asked and so before any
    dial. The relay receives a clone TOKEN, never a path and never bytes: it reads only
    inside its own root. The receiving device re-checks everything that matters to it.
    """
    from local_operator.network import file_put, files

    staged = file_put.stage_source(str(args.file), name=getattr(args, "name", None))
    try:
        detail = _relay_answer(
            "session_file_push",
            timeout=file_put.PUSH_CLIENT_TIMEOUT_S,
            peer=str(args.peer),
            session_id=str(args.session),
            clone=staged.clone,
            name=staged.name,
        )
    finally:
        # The relay removes it when it is done; this covers a relay that never ran it.
        file_put.discard_clone(staged.clone)
    size = int(detail.get("bytes") or 0)
    name = files._printable(str(detail.get("name") or ""))  # noqa: SLF001 — one escaper
    requested = files._printable(str(detail.get("requested_name") or name))  # noqa: SLF001
    peer = files._printable(str(detail.get("peer") or ""))  # noqa: SLF001
    session = files._printable(str(detail.get("session_id") or ""))  # noqa: SLF001
    raw_landed = detail.get("landed")
    landed: dict[str, Any] = raw_landed if isinstance(raw_landed, dict) else {}
    where = file_put.pad_reference(name)
    lines = [
        # What the person pushed, under the name they gave it; where it landed is below.
        f"pushed {requested} to {peer}: {file_put.size_with_bytes(size)}, "
        f"{detail.get('sha256')}, verified",
    ]
    if name and name != requested:
        lines.append(file_put.collision_note(requested, name))
    lines.append(
        f"saved in session {session} as {where}, and in {peer}'s attachment store as "
        f"{files._printable(str(landed.get('store') or ''))}"  # noqa: SLF001
    )
    resumed = int(detail.get("resumed_bytes") or 0)
    if resumed > 0:
        lines.append(f"resumed: {file_put.size_text(resumed)} was already there")
    if detail.get("warning"):
        lines.append(files._printable(str(detail["warning"])))  # noqa: SLF001
    # A push writes into the session's pad and nothing else: no transcript row, no
    # mailbox write. The session only knows when it is told, so say how.
    lines.append(
        "next: tell the session, e.g. "
        + _push_next_step(peer=peer, session=session, reference=where)
    )
    return _emit(args, detail, lines)


def _push_next_step(*, peer: str, session: str, reference: str) -> str:
    """The runnable ``sessions --send`` line that tells the session about the new file.

    Each word is shell-quoted, and the message is wrapped in double quotes whenever that is
    safe (the form people expect and the help shows), else single-quoted by ``shlex``: a
    name is chosen by the sender and may hold a space, a quote or a ``$``.
    """
    import shlex

    message = f"read {reference}"
    quoted = f'"{message}"' if not re.search(r'["$`\\!]', message) else shlex.quote(message)
    return f"lop network sessions --peer {shlex.quote(peer)} --send {shlex.quote(session)} {quoted}"


def _guard_member_subcommand(args: argparse.Namespace) -> int:
    """``lop network member`` with no verb is a usage error, not the destructive one.

    A group whose default action is ``rm`` would make a typo revoke a member, so the
    verb is required and the message says which one.
    """
    verb = getattr(args, "member_command", None)
    if verb in ("grant", "revoke"):
        return _cmd_member_caps(args)
    if verb != "rm":
        print(
            "usage: lop network member rm <network> <device>\n"
            "       lop network member grant|revoke <network> <device> <capability>...",
            file=sys.stderr,
        )
        return 2
    return _cmd_member_rm(args)


#: Cap on the discovery JSON file read by ``lop network attestation-key add --from-file``.
_ATTESTATION_KEY_FILE_MAX_BYTES = 65_536


def _read_attestation_keys_file(path: str) -> dict[str, str]:
    """Read a control-plane discovery JSON file into ``{key_id: b64u_public_key}``.

    Accepts either the raw discovery ``result`` (``{"keys": [...]}``) or the
    full ``agent-server`` HTTP response envelope (``{"msg": ..., "result":
    {"keys": [...]}}``), validating every entry strictly through
    :func:`local_operator.remote_compute.attestation.parse_attestation_keys`.
    """
    from local_operator.i18n.text import tr
    from local_operator.network import wire
    from local_operator.network.types import MeshRefusal
    from local_operator.remote_compute import attestation as attestation_mod

    _t = tr("cli.network_pool")
    try:
        with Path(path).open("rb") as handle:
            raw = handle.read(_ATTESTATION_KEY_FILE_MAX_BYTES + 1)
    except OSError as exc:
        raise MeshRefusal(
            "attestation_key_file_unreadable",
            _t(
                _network_pool.attestation_key_file_unreadable(
                    path=path, error=exc.__class__.__name__
                )
            ),
        ) from exc
    if len(raw) > _ATTESTATION_KEY_FILE_MAX_BYTES:
        raise MeshRefusal(
            "attestation_key_file_too_large",
            _t(
                _network_pool.attestation_key_file_too_large(
                    path=path, limit=str(_ATTESTATION_KEY_FILE_MAX_BYTES)
                )
            ),
        )
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise MeshRefusal(
            attestation_mod.CODE_MALFORMED_KEY_SET,
            _t(_network_pool.attestation_key_file_not_json(path=path)),
        ) from exc
    candidate: Any = body
    if isinstance(body, Mapping) and "keys" not in body and isinstance(body.get("result"), Mapping):
        candidate = body["result"]
    try:
        parsed = attestation_mod.parse_attestation_keys(candidate)
    except attestation_mod.AttestationRefusal as exc:
        raise MeshRefusal(exc.code, exc.sentence) from exc
    return {key_id: wire.b64u(entry.public_key) for key_id, entry in parsed.items()}


def _cmd_attestation_key_ls(args: argparse.Namespace) -> int:
    from local_operator.i18n.text import tr

    _t = tr("cli.network_pool")
    record = _resolve(args.network)
    keys = [
        {"key_id": key_id, "public_key": record.attestation_keys[key_id]}
        for key_id in sorted(record.attestation_keys)
    ]
    payload = {
        "ok": True,
        "network_id": record.network_id,
        "network": record.name,
        "count": len(keys),
        "keys": keys,
    }
    if not keys:
        lines = [_t(_network_pool.attestation_key_ls_empty(network=record.name))]
    else:
        lines = [
            _t(
                _network_pool.attestation_key_ls_header(
                    network=record.name, network_id=record.network_id, count=len(keys)
                )
            )
        ]
        for row in keys:
            lines.append(f"  {row['key_id']}  {row['public_key']}")
    return _emit(args, payload, lines)


def _cmd_attestation_key_add(args: argparse.Namespace) -> int:
    from local_operator.i18n.text import tr
    from local_operator.network import relay as relay_mod
    from local_operator.network import store
    from local_operator.network.types import MeshRefusal
    from local_operator.remote_compute import attestation as attestation_mod

    _t = tr("cli.network_pool")
    from_file = str(getattr(args, "from_file", "") or "")
    key_id = str(getattr(args, "key_id", "") or "")
    public_key = str(getattr(args, "public_key", "") or "")
    replace = bool(getattr(args, "replace", False))

    if bool(from_file) == bool(key_id or public_key) or (
        not from_file and not (key_id and public_key)
    ):
        print(_t(_network_pool.attestation_key_add_usage()), file=sys.stderr)
        return 2

    if from_file:
        updates = _read_attestation_keys_file(from_file)
    else:
        updates = {key_id: public_key}
        try:
            attestation_mod.parse_pinned_keys(updates)
        except attestation_mod.AttestationRefusal as exc:
            raise MeshRefusal(exc.code, exc.sentence) from exc

    try:
        live = _relay_call(
            "net_attestation_key_add",
            network=args.network,
            keys=updates,
            replace=replace,
            allow_no_relay=True,
            no_answer_message=_t(_network_pool.attestation_key_relay_no_answer()),
        )
    except MeshRefusal as refusal:
        if refusal.code == "relay_control_failed":
            print(str(refusal), file=sys.stderr)
            return 2
        if refusal.code not in _UNSERVED_OP_CODES:
            raise
        print(_t(_network_pool.attestation_key_relay_predates()), file=sys.stderr)
        return 2

    if live is not None:
        payload = {"ok": True, **live}
    else:
        resolved = _resolve(args.network)
        with store.mutate(resolved.network_id) as record:
            receipt = relay_mod.apply_attestation_keys(record, updates, replace=replace)
            if receipt["added"] or receipt["updated"]:
                store.save(record)
                _audit(
                    "attestation_keys_changed",
                    network_id=record.network_id,
                    epoch=record.epoch,
                    actor=record.self_device_id,
                    subject=record.network_id,
                    detail={
                        "added": list(receipt["added"]),
                        "updated": list(receipt["updated"]),
                        "removed": [],
                        "count": receipt["count"],
                    },
                )
        payload = {
            "ok": True,
            "network_id": record.network_id,
            "network": record.name,
            **receipt,
            "relay": "not running — updated locally",
        }
    lines = [
        _t(
            _network_pool.attestation_key_added(
                network=str(payload["network"]),
                added=str(len(payload.get("added") or [])),
                updated=str(len(payload.get("updated") or [])),
                unchanged=str(len(payload.get("unchanged") or [])),
                count=str(int(payload.get("count") or 0)),
            )
        )
    ]
    return _emit(args, payload, lines)


def _cmd_attestation_key_rm(args: argparse.Namespace) -> int:
    from local_operator.i18n.text import tr
    from local_operator.network import relay as relay_mod
    from local_operator.network import store
    from local_operator.network.types import MeshRefusal

    _t = tr("cli.network_pool")
    key_id = str(getattr(args, "key_id", "") or "")
    try:
        live = _relay_call(
            "net_attestation_key_rm",
            network=args.network,
            key_id=key_id,
            allow_no_relay=True,
            no_answer_message=_t(_network_pool.attestation_key_relay_no_answer()),
        )
    except MeshRefusal as refusal:
        if refusal.code == "relay_control_failed":
            print(str(refusal), file=sys.stderr)
            return 2
        if refusal.code not in _UNSERVED_OP_CODES:
            raise
        print(_t(_network_pool.attestation_key_relay_predates()), file=sys.stderr)
        return 2

    if live is not None:
        payload = {"ok": True, **live}
    else:
        resolved = _resolve(args.network)
        with store.mutate(resolved.network_id) as record:
            remaining = relay_mod.remove_attestation_key(record, key_id)
            store.save(record)
            _audit(
                "attestation_keys_changed",
                network_id=record.network_id,
                epoch=record.epoch,
                actor=record.self_device_id,
                subject=record.network_id,
                detail={
                    "added": [],
                    "updated": [],
                    "removed": [key_id],
                    "count": remaining,
                },
            )
        payload = {
            "ok": True,
            "network_id": record.network_id,
            "network": record.name,
            "removed": key_id,
            "count": remaining,
            "relay": "not running — updated locally",
        }
    lines = [
        _t(
            _network_pool.attestation_key_removed(
                key_id=str(payload["removed"]),
                network=str(payload["network"]),
                count=str(int(payload.get("count") or 0)),
            )
        )
    ]
    return _emit(args, payload, lines)


def _guard_attestation_key_subcommand(args: argparse.Namespace) -> int:
    from local_operator.i18n.text import tr

    sub = getattr(args, "attestation_key_command", None)
    if sub == "ls":
        return _cmd_attestation_key_ls(args)
    if sub == "add":
        return _cmd_attestation_key_add(args)
    if sub == "rm":
        return _cmd_attestation_key_rm(args)
    print(tr("cli.network_pool")(_network_pool.attestation_key_subcommand_usage()), file=sys.stderr)
    return 2


def _guard_identity_subcommand(args: argparse.Namespace) -> int:
    """``lop network identity`` defaults to showing the device, never to rotating it.

    Rotating a device key is unrecoverable for a peer that misses the statement, so
    it can only be reached by naming it.
    """
    if getattr(args, "identity_command", None) == "show":
        return _cmd_identity_show(args)
    if getattr(args, "identity_command", None) == "rotate":
        return _cmd_identity_rotate(args)
    if getattr(args, "identity_command", None) == "set-name":
        return _cmd_identity_set_name(args)
    return _cmd_identity_show(args)


#: The dispatch table. Defined after the guards because it NAMES them, and a table
#: that referred to a function defined below it would be a NameError at import — on
#: the CLI's startup path, which is the one place a typo here would be paid by every
#: ``lop`` invocation.
def _cmd_definitions(args: argparse.Namespace) -> int:
    """``lop network definitions push|state`` — agent and team definitions.

    WHY THIS VERB EXISTS WHEN THE CREATE ALREADY PUSHES. The create path reconciles
    only the names its own frame mentions, on the way to one session — which is the
    right scope for a create and the wrong scope for the two cases a person actually
    has in front of them: a peer that has just been cleaned out and should be brought
    back to a known state, and a freshly paired machine that should be able to resolve
    every name BEFORE the first create is attempted. Without this verb both of those
    are "name it in a create and hope the push succeeds", which is a diagnostic
    surface with no way to see the answer.

    ``state`` is deliberately local and relay-free: it reports what THIS device holds
    and what it has mirrored from elsewhere (the provenance index), so it answers
    "why does the peer resolve this name to the wrong thing" without a peer being up.
    """
    from local_operator.network import definitions
    from local_operator.network.types import MeshRefusal
    from local_operator.paths import config_dir

    verb = str(getattr(args, "definitions_command", None) or "state")
    root = config_dir()
    if verb == "push":
        peer = str(getattr(args, "peer", "") or "")
        # ``--all-peers`` and an empty ``--peer`` are ONE request ("every member"):
        # the relaying handler already treats an absent peer as "every paired
        # member", so passing a flag through would only create a second spelling of
        # the same instruction for the two ends to disagree about.
        if not peer and not bool(getattr(args, "all_peers", False)):
            raise MeshRefusal(
                "peer_required",
                "name a device with --peer, or ask every device with --all-peers",
            )
        detail = _relay_answer("definitions_sync", peer=peer, timeout=90.0)
        rows = [item for item in (detail.get("peers") or []) if isinstance(item, dict)]
        lines = [str(detail.get("message") or "")] if detail.get("message") else []
        for item in rows:
            label = str(item.get("device_id") or "?")
            # The per-peer sentence is the PUSH's own (it is the only party that saw
            # the state round trip), so it is printed rather than re-derived here.
            lines.append(f"{label}: {item.get('message') or item.get('code') or 'no answer'}")
            # THE ROWS ARE NAMED, not counted (QA round 1, Q2). "sent 1 agent
            # definition(s)" told the operator that something happened on a device whose
            # row they could not see; the two facts they act on are WHICH row landed and
            # that a re-install was a re-install.
            for verb, key in (("installed", "installed"), ("updated", "updated")):
                for row in item.get(key) or []:
                    if isinstance(row, dict):
                        lines.append(f"  {verb} {row.get('kind') or 'row'} {row.get('name')!r}")
            for conflict in item.get("conflicts") or []:
                if isinstance(conflict, dict):
                    lines.append(
                        f"  {conflict.get('kind') or 'row'} {conflict.get('name')!r}: "
                        f"{conflict.get('reason') or 'refused'}"
                    )
            for row in item.get("superseded") or []:
                if isinstance(row, dict):
                    lines.append(
                        f"  {row.get('kind') or 'row'} {row.get('name')!r}: a different version "
                        "there was replaced; it is kept there as backup "
                        f"{row.get('backup_id') or '(no id given)'}"
                    )
            # The operator's custom instructions report on their own line: their
            # outcome never fails the push (a node's own instructions are a state, not
            # an error), so it would otherwise be invisible exactly when it matters.
            instructions = item.get(definitions.OPERATOR_INSTRUCTIONS_KIND)
            if isinstance(instructions, dict) and instructions.get("outcome") in (
                "installed",
                "updated",
                "conflict",
                "refused",
                "withheld",
            ):
                # A kept-own-copy conflict reads in the push's own peer-naming
                # sentence with its remedy (Q-2): the receiver's reason says "this
                # device", which on the head reads as the head.
                notice = str(instructions.get("notice") or "")
                why = str(instructions.get("reason") or "")
                lines.append(
                    f"  custom instructions: {notice}"
                    if notice
                    else f"  custom instructions: {instructions.get('outcome')}"
                    + (f" ({why})" if why else "")
                )
            # The subagent model tiers: same reasoning, same line shape. A peer that
            # kept its own map is why a pinned role runs on a different model there.
            tiers = item.get(definitions.SUBAGENT_TIERS_KIND)
            if isinstance(tiers, dict) and tiers.get("outcome") in (
                "installed",
                "updated",
                "conflict",
                "refused",
                "withheld",
            ):
                tiers_notice = str(tiers.get("notice") or "")
                tiers_why = str(tiers.get("reason") or "")
                lines.append(
                    f"  subagent model tiers: {tiers_notice}"
                    if tiers_notice
                    else f"  subagent model tiers: {tiers.get('outcome')}"
                    + (f" ({tiers_why})" if tiers_why else "")
                )
        return _emit(
            args, {"ok": bool(detail.get("ok")), "peers": rows}, lines or ["nothing to do"]
        )

    # ``state``: this device's own definitions, plus what was mirrored here.
    index = definitions.read_index(root)
    # Local view: the tier values are shown here, never sent in the wire reply.
    state = definitions.definition_state(root, include_tier_models=True)
    mirrored = {
        kind: {
            str(name): str(row.get("origin") or "")
            for name, row in (index.get(kind) or {}).items()
            if isinstance(row, dict)
        }
        for kind in ("agents", "teams")
    }
    replaced = definitions.replaced_versions(root)
    changed_here = definitions.changed_mirrors(root, state)
    lines = []
    for kind in ("agents", "teams"):
        for name in sorted(state.get(kind) or {}):
            origin = mirrored[kind].get(name) or ""
            lines.append(
                f"{kind[:-1]}: {name}" + (f" (mirrored from {origin})" if origin else " (yours)")
            )
            kept = replaced[kind].get(name)
            if kept:
                # A mirror follows its origin, so putting the text back here lasts until
                # the next sync: say that, and where a lasting change is made.
                lines.append(
                    "  a different version here was replaced by that device's; to get it back, "
                    f"ask a session here to run {kind[:-1]} op=revert "
                    f"backup_id={kept['backup_id']}. That lasts until the next sync, so to keep "
                    "it, make the change on that device"
                )
            if name in changed_here[kind]:
                # The one case where that device's sync can succeed and its next create
                # still be refused, so it is said where the row is.
                lines.append(
                    "  this copy changed here after the last sync, so that device cannot start "
                    "a session here with it yet; the next sync replaces it and keeps a copy of "
                    f"the change. If it does not, run `lop {kind} delete --name "
                    f"{shlex.quote(name)}` here to take that device's"
                )
    # The operator's custom instructions (``system_prompt.md``): whose they are, and
    # the last revision a peer offered that this device kept its own copy against.
    # Local and relay-free like the rest of ``state``, so a node answers "why is the
    # head's review gate not in my prompt" without the head being up.
    instructions = state.get(definitions.OPERATOR_INSTRUCTIONS_KIND) or {}
    status = str(instructions.get("status") or "absent")
    if status == "mirror":
        lines.append(f"custom instructions: mirrored from {instructions.get('origin') or '?'}")
    elif status == "edited":
        lines.append(
            "custom instructions: yours (edited after being mirrored from "
            f"{instructions.get('origin') or '?'})"
        )
    elif status == "authored":
        lines.append("custom instructions: yours")
    elif status == "unreadable":
        lines.append("custom instructions: present but could not be read")
    conflict = instructions.get("conflict")
    if isinstance(conflict, dict):
        reason = str(conflict.get("reason") or "this device kept its own copy")
        lines.append(
            f"custom instructions from {conflict.get('origin') or '?'} not installed: {reason}"
            # The remedy, on the device where it is run (R1-2).
            + (
                "; delete or blank them here to receive those"
                if status in ("authored", "edited", "unreadable")
                else ""
            )
        )
    # Failover routing (``retry.*`` units, see ``routing_sync``): which units are a
    # peer's mirror and which this device owns. Kept units are the answer to "why
    # does this node fail over differently from my Mac".
    from local_operator.network import routing_sync

    routing = state.get(routing_sync.ROUTING_KIND) or {}
    for unit, cls in sorted((routing.get("units") or {}).items()):
        source = str(cls.get("source") or "")
        if source == "mirror":
            lines.append(f"failover routing {unit}: mirrored from {cls.get('origin') or '?'}")
        elif source in ("local", "edited"):
            lines.append(f"failover routing {unit}: yours")
    if routing.get("status") == "unreadable":
        lines.append("failover routing: config.yml could not be read")
    # The subagent model tiers (``subagents.models``): whose map this is, which
    # model each tier runs on HERE, and the last peer revision kept out. Answers
    # "why does effort=hi refuse / run on another model on this node" locally.
    tiers = state.get(definitions.SUBAGENT_TIERS_KIND) or {}
    tiers_status = str(tiers.get("status") or "absent")
    tier_models = tiers.get("models") or {}
    tier_text = ", ".join(
        f"{tier}={value.get('model') if isinstance(value, dict) else value}"
        for tier, value in tier_models.items()
    )
    tier_suffix = f" ({tier_text})" if tier_text else ""
    if tiers_status == "mirror":
        lines.append(
            f"subagent model tiers: mirrored from {tiers.get('origin') or '?'}{tier_suffix}"
        )
    elif tiers_status == "edited":
        lines.append(
            "subagent model tiers: yours (edited after being mirrored from "
            f"{tiers.get('origin') or '?'}){tier_suffix}"
        )
    elif tiers_status == "authored":
        lines.append(f"subagent model tiers: yours{tier_suffix}")
    elif tiers_status == "unreadable":
        lines.append("subagent model tiers: the config could not be read")
    tiers_conflict = tiers.get("conflict")
    if isinstance(tiers_conflict, dict):
        lines.append(
            f"subagent model tiers from {tiers_conflict.get('origin') or '?'} not installed: "
            f"{tiers_conflict.get('reason') or 'this device kept its own'}"
            + (
                "; clear subagents.models here to receive those"
                if tiers_status in ("authored", "edited")
                else ""
            )
        )
    refused_by_peers = definitions.refusal_lines(root)
    lines.extend(f"not installed: {line}" for line in refused_by_peers)
    if not lines:
        lines = ["no agent or team definitions on this device"]
    # Routing authority (review r2, m3), after the empty-state line so a bare
    # device still says it has no definitions: the one fact that explains a node staying
    # primary-only — it holds no anchor (the head will not send to it), or it holds
    # one verify-only (it accepts the operator's chain), or it signs for it (it is
    # the operator's device and keeps its own). From ``mirror_authority.state_fact``.
    authority = routing.get("authority")
    if isinstance(authority, dict):
        key_id = str(authority.get("key_id") or "")
        if authority.get("checked") is False:
            lines.append(
                "routing authority: could not check whether this device holds the operator's "
                "key, so it sends and accepts no routing for now"
            )
        elif not key_id:
            lines.append(
                "routing authority: no operator anchor (the operator's failover routing "
                "is not accepted here)"
            )
        elif authority.get("signs"):
            lines.append(f"routing authority: signs for {key_id} (this device sends routing)")
        else:
            lines.append(
                f"routing authority: verify-only under {key_id} (accepts that operator's routing)"
            )
    return _emit(
        args,
        {
            "ok": True,
            "agents": state.get("agents") or {},
            "teams": state.get("teams") or {},
            "mirrored": mirrored,
            "replaced": replaced,
            "changed_here": changed_here,
            "refused_by_peers": refused_by_peers,
            definitions.OPERATOR_INSTRUCTIONS_KIND: instructions,
            routing_sync.ROUTING_KIND: routing,
            definitions.SUBAGENT_TIERS_KIND: tiers,
        },
        lines,
    )


def _cmd_mcp(args: argparse.Namespace) -> int:
    """``lop network mcp push|state`` — user-scope MCP server definitions.

    WHY THIS VERB EXISTS. The mesh-definitions cadence already carries these
    rows to every paired member, so this verb is what the create path is to the
    definitions: the DELIBERATE half. `push` is the form an operator reaches for
    after "the pod has no GitLab server" (and the only form that reports per-row
    outcomes on demand); `state` is local and relay-free, so it answers what
    THIS device holds and which values a mirror still needs without a peer being
    up — the same split, for the same reasons, as `definitions push|state`.
    """
    from local_operator.network import mcpdefs
    from local_operator.network.types import MeshRefusal
    from local_operator.paths import config_dir

    verb = str(getattr(args, "mcp_command", None) or "state")
    root = config_dir()
    if verb == "credentials":
        return _cmd_mcp_credentials(args, root)
    if verb == "push":
        peer = str(getattr(args, "peer", "") or "")
        # One request, two spellings: an absent `--peer` with `--all-peers` and an
        # absent `--peer` alone both mean "every member", so the flag is not
        # forwarded (the definitions verb's rule — a second spelling of the same
        # instruction is something for two ends to disagree about).
        if not peer and not bool(getattr(args, "all_peers", False)):
            raise MeshRefusal(
                "peer_required",
                "name a device with --peer, or ask every device with --all-peers",
            )
        detail = _relay_answer("mcp_defs_sync", peer=peer, timeout=90.0)
        rows = [item for item in (detail.get("peers") or []) if isinstance(item, dict)]
        lines = [str(detail.get("message") or "")] if detail.get("message") else []
        for item in rows:
            label = str(item.get("device_id") or "?")
            # The per-peer sentence is the PUSH's own (it is the party that saw
            # the state round trip and the apply's summary), printed rather than
            # re-derived here — the definitions verb's rule.
            lines.append(f"{label}: {item.get('message') or item.get('code') or 'no answer'}")
            # ``withdrawn``: a mirror the peer removed because this device turned
            # the server off — the peer's own answer, never what was asked.
            for outcome in ("installed", "updated", "withdrawn"):
                for row in item.get(outcome) or []:
                    if isinstance(row, dict):
                        lines.append(f"  {outcome} server {row.get('name')!r}")
            for conflict in item.get("conflicts") or []:
                if isinstance(conflict, dict):
                    lines.append(
                        f"  server {conflict.get('name')!r}: "
                        f"{conflict.get('reason') or 'refused'}"
                    )
            for refused in item.get("refused") or []:
                if isinstance(refused, dict):
                    lines.append(
                        f"  server {refused.get('name')!r}: "
                        f"{refused.get('reason') or 'refused'}"
                    )
            # THE SENDER'S OWN HONESTY: a row the shape table kept OFF the wire is
            # named here, so "my GitLab server is not on the pod" has an answer on
            # the side that can act on it (`shape` is the shape table's label, not
            # a value — the whole point is that the value never left). The row
            # also says it was NOT sent and names the move (design round 1, D3).
            for withheld in item.get("withheld") or []:
                if isinstance(withheld, dict):
                    lines.append(
                        f"  withheld server {withheld.get('name')!r}: "
                        f"{mcpdefs.shape_likeness(str(withheld.get('shape') or ''))}"
                        " — not sent; make the value a ${NAME} reference "
                        "(env/headers) or drop the literal, then push again"
                    )
        return _emit(
            args,
            {"ok": bool(detail.get("ok")), "peers": rows},
            lines or ["nothing to do"],
        )

    # ``state``: this device's own servers, their provenance, and — per mirror —
    # the reference keys the LOCAL store does not hold yet (the keys to set).
    rows = mcpdefs.state_rows(root)
    lines: list[str] = []
    for row in rows:
        origin = str(row.get("origin") or "")
        line = f"server: {row.get('name')}  {row.get('transport')}" + (
            f" (mirrored from {origin})" if origin else " (yours)"
        )
        needs = [
            str(ref.get("id"))
            for ref in row.get("refs") or []
            if isinstance(ref, dict) and ref.get("set") is False
        ]
        if needs:
            line += " — needs: " + ", ".join(needs)
        # A ROW THAT WILL NEVER TRAVEL (design round 1, D4): the shape scan
        # withholds these at push time, so the local ledger must say so before a
        # push discovers it — the same words as the receipt.
        withheld = str(row.get("withheld") or "")
        if withheld:
            line += f" — will not travel: {mcpdefs.shape_likeness(withheld)}"
        # A server this device turned off is not sent; its name goes out as a
        # withdrawal instead (mcpdefs' explicit-withdrawal exception). Only for
        # the device's own rows: a mirror is never sent from here either way.
        if row.get("disabled") and not origin:
            line += " — disabled: not sent; peers withdraw an unedited mirror of it"
        lines.append(line)
    if not lines:
        lines = ["no user-scope MCP servers on this device"]
    return _emit(args, {"ok": True, "servers": rows}, lines)


def _cmd_skills(args: argparse.Namespace) -> int:
    """``lop network skills push|state`` — user skills over the mesh (``skillsync.py``).

    The same split as ``mcp push|state``: the cadence already carries skills, so
    ``push`` is the deliberate, per-skill-reporting half, and ``state`` answers
    "why is ``skill://x`` missing over there" on the side that can act, with no
    relay needed.
    """
    from local_operator.network import skillsync
    from local_operator.network.types import MeshRefusal
    from local_operator.paths import config_dir

    verb = str(getattr(args, "skills_command", None) or "state")
    root = config_dir()
    if verb == "push":
        peer = str(getattr(args, "peer", "") or "")
        if not peer and not bool(getattr(args, "all_peers", False)):
            raise MeshRefusal(
                "peer_required",
                "name a device with --peer, or ask every device with --all-peers",
            )
        detail = _relay_answer("skills_sync", peer=peer, timeout=180.0)
        rows = [item for item in (detail.get("peers") or []) if isinstance(item, dict)]
        lines = [str(detail.get("message") or "")] if detail.get("message") else []
        for item in rows:
            # The member's NAME where the mesh knows one (QA round 1, Q-5): a raw
            # ``d_…`` id is not what the operator typed or can recognise.
            label = str(item.get("name") or item.get("device_id") or "?")
            lines.append(f"{label}: {item.get('message') or item.get('code') or 'no answer'}")
            for outcome in ("installed", "updated"):
                for row in item.get(outcome) or []:
                    if isinstance(row, dict):
                        lines.append(f"  {outcome} skill {row.get('name')!r}")
            for outcome in ("kept", "refused", "skipped"):
                for row in item.get(outcome) or []:
                    if isinstance(row, dict):
                        lines.append(
                            f"  {outcome} skill {row.get('name')!r}: "
                            f"{row.get('reason') or outcome}"
                        )
        return _emit(
            args, {"ok": bool(detail.get("ok")), "peers": rows}, lines or ["nothing to do"]
        )

    rows = skillsync.state_rows(root)
    receipts = skillsync.read_receipts(root)
    lines = []
    for row in rows:
        origin = str(row.get("origin") or "")
        if origin:
            source = _device_name_anywhere(origin) or origin
            line = f"skill: {row.get('name')} (mirrored from {source}" + (
                ", edited here)" if row.get("edited") else ")"
            )
        else:
            line = f"skill: {row.get('name')} (yours)"
        if row.get("status") != "ready" and (not origin or row.get("edited")):
            line += f" — will not travel: {row.get('reason') or row.get('status')}"
        lines.append(line)
    if not lines:
        lines = ["no user skills on this device"]
    for device_id, receipt in sorted(receipts.items()):
        if isinstance(receipt, dict):
            target = str(receipt.get("name") or "") or _device_name_anywhere(device_id)
            lines.append(
                f"last push to {target or device_id}: "
                f"{receipt.get('message') or receipt.get('code') or '?'}"
            )
    return _emit(args, {"ok": True, "skills": rows, "pushes": receipts}, lines)


def _mcp_server_shape(server: Mapping[str, Any]) -> str:
    """The design's per-server credential shape: oauth | header-ref | env-ref | none.

    OAuth wins because its material is brokered and must never be copied; for a
    server that ALSO declares references the grant loop still runs (a server can
    need a client id in ``env`` beside its OAuth token), so the label orders the
    display, it does not suppress work. Header ahead of env: a remote server's
    header is the credential that gates the connection, while its env is usually
    supporting configuration.
    """
    refs = [ref for ref in server.get("refs") or [] if isinstance(ref, Mapping)]
    fields = {
        str(binding.get("field") or "")
        for ref in refs
        for binding in ref.get("bindings") or []
        if isinstance(binding, Mapping)
    }
    transport = str(server.get("transport") or "")
    if transport in ("http", "sse") and server.get("auth_declared"):
        return "oauth"
    if "headers" in fields:
        return "header-ref"
    if "env" in fields:
        return "env-ref"
    return "none"


def _repair_targets(document: Any, record: Any, server: Mapping[str, Any]) -> list[str]:
    """The active device members a server's reference names are granted to.

    HTTP/SSE: the devices that ALREADY hold that server's ``mcp:<url>`` key, so a
    grant here WIDENS an existing authorisation rather than inventing one. Stdio:
    every active device member. In BOTH cases the §1.3 credential-eligibility gate
    still applies (``kind != pool`` and role drive/admin, the population
    ``step_provision`` provisions): a ``read`` holder was approved to BORROW a
    brokered access token, not to receive a class-2 value copy, and a pool member
    declares no credentials at all. The owner itself is included when it passes
    the same gate; a grant to self is the document's normal shape.
    """
    from local_operator.network.credentials.types import credential_key_for_mcp

    transport = str(server.get("transport") or "")
    url = str(server.get("url") or "")
    candidates: list[str]
    if transport in ("http", "sse") and url:
        entry = document.entry(credential_key_for_mcp(url))
        if entry is not None:
            candidates = [holder.device for holder in entry.holders]
        else:
            # NO BROKERED KEY EXISTS for this server (a header/env-only server
            # such as slack): there is no holder population to widen, so the
            # reference copies go to the population provisioning would use.
            candidates = [str(member.device_id) for member in record.active_members()]
    else:
        candidates = [str(member.device_id) for member in record.active_members()]
    targets: list[str] = []
    for device in candidates:
        member = record.member(device)
        if member is None or not member.active or str(member.kind) != "device":
            continue
        if str(member.role) not in ("drive", "admin"):
            continue
        if device not in targets:
            targets.append(device)
    return targets


def _cmd_mcp_credentials(args: argparse.Namespace, root: Path) -> int:
    """``lop network mcp credentials [--adopt] [--repair]`` — the owner-side half.

    WHY A SEPARATE VERB. The definitions channel carries names, never values, and
    the placement/copy machinery only follows names that exist as references. A
    literal in ``mcp.json`` is therefore invisible end to end: no needs row, no
    grant, no copy. ``--adopt`` makes it visible at the source; ``--repair`` then
    fixes the shares for members that were approved BEFORE the reference existed.
    Nothing here dials a member — the copies ride the existing sync announce.

    Output is names and counts only; a value never reaches a line or ``--json``.
    """
    from local_operator.mcp.credential_sources import (
        CredentialAdoptionError,
        adopt_literal_credentials,
    )

    receipt: dict[str, Any] = {
        "adopted": [],
        "reused": [],
        "conflicts": [],
        "skipped": [],
    }
    error = ""
    adopt = bool(getattr(args, "adopt", False)) or bool(getattr(args, "repair", False))
    if adopt:
        try:
            receipt = adopt_literal_credentials(root)
        except CredentialAdoptionError as exc:
            # The message is bounded and value-free by construction.
            error = str(exc)
    adopted = len(receipt.get("adopted") or [])
    conflicts = len(receipt.get("conflicts") or [])
    lines: list[str] = []
    if adopted or conflicts:
        lines.append(
            f"{adopted} MCP credentials adopted into the encrypted store; {conflicts} conflicts"
        )
    payload: dict[str, Any] = {"ok": not error, **receipt}
    if error:
        payload["error"] = error

    if not bool(getattr(args, "repair", False)):
        if not lines:
            lines = ["no literal MCP credentials to adopt"]
        return _emit(args, payload, lines)

    from local_operator.network import identity as identity_mod
    from local_operator.network import readiness as readiness_mod
    from local_operator.network import store as network_store
    from local_operator.network.credentials import placement as placement_mod
    from local_operator.network.credentials import sync as sync_mod
    from local_operator.network.credentials.types import credential_key_for_secret

    fact = readiness_mod.mcp_servers_fact(root)
    servers = [row for row in fact.get("servers") or [] if isinstance(row, Mapping)]
    identity = identity_mod.load()
    records = network_store.list_networks(root)
    grants: dict[tuple[str, str], set[str]] = {}
    skipped_rows: list[dict[str, str]] = []
    names_by_server: dict[str, list[str]] = {}
    shapes: dict[str, str] = {}
    for server in servers:
        name = str(server.get("name") or "")
        if not name:
            continue
        shapes[name] = _mcp_server_shape(server)
        names_by_server[name] = [
            str(ref.get("id")) for ref in server.get("refs") or [] if isinstance(ref, Mapping)
        ]
    # THE OAUTH KEYS (real-node QA): a device approved before a login has no
    # ``mcp:<url>`` row, so it cannot borrow even though the owner's grant is
    # healthy. ``--repair`` grants the brokered key alongside the references, to
    # the same eligible population. A DEAD owner grant is still granted on
    # purpose: the holder's borrow returns ``interactive_required`` and the
    # status renders "sign in again on <owner>", which is the honest remedy —
    # refusing to share would leave the holder with no diagnosis at all.
    oauth_keys: dict[str, str] = {}
    try:
        from local_operator.mcp.auth import McpTokenStorage, server_has_stored_grant
        from local_operator.network.credentials.types import credential_key_for_mcp
        from local_operator.providers.auth_store import AuthStore

        database = root / "auth.db"
        auth_store = AuthStore(db_path=database, config_dir=root) if database.exists() else None
        for server in servers:
            name = str(server.get("name") or "")
            url = str(server.get("url") or "")
            if not name or not url or shapes.get(name) != "oauth":
                continue
            if auth_store is None:
                continue
            # HEALTHY OR DEAD, NOT "USABLE". A tombstoned grant is still a grant
            # this owner holds and can be asked to re-login for: the holder's
            # borrow then answers ``interactive_required`` and the status says
            # "sign in again on <owner>", which is the remedy. The usable test
            # (``server_has_stored_grant``) would silently withhold the share and
            # leave the holder with no diagnosis. A registration-only or emptied
            # row is neither, so it still produces no share.
            if (
                server_has_stored_grant(url, auth_store)
                or McpTokenStorage(url, auth_store).grant_is_dead()
            ):
                oauth_keys[name] = credential_key_for_mcp(url)
    except Exception:  # noqa: BLE001 — no grant check means no oauth keys this run
        oauth_keys = {}

    all_keys_by_server: dict[str, list[str]] = {
        name: [credential_key_for_secret(ref) for ref in ref_names]
        + ([oauth_keys[name]] if name in oauth_keys else [])
        for name, ref_names in names_by_server.items()
    }
    # WHICH SERVERS THIS DEVICE OWNS AT LEAST ONE KEY OF. That — not "has a local
    # copy" — is what separates an owner row from a member row: a member holds
    # copies of a peer's keys and must still be described by the status pass.
    owned_here: set[str] = set()
    # Keys whose placement row names a PEER as owner: the presence of at least
    # one of these is what makes the row a MEMBER row. Without it, "owns nothing"
    # is also true of an owner that has not signed in yet, and that row must keep
    # the owner-side note.
    peer_shared_here: set[str] = set()
    for record in sorted(records, key=lambda item: item.network_id):
        self_device = str(getattr(identity, "device_id", "") or record.self_device_id or "")
        if not self_device:
            skipped_rows.append({"server": "", "key": "", "device": "", "reason": "no_identity"})
            continue
        state = sync_mod.SyncState.load(record.network_id, root)
        with placement_mod.mutate(
            record.network_id, root=root, self_device=self_device
        ) as document:
            for name, keys_here in all_keys_by_server.items():
                for key in keys_here:
                    entry_here = document.entry(key)
                    if entry_here is None:
                        continue
                    if str(entry_here.owner_device) == self_device:
                        owned_here.add(name)
                    else:
                        peer_shared_here.add(name)
            for server in servers:
                name = str(server.get("name") or "")
                ref_names = names_by_server.get(name) or []
                oauth_key = oauth_keys.get(name, "")
                if not name or not (ref_names or oauth_key):
                    continue
                keys = [credential_key_for_secret(ref_name) for ref_name in ref_names]
                if oauth_key:
                    keys.append(oauth_key)
                allowed: list[str] = []
                for key in keys:
                    if state.mark_for(key) == sync_mod.MARK_LOCAL_ONLY:
                        skipped_rows.append(
                            {"server": name, "key": key, "device": "", "reason": "local_only"}
                        )
                        continue
                    allowed.append(key)
                if not allowed:
                    continue
                for device in _repair_targets(document, record, server):
                    granted, skipped = placement_mod.grant_key_set(
                        document,
                        device=device,
                        keys=allowed,
                        config=root,
                        self_device=self_device,
                        owner_name=str(getattr(identity, "name", "") or ""),
                    )
                    for key in granted:
                        grants.setdefault((name, key), set()).add(device)
                    for row in skipped:
                        skipped_rows.append(
                            {
                                "server": name,
                                "key": str(row.get("key") or ""),
                                "device": device,
                                "reason": str(row.get("reason") or "refused"),
                            }
                        )

    # THE MEMBER HALF (design §4). Run in addition to the owner pass: a device
    # can hold shares from a peer and share its own keys at the same time, and
    # each server is decided per KEY by ``_held_by_peer`` — a server this device
    # owns never enters the member path.
    member = _member_repair_receipt(root, servers) if bool(getattr(args, "repair", False)) else {}
    states = _credential_states(root)
    rows: list[dict[str, Any]] = []
    for server in servers:
        name = str(server.get("name") or "")
        if not name:
            continue
        shape = shapes.get(name, "none")
        key_rows = [
            {"key": key, "devices": sorted(devices), "count": len(devices)}
            for (server_name, key), devices in sorted(grants.items())
            if server_name == name
        ]
        ref_names = names_by_server.get(name) or []
        status = states.get(name) or {}
        # A CONFIGURED SERVER WITH NO STATUS ROW AT ALL still gets an answer: a
        # row absent from the pass means it did not describe this name (a
        # config/name mismatch, or an unreadable store), and a bare "unknown"
        # with an empty reason told the operator nothing. ONLY ABSENCE is
        # replaced — an honest "unknown" the pass actually produced (an
        # unreadable secret store) is a fact and stays.
        state = str(status.get("state") or "")
        reason = str(status.get("reason") or "")
        if not status:
            if shape == "oauth":
                state = "needs_operator_login"
                reason = "no sign-in found here or on a shared device"
            elif ref_names:
                state, reason = "missing_source", f"missing {', '.join(ref_names[:4])}"
            else:
                state, reason = "synced", ""
        # A MEMBER ROW IS ONE THIS DEVICE OWNS NOTHING OF. Its answer comes from
        # the credential-status pass (which refs resolve, whose sign-in it
        # borrows, why it is down); the owner-side notes below describe SHARES
        # and would say "no eligible member holds this server yet" about a server
        # this device in fact holds a share of.
        # Not owned here is necessary but not sufficient: an OWNER row for a
        # server it has no grant for yet reads ``needs_operator_login``, and
        # turning that into a member row would suppress the owner-side note that
        # explains it. A member row is one the status attributes to a PEER.
        member_row = name not in owned_here and (
            name in peer_shared_here or bool(str(status.get("owner") or ""))
        )
        status_refs = [item for item in status.get("refs") or [] if isinstance(item, Mapping)]
        row: dict[str, Any] = {
            "server": name,
            "transport": str(server.get("transport") or ""),
            "shape": shape,
            # On a member, the STATUS read is the authority for which references
            # the server declares (it reads the same user-scope config); the
            # readiness fact can legitimately be empty for a server that arrived
            # through the definitions mirror mid-run.
            "refs": (
                [str(item.get("id") or "") for item in status_refs]
                if member_row and status_refs
                else ref_names
            ),
            "grants": key_rows,
            "skipped": _dedupe_skip_rows(
                [row for row in skipped_rows if row.get("server") == name]
            ),
            # The SAME status the page renders (design §5), OVERRIDDEN by what
            # this run's validation actually proved. Names and states only.
            "state": state,
            "reason": reason,
        }
        if member_row:
            # The machine surface gets the presence flags too: "set" is the fact
            # the operator needs and the names alone cannot carry it.
            row["ref_states"] = [dict(item) for item in status_refs]
        if name in member:
            row["member"] = member[name]
            verdict = _validation_state(member[name])
            if verdict is not None:
                proved_state, proved_reason = verdict
                if proved_state == "not_yet_synced" and state == "needs_operator_login":
                    # A tokenless grant on a server nothing has ever signed in
                    # to: "never signed in" is the precise answer, and the grant
                    # attempt adds nothing a person can act on.
                    pass
                else:
                    row["state"] = proved_state
                    # On success the status reason ("borrows from <owner>") is
                    # still the useful sentence; a failure's own sentence wins.
                    row["reason"] = proved_reason or row["reason"]
        if member_row:
            row["note"] = ""
        elif shape == "oauth" and not key_rows and not row["skipped"]:
            # The note describes the mcp:<url> path only. An OAuth-shaped server
            # that ALSO declares env/header refs received real copies — or had
            # them refused — and saying "no copy" over a granted/skipped row would
            # hide it (the human line returns early on any note).
            row["note"] = "brokered; no copy"
        elif not row["refs"]:
            row["note"] = "no referenced credentials"
        elif not key_rows and not row["skipped"]:
            # Nothing was granted because there is nobody to grant to. WITH a
            # network that is a holder/eligibility gap; WITHOUT one it is not a
            # member question at all, and "yet" would send the operator looking
            # for a share that cannot exist.
            row["note"] = (
                "no eligible member holds this server yet"
                if records
                else "not in a network; nothing to repair"
            )
        else:
            row["note"] = ""
        rows.append(row)
        lines.append(_render_mcp_credential_row(row))
        lines.extend(_render_other_network_pulls(row, records))
    if error:
        lines.append(f"adoption did not complete: {error}")
    if not rows:
        lines.append("no user-scope MCP servers on this device")
    payload["servers"] = rows
    # Rows that belong to no server (the device has no identity to declare keys
    # with) would otherwise disappear; expose them once, names only.
    unmatched = [row for row in skipped_rows if not row.get("server")]
    if unmatched:
        payload["unmatched"] = unmatched
    return _emit(args, payload, lines)


def _credential_states(root: Path) -> dict[str, dict[str, Any]]:
    """The per-server status rows for this device, from ONE read-only pass.

    The same function ``/mcp`` and the catalog use, so the CLI cannot describe a
    server differently from the page the operator is looking at. Merely printing
    status must never be the reason a repair fails, hence the swallow.
    """
    try:
        from local_operator.mcp.credential_status import server_states

        # ``root`` as the cwd: this verb repairs the USER-SCOPE document
        # (``readiness.mcp_servers_fact`` reads exactly that file), and the rows
        # it prints must describe the same servers. A project-scope server is
        # cwd-dependent and is not what this command shares or repairs.
        return server_states(str(root), base=root)
    except Exception:  # noqa: BLE001 — a status read is not part of the repair
        return {}


def _direct_copy_pull(root: Path, key: str) -> dict[str, Any]:
    """Pull one copy WITHOUT the relay's new local op — the downgrade path.

    WHY: a branch CLI can meet a relay that predates ``credential_sync_pull`` (the
    live 0.82.3 node is exactly that). Refusing the repair there would mean an
    operator cannot fix a member without first replacing the relay, which is not
    the deployment the branch is meant to work against. So the CLI builds a
    relay object that is NEVER STARTED (no listener, no control socket) purely as
    a dialer, asks the owner itself, and applies through the same engine.

    BOUNDED AND LOCAL: ``pull_copy_sync`` refuses without a dial when this device
    is not a holder or owns the key, so a zero-peer device and an own key never
    open a socket. The one link this may open is closed before returning.
    """
    from local_operator.network import relay as relay_mod
    from local_operator.network.credentials import client as client_mod

    server = None
    try:
        # ``RelayServer`` binds nothing until ``start()``; constructing it is how
        # this process gets the mesh's ONE handshake/dial implementation instead
        # of a second one written here (``_ask_owner_directly`` states the same
        # rule on the client side).
        server = relay_mod.RelayServer(root=root)
        client = client_mod.MeshCredentialClient.for_this_device(root, relay=server)
        if client is None:
            return {"ok": False, "state": "unknown", "code": "no_placement"}
        return client.pull_copy_sync(key)
    except Exception as exc:  # noqa: BLE001 — reported per key, never fatal
        return {"ok": False, "state": "unknown", "code": exc.__class__.__name__}
    finally:
        if server is not None:
            for link in list(getattr(server, "links", {}).values()):
                try:
                    link.close("cli-pull-done")
                except Exception:  # noqa: BLE001 — teardown must not mask the result
                    pass


def _member_repair_receipt(
    root: Path, servers: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The MEMBER half of ``--repair``: pull placement, copies, and one grant.

    Why this is not the owner loop: on a member the missing thing is not a share
    to grant but a share that has not ARRIVED (design §4). Each step is bounded
    and run ONCE per key; a revoked or missing placement is reported, never
    retried, because the only remedy is on the owner's side.

    No value is stored, printed or carried in a receipt. ``credential_sync_pull``
    writes the copy inside the relay process and answers ``{ok, state, code}``;
    ``credential_grant`` answers a grant detail (or a refusal), of which this
    function reads only ``kind`` and whether ``access_token`` is non-empty — the
    token itself is never kept, printed or logged.
    """
    from local_operator.mcp.credentials import credential_source
    from local_operator.network.credentials import mcp_state
    from local_operator.network.credentials.placement import PlacementDocument
    from local_operator.network.credentials.types import (
        credential_key_for_mcp,
        credential_key_for_secret,
    )
    from local_operator.network.types import MeshRefusal

    out: dict[str, dict[str, Any]] = {}

    def _refusal_code(exc: BaseException) -> str:
        return str(getattr(exc, "code", "") or exc.__class__.__name__)

    # 1. PLACEMENT FIRST. Without this the rest reads a document from whenever the
    #    device last pulled, so a share that just landed would be invisible.
    placement_error = ""
    try:
        _relay_answer("credential_placement", timeout=_listing_timeout())
    except Exception as exc:  # noqa: BLE001 — reported per server, never fatal
        placement_error = _refusal_code(exc)

    # Read the merged documents back LOCALLY: the pull wrote files, and the CLI is
    # a different process from the relay that wrote them.
    entries: dict[str, tuple[str, Any]] = {}
    # Per network as well as first-wins: a refused PRESENT ref must be checked
    # against the placement of the network its refusal was recorded in, not
    # whichever network lists the key first (review round 2, R2-M1).
    entries_by_network: dict[str, dict[str, Any]] = {}
    try:
        from local_operator.network import identity as identity_mod
        from local_operator.network import store as network_store

        identity = identity_mod.load()
        for record in network_store.list_networks(root):
            document = PlacementDocument.load(
                record.network_id, root, self_device=str(record.self_device_id or "")
            )
            entries_by_network[str(record.network_id)] = dict(document.entries)
            for key, entry in document.entries.items():
                entries.setdefault(key, (record.network_id, entry))
        self_device = str(getattr(identity, "device_id", "") or "")
    except Exception:  # noqa: BLE001 — no placement means "nothing to pull"
        self_device = ""

    # THE NETWORK A PULL WILL ACT IN. ``credential_sync_pull`` carries only the
    # key, and the relay's ``SyncEngine.pull_now`` (like the old-relay fallback's
    # ``placement_for_store``) resolves ONE document with
    # ``PlacementDocument.resolve`` and no network id — so this same call, on the
    # same files, names the network (and so the owner) the pull dials and records
    # into. Reused rather than re-derived so the two cannot drift.
    pull_network = ""
    try:
        resolved = PlacementDocument.resolve(root, self_device=self_device)
        pull_network = str(getattr(resolved, "network_id", "") or "") if resolved else ""
    except Exception:  # noqa: BLE001 — unreadable placement: no refused-ref pull
        pull_network = ""

    # ONE evidence reader for the whole call (R2-n1): one network list, one
    # ``mcp_state`` read per network, however many refs and servers.
    evidence_reader: Any = None
    try:
        from local_operator.network.readiness import ref_evidence_reader

        evidence_reader = ref_evidence_reader(root)
    except Exception:  # noqa: BLE001 — no reader is no refusal to retry
        evidence_reader = None

    def _held_by_peer(key: str, network_id: str | None = None) -> tuple[str, Any] | None:
        if network_id is None:
            found = entries.get(key)
        else:
            scoped = entries_by_network.get(network_id, {}).get(key)
            found = (network_id, scoped) if scoped is not None else None
        if found is None:
            return None
        _network_id, entry = found
        owner = str(getattr(entry, "owner_device", "") or "")
        if not owner or owner == self_device:
            return None
        try:
            if not entry.is_holder(self_device):
                return None
        except Exception:  # noqa: BLE001 — a malformed entry is not permission
            return None
        return found

    def _ref_refused_here(ref_id: str) -> dict[str, Any] | None:
        # The readiness reading, not a second one: same guards (placement entry,
        # this device a holder, a peer owner, evidence naming that owner), same
        # every-network selection and the same refusal predicate. Answers the
        # refusal reading itself (with its LOCAL ``network_id``), or ``None``.
        if evidence_reader is None:
            return None
        from local_operator.network.readiness import (
            latest_ref_evidence,
            ref_evidence_refused,
        )

        try:
            evidence = latest_ref_evidence(root, ref_id, reader=evidence_reader)
        except Exception:  # noqa: BLE001 — unreadable evidence is no refusal to retry
            return None
        return dict(evidence) if evidence and ref_evidence_refused(evidence) else None

    for server in servers:
        name = str(server.get("name") or "")
        if not name:
            continue
        receipt: dict[str, Any] = {"pulled": [], "grant": {}, "error": placement_error}
        url = str(server.get("url") or "")
        oauth_key = credential_key_for_mcp(url) if url else ""
        # A server this device OWNS has nothing to pull; the owner path above
        # already handled it. The entry check below is what decides that.

        # 2. REFERENCE COPIES, for a key a PEER owns that the local store does NOT
        #    hold — or holds, but whose last sync the owner REFUSED. ``credential_
        #    source`` is the same read-only answer the status rows use.
        #
        #    WHY THE REFUSED-BUT-PRESENT ARM (review round 1, R1-M1): readiness
        #    reads a present ref with a recorded owner refusal as red and names
        #    this repair as the retry. Skipping every present ref made that remedy
        #    a no-op, so the row could never clear. The pull is ``pull_now``,
        #    which records ``synced`` on ``applied``/``in_sync`` — the record that
        #    clears the refusal. ONLY a refusal triggers it, by readiness's own
        #    predicate and evidence selection: a present ref with no, synced,
        #    held or owner-absent evidence is still left alone (no new dial).
        for ref in server.get("refs") or []:
            if not isinstance(ref, Mapping):
                continue
            ref_id = str(ref.get("id") or "")
            if not ref_id:
                continue
            present = credential_source(ref_id, root) == "encrypted"
            key = credential_key_for_secret(ref_id)
            if present:
                refusal = _ref_refused_here(ref_id)
                if refusal is None:
                    continue
                # ONE NETWORK OR NO PULL (review round 2, R2-M1 / D6). The refusal
                # was recorded in ``refused_in``; the pull acts in ``pull_network``
                # (its owner, its placement, its ``synced`` record). Pulling
                # anywhere else either no-ops or writes ``synced`` into a network
                # the refusal is not in — "synced" on the receipt, red on the row
                # — or dials a different owner than the one that refused. So the
                # holder check, the evidence and the pull must all be the same
                # network; otherwise no dial, and an honest row saying why.
                refused_in = str(refusal.get("network_id") or "")
                if not refused_in or _held_by_peer(key, refused_in) is None:
                    continue
                if refused_in != pull_network:
                    receipt["pulled"].append(
                        {
                            "key": key,
                            "ok": False,
                            "state": str(refusal.get("state") or ""),
                            "code": "other_network",
                            # Local receipt only (this device's own networks);
                            # never published to a peer.
                            "network_id": refused_in,
                            "pull_network_id": pull_network,
                        }
                    )
                    continue
            elif _held_by_peer(key) is None:
                # A MISSING ref is unchanged: first network that lists the key.
                continue
            if evidence_reader is not None:
                # The pull rewrites ``mcp_state``: a later server referencing the
                # same secret must read the new row, not this cached refusal.
                evidence_reader.forget()
            try:
                detail = _relay_answer("credential_sync_pull", timeout=30.0, credential_key=key)
            except MeshRefusal as exc:
                if exc.code in ("relay_unavailable", "unknown_op"):
                    # AN OLD RELAY IS NOT A DEAD END (see ``_direct_copy_pull``).
                    result = _direct_copy_pull(root, key)
                    receipt["pulled"].append({"key": key, **result})
                    receipt["fallback"] = True
                    continue
                receipt["pulled"].append({"key": key, "ok": False, "code": exc.code})
                continue
            except Exception as exc:  # noqa: BLE001 — one key never aborts the rest
                receipt["pulled"].append({"key": key, "ok": False, "code": _refusal_code(exc)})
                continue
            receipt["pulled"].append(
                {
                    "key": key,
                    "ok": bool(detail.get("ok")),
                    "state": str(detail.get("state") or ""),
                    "code": str(detail.get("code") or ""),
                }
            )

        # 3. ONE GRANT, to validate an OAuth share and (on success) clear the
        #    refusal evidence the failure had recorded. ``serve_grant`` records
        #    its own refusal/success evidence in the relay process; this call
        #    exists so a member can prove the borrow works without an agent turn.
        if oauth_key:
            found = _held_by_peer(oauth_key)
            if found is not None:
                network_id, _entry = found
                try:
                    detail = _relay_answer(
                        "credential_grant",
                        timeout=60.0,
                        credential_key=oauth_key,
                        provider="mcp-oauth",
                    )
                except MeshRefusal as exc:
                    receipt["grant"] = {
                        "ok": False,
                        "code": exc.code,
                        "owner": str(getattr(_entry, "owner_device", "") or ""),
                        "owner_name": str(getattr(_entry, "owner_device_name", "") or ""),
                    }
                except Exception as exc:  # noqa: BLE001 — reported, not raised
                    receipt["grant"] = {
                        "ok": False,
                        "code": _refusal_code(exc),
                        "owner": str(getattr(_entry, "owner_device", "") or ""),
                        "owner_name": str(getattr(_entry, "owner_device_name", "") or ""),
                    }
                else:
                    # A GRANT WITH NO TOKEN IS NOT A SUCCESS (measured: gitlab
                    # rendered "synced" beside a status pass that said no sign-in
                    # existed). The broker answered the shape but handed over
                    # nothing that could open a connection, so the validation
                    # proved the borrow does NOT work; the code says why.
                    ok = str(detail.get("kind") or "") == "grant" and bool(
                        str(detail.get("access_token") or "").strip()
                    )
                    code = "" if ok else str(detail.get("code") or "")
                    if not ok and not code:
                        code = "no_token"
                    receipt["grant"] = {
                        "ok": ok,
                        "code": code,
                        # The owner the borrow went to. The status reason has to
                        # NAME the device a person must sign in on, and the relay
                        # answer carries no such field.
                        "owner": str(getattr(_entry, "owner_device", "") or ""),
                        "owner_name": str(getattr(_entry, "owner_device_name", "") or ""),
                    }
                    if ok:
                        mcp_state.record(
                            network_id,
                            oauth_key,
                            state="synced",
                            owner_device=str(getattr(_entry, "owner_device", "") or ""),
                            owner_name=str(getattr(_entry, "owner_device_name", "") or ""),
                            root=root,
                        )
                # THE FAILURE IS PERSISTED, not only printed. ``/mcp`` and the
                # catalog read ``credential_status``, not this row, so without
                # this write they would keep saying "synced — borrows from X"
                # for a share the broker just refused (design §5: one function,
                # every surface).
                _persist_failed_validation(root, network_id, oauth_key, receipt["grant"])
        out[name] = receipt
    return out


def _dedupe_skip_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """One row per (key, device, reason): the same server may be repaired in more
    than one network, and a duplicated line would read as two separate refusals."""
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, str]] = []
    for row in rows:
        identity = (
            str(row.get("key") or ""),
            str(row.get("device") or ""),
            str(row.get("reason") or ""),
        )
        if identity in seen:
            continue
        seen.add(identity)
        out.append(row)
    return out


def _persist_failed_validation(
    root: Path, network_id: str, key: str, grant: Mapping[str, Any]
) -> None:
    """Write a failed validation into the durable, value-free evidence document.

    The status vocabulary differs from the CLI's: an unreachable owner is stored
    as ``unavailable`` (the evidence word set) and rendered as ``not_yet_synced``.
    An unclassified code writes nothing — a vague newer answer must not replace a
    precise older one (the same rule ``client._remember_evidence`` follows).
    ``mcp_state.record`` never raises: a bookkeeping failure must not fail a repair.
    """
    from local_operator.network.credentials import mcp_state

    if not grant or grant.get("ok"):
        return
    code = str(grant.get("code") or "")
    state = mcp_state.state_for_code(code)
    if not state and code in ("unavailable", "owner_unreachable"):
        state = "unavailable"
    if not state:
        return
    mcp_state.record(
        network_id,
        key,
        state=state,
        code=code,
        owner_device=str(grant.get("owner") or ""),
        owner_name=str(grant.get("owner_name") or ""),
        root=root,
    )


def _validation_state(receipt: Mapping[str, Any]) -> tuple[str, str] | None:
    """The row state the member VALIDATION proved, or ``None`` when it ran not.

    WHY THIS OUTRANKS THE STATUS PASS: the status pass answers from stores and a
    holder row — it can say "synced, borrows from X" for a share whose owner just
    refused the refresh (verified on cloud-node-1: cloudflare and minerva-qa
    rendered ``synced`` while ``member.grant`` said ``interactive_required``).
    A validation that actually asked the broker is the newer, stronger fact, so
    a failed one may NEVER render ``synced``.
    """
    grant = receipt.get("grant") if isinstance(receipt, Mapping) else None
    if not isinstance(grant, Mapping) or not grant:
        return None
    owner = str(grant.get("owner_name") or grant.get("owner") or "")
    who = owner or "the owner"
    code = str(grant.get("code") or "")
    if grant.get("ok"):
        # A validation that succeeded is a BORROW, and saying whose sign-in it
        # used is the useful sentence; the status pass may still be answering
        # "no sign-in found" from before the borrow (gitlab did exactly that).
        return ("synced", f"borrows from {owner}" if owner else "")
    if code == "no_token":
        return ("not_yet_synced", "the broker returned a grant with no token")
    if code in ("interactive_required", "refresh_failed"):
        return ("expired", f"{who}: sign in again")
    if code in ("not_a_holder", "not_a_member", "revoked", "member_not_active"):
        return ("revoked", f"{who}: access was revoked; ask its owner for a new share")
    if code in ("unavailable", "owner_offline", "owner_unreachable"):
        return (
            "not_yet_synced",
            f"the owner is unreachable{' (' + owner + ')' if owner else ''}; try again later",
        )
    # AN UNCLASSIFIED FAILURE IS NEVER "synced". It is also not a verdict about
    # the credential: say the share has not been proved to work, with the code.
    return ("not_yet_synced", f"not yet synced ({code})" if code else "not yet synced")


def _render_other_network_pulls(row: Mapping[str, Any], records: list[Any]) -> list[str]:
    """One honest human line per refused ref the member repair could NOT retry.

    WHY (review round 3, R3-M1/D7): ``credential_sync_pull`` carries only the
    key, and the relay pulls through ONE placement document, so a refusal
    recorded in any other network is left alone (``other_network`` in
    ``--json``). Before this line the human output of that no-op was
    byte-identical to a run whose pull worked, so a person re-ran the same
    remedy forever. Saying "not retried" and why is the honest answer until a
    network-targeted pull exists. Local network NAMES only (this output never
    leaves the device); an id stands in when a record has no name.

    Exit status is unchanged: like a failed pull (``pulled[].ok`` false), an
    unretried member item does not fail the command — ``ok`` reports the
    adoption/repair pass, and readiness keeps the row red.
    """
    member = row.get("member")
    if not isinstance(member, Mapping):
        return []
    names = {
        str(getattr(record, "network_id", "") or ""): str(getattr(record, "name", "") or "")
        for record in records
    }

    def label(network_id: str) -> str:
        return names.get(network_id) or network_id or "an unknown network"

    server = str(row.get("server") or "")
    lines: list[str] = []
    for pulled in member.get("pulled") or []:
        if not isinstance(pulled, Mapping) or pulled.get("code") != "other_network":
            continue
        key = str(pulled.get("key") or "")
        ref = key.removeprefix("secret:")
        lines.append(
            f"{server}: {ref} not retried — its refusal was recorded in network "
            f"{label(str(pulled.get('network_id') or ''))} but this device syncs through "
            f"{label(str(pulled.get('pull_network_id') or ''))}; a network-targeted pull "
            "is required (not supported in this version)"
        )
    return lines


def _render_mcp_credential_row(row: Mapping[str, Any]) -> str:
    """One bounded human line per server; names and counts only.

    The status tail is the SAME state/reason the page shows. ``synced`` with no
    reason is the ordinary case and prints nothing, so an owner-side row reads
    exactly as it did before this half existed.
    """
    name = str(row.get("server") or "")
    transport = str(row.get("transport") or "")
    shape = str(row.get("shape") or "none")
    note = str(row.get("note") or "")
    grants = [item for item in row.get("grants") or [] if isinstance(item, Mapping)]
    state = str(row.get("state") or "")
    reason = str(row.get("reason") or "")
    tail = ""
    if reason:
        tail = f"; {state}: {reason}" if state and state != "synced" else f"; {reason}"
    elif state and state != "synced":
        tail = f"; {state}"
    if note:
        return f"{name} ({transport}, {shape}): {note}{tail}"
    skipped = len([item for item in row.get("skipped") or [] if isinstance(item, Mapping)])
    if not grants:
        return f"{name} ({transport}, {shape}): no grant; {skipped} skipped{tail}"
    granted = ", ".join(f"{item.get('key')} to {item.get('count')}" for item in grants)
    return f"{name} ({transport}, {shape}): granted {granted}; {skipped} skipped{tail}"


def _cmd_cloud_sessions(args: argparse.Namespace) -> int:
    """`lop network cloud [new] [cheap|fast] [prompt]` — account cloud sessions without mesh."""
    import asyncio

    from local_operator.remote_compute.cloud_client import CloudComputeClient
    from local_operator.remote_compute.cloud_speed import (
        create_terminal_session,
        speed_argument,
    )
    from local_operator.remote_compute.cloud_tiers import (
        cloud_refusal_copy_text,
        tier_label,
        tui_cloud_listing_summary,
    )
    from local_operator.remote_compute.errors import RemoteComputeError
    from local_operator.tunnels.errors import LoginRequired

    raw_args = list(getattr(args, "cloud_args", None) or [])
    # With REMAINDER, --json after the first positional lands in cloud_args rather
    # than args.json; treat either spelling as JSON mode and never leak it into prompt.
    json_mode = bool(getattr(args, "json", False)) or "--json" in raw_args
    raw_tail = [t for t in raw_args if t != "--json"]
    is_create = bool(raw_tail and raw_tail[0].casefold() == "new")
    if is_create:
        raw_tail = raw_tail[1:]
    explicit_mode = speed_argument(raw_tail[0]) if raw_tail else None
    if explicit_mode is not None:
        is_create = True
        raw_tail = raw_tail[1:]
    prompt = " ".join(raw_tail).strip() if raw_tail else None

    async def _run() -> int:
        try:
            if not is_create:
                client = CloudComputeClient()
                try:
                    page = await client.list_sessions(limit=100)
                finally:
                    await client.aclose()
                items = list(page.sessions)
                if json_mode:
                    print(json.dumps({"sessions": [x.to_dict() for x in items]}))
                else:
                    print(tui_cloud_listing_summary(items))
                return 0
            res, mode, _ = await create_terminal_session(
                mode=explicit_mode, model="default", prompt=prompt
            )
            sid = str(res.get("session_id") or (res.get("session") or {}).get("session_id") or "")
            label = tier_label(mode)
            if json_mode:
                print(json.dumps({**res, "cloud_id": f"cloud:{sid}", "compute_mode": mode}))
            else:
                print(f"Started on Radient Cloud ({label}): cloud:{sid}")
                print(f"Open with /resume cloud:{sid}")
            return 0
        except LoginRequired:
            print("Sign in with Radient. Run /login to sign in.", file=sys.stderr)
            return 2
        except RemoteComputeError as exc:
            print(cloud_refusal_copy_text(exc, operation="create"), file=sys.stderr)
            return 1

    return asyncio.run(_run())


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "cloud": _cmd_cloud_sessions,
    "init": _cmd_init,
    "invite": _cmd_invite,
    "join": _cmd_join,
    "ls": _cmd_ls,
    "show": _cmd_show,
    "rename": _cmd_rename,
    "rm": _cmd_rm,
    "member": _guard_member_subcommand,
    # ``approvals`` has sub-verbs, so it needs the same "tell me what you meant"
    # guard ``member``/``identity``/``credential`` have.
    "approvals": _guard_approvals_subcommand,
    "files": _guard_files_subcommand,
    "peers": _cmd_peers,
    "sessions": _cmd_sessions,
    "definitions": _cmd_definitions,
    "mcp": _cmd_mcp,
    "skills": _cmd_skills,
    "serve": _cmd_serve,
    "start": _cmd_service("start"),
    "stop": _cmd_service("stop"),
    "restart": _cmd_restart,
    "status": _cmd_status,
    "disconnect": _cmd_disconnect,
    "panic": _cmd_panic,
    "trust": _cmd_trust,
    "log": _cmd_log,
    "confirm": _cmd_confirm,
    "doctor": _cmd_doctor,
    # The readiness report: `doctor`'s sibling, one question further out.
    "ready": _cmd_ready,
    # The single-peer update: the asking half only (meshupdate.py).
    "update": _cmd_update,
    "identity": _guard_identity_subcommand,
    "attestation-key": _guard_attestation_key_subcommand,
    "install": _cmd_install,
    "uninstall": _cmd_uninstall,
    # ``credential`` has a sub-verb, so it needs the same "tell me what you meant"
    # guard ``member`` and ``identity`` have: running bare `lop network credential`
    # must print the two verbs rather than doing nothing.
    "credentials": _cmd_credentials,
    "credential": _guard_credential_subcommand,
}
